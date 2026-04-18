import os
from typing import Any, Dict, Union

from pyspark.sql import SparkSession

# Import UnifiedConfigHandler for type hints
try:
    from config_handler import UnifiedConfigHandler
except ImportError:
    # Fallback for when config_handler is not available
    UnifiedConfigHandler = None

"""
This is the entry point for the Spark session. It builds and returns the spark session.
"""

def get_spark_session(config: 'UnifiedConfigHandler') -> SparkSession:
    """
    Builds and returns a Spark session with verbose logging and strict configuration checks.

    Args:
        config: UnifiedConfigHandler instance

    Returns:
        SparkSession: The Spark session.
    """
    print("🚀 Building PySpark session...")

    # Use UnifiedConfigHandler
    print("✅ session_builder: Using UnifiedConfigHandler")
    pyspark_config = config.get_pyspark_config()
    project_name = config.project_name

    required_keys = ['master', 'driver_memory', 'executor_memory', 'executor_cores', 'shuffle_partitions']

    for key in required_keys:
        if key not in pyspark_config:
            raise ValueError(f"❌ Missing required PySpark configuration: '{key}'")
        print(f"  ✅ Found '{key}': {pyspark_config[key]}")

    # Ensure Spark event/history log directories exist before SparkContext init.
    # Missing dirs can crash startup when event logging is enabled.
    spark_event_log_dir = "/tmp/spark-events-history"
    spark_warehouse_dir = "/tmp/spark-warehouse"
    for required_dir in [spark_event_log_dir, spark_warehouse_dir]:
        try:
            os.makedirs(required_dir, exist_ok=True)
        except OSError as e:
            raise RuntimeError(
                f"❌ Failed to create required Spark directory '{required_dir}': {e}"
            ) from e

    # Get username from environment - handle both Docker (spark user) and Singularity (root/spark) scenarios
    username = os.getenv('HADOOP_USER_NAME', 'spark')
    
    # Detect current user context for proper UnixPrincipal resolution
    current_uid = os.getuid()
    current_user = os.getenv('USER')
    
    # First check if USER is already set and valid (important for HPC systems)
    # This is important for Hadoop which is required for spark. Hadoop requires a user name to be set which is not always the case in HPC systems.
    if current_user and current_user != 'unknown':
        print(f"🚀 USER already set to '{current_user}', using for Java user.name and '{username}' for Hadoop operations")
        java_user_name = current_user
    else:
        print(f"🚀 USER not set or invalid, detecting from UID={current_uid}")
        if current_uid == 0:  # Running as root (common in Singularity)
            print(f"🚀 Running as root (UID=0), using 'root' for Java user.name and '{username}' for Hadoop operations")
            java_user_name = 'root'
        elif current_uid == 1001:  # Running as spark user (Docker)
            print(f"🚀 Running as spark user (UID=1001), using 'spark' for both Java and Hadoop operations")
            java_user_name = 'spark'
        else:  # Other user scenarios - fallback to detected user
            fallback_user = os.getenv('LOGNAME') or os.getenv('USERNAME') or username
            print(f"🚀 Running as UID={current_uid}, using '{fallback_user}' for Java user.name")
            java_user_name = fallback_user

    builder = (
        SparkSession.builder.appName(project_name)
        .master(f"local[{pyspark_config['master']}]")
        .config("spark.driver.memory", f"{pyspark_config['driver_memory']}g")
        .config("spark.executor.memory", f"{pyspark_config['executor_memory']}g")
        .config("spark.executor.cores", pyspark_config['executor_cores'])
        .config("spark.sql.shuffle.partitions", pyspark_config['shuffle_partitions'])
        .config("spark.pyspark.python", "python3")
        .config("spark.pyspark.driver.python", "python3")

        # Enable python fault handlers for better python tracebacks when Python workers crash
        .config("spark.sql.execution.pyspark.udf.faulthandler.enabled", "true")
        .config("spark.python.worker.faulthandler.enabled", "true")
        # Keep the Mac Mini directory setup, but leave event logging disabled for stability.
        # main later turned this off after history/event-log wiring issues.
        .config("spark.eventLog.enabled", "false")
        .config("spark.eventLog.dir", spark_event_log_dir)
        .config("spark.history.fs.logDirectory", spark_event_log_dir)
        # ! Everything below here is to fix Hadoop Security and file permissions issues. 
        # ? Maybe not all of it is needed but I don't want to remove it and the whole house of cards would fall apart.
        .config("spark.hadoop.fs.permissions.umask-mode", "022")
        .config("spark.sql.warehouse.dir", spark_warehouse_dir)
        .config("spark.sql.hive.metastore.warehouse.dir", spark_warehouse_dir)
        # Disable Kerberos authentication for local file operations
        .config("spark.hadoop.hadoop.security.authentication", "simple")
        .config("spark.hadoop.hadoop.security.authorization", "false")
        .config("spark.hadoop.fs.defaultFS", "file:///")
        # Disable problematic Unix authentication
        # .config("spark.hadoop.hadoop.security.user.name", "spark")
        # Additional configurations to prevent authentication issues
        .config("spark.hadoop.hadoop.security.authentication.use.kerberos", "false")
        .config("spark.hadoop.hadoop.security.authentication.use.kerberos.keytab", "false")
        .config("spark.hadoop.hadoop.security.authentication.use.kerberos.principal", "false")
        # Nuclear option: Disable ALL authentication and security managers
        # Note: Removed -Djava.security.manager= as it enables security manager
        .config("spark.driver.extraJavaOptions", 
                f"-Djava.security.auth.login.config= "
                f"-Dhadoop.security.authentication=simple "
                f"-DHADOOP_USER_NAME={username} "
                f"-Dhadoop.home.dir=/tmp "
                f"-Dhadoop.security.authentication=simple "
                f"-Dhadoop.security.authorization=false "
                f"-Duser.name={java_user_name}")
        .config("spark.executor.extraJavaOptions", 
                f"-Djava.security.auth.login.config= "
                f"-Dhadoop.security.authentication=simple "
                f"-DHADOOP_USER_NAME={username} "
                f"-Dhadoop.home.dir=/tmp "
                f"-Dhadoop.security.authentication=simple "
                f"-Dhadoop.security.authorization=false "
                f"-Duser.name={java_user_name}")
        # Environment variable propagation for Singularity compatibility
        .config("spark.executorEnv.HADOOP_USER_NAME", username)
        .config("spark.executorEnv.USER", java_user_name)  # Use java_user_name for USER
        .config("spark.executorEnv.LOGNAME", java_user_name)  # Use java_user_name for LOGNAME
        .config("spark.executorEnv.USERNAME", java_user_name)  # Use java_user_name for USERNAME
        .config("spark.executorEnv.HADOOP_CONF_DIR", "/tmp")
        .config("spark.executorEnv.HADOOP_HOME", "/tmp")
        # Ensure Python can find our modules in executor processes
        .config("spark.executorEnv.PYTHONPATH", "/app:/app/eeg_spark_etl")
        # Set PYSPARK_PYTHON to ensure consistent Python executable
        .config("spark.executorEnv.PYSPARK_PYTHON", "python3")
        .config("spark.executorEnv.PYSPARK_DRIVER_PYTHON", "python3")
        # Configure for mock authentication instead of disabling everything
        # Set up simple authentication that will work with our mock user setup
        .config("spark.authenticate", "false")  # Keep this disabled for simplicity
        .config("spark.network.crypto.enabled", "false")  # Keep this disabled
        # Enable minimal security for user context but disable complex features
        .config("spark.security.credentials.hadoopfs.enabled", "false")  # Still disable to avoid external calls
        .config("spark.security.credentials.hbase.enabled", "false") 
        .config("spark.security.credentials.hive.enabled", "false")
        .config("spark.security.credentials.yarn.enabled", "false")
        .config("spark.security.credentials.kubernetes.enabled", "false")
        # Keep ACLs disabled for simplicity
        .config("spark.acls.enable", "false")
        .config("spark.ui.acls.enable", "false")
        # Keep encryption disabled
        .config("spark.ssl.enabled", "false")
        .config("spark.ssl.ui.enabled", "false")
        .config("spark.ssl.rpc.enabled", "false")
        # Force Hadoop to use simple authentication for file operations
        .config("spark.hadoop.mapreduce.jobtracker.address", "local")
        .config("spark.hadoop.fs.file.impl", "org.apache.hadoop.fs.LocalFileSystem")
        .config("spark.hadoop.fs.file.impl.disable.cache", "true")
        # Configure Hadoop for mock authentication with proper user context
        .config("spark.hadoop.hadoop.security.authentication", "simple")  # Use simple, not kerberos
        .config("spark.hadoop.hadoop.security.authorization", "false")
        .config("spark.hadoop.hadoop.rpc.protection", "authentication")
        # Set up user context for Hadoop operations
        .config("spark.hadoop.HADOOP_USER_NAME", "spark")  # Use our mock user
        .config("spark.hadoop.hadoop.security.token.service.use_ip", "false")
        # Disable delegation token management to avoid external calls
        .config("spark.hadoop.mapreduce.security.token.delegation.use_ip", "false")
        # Force use of local filesystem
        .config("spark.hadoop.fs.defaultFS", "file:///")
        .config("spark.sql.warehouse.dir", "file:///tmp/spark-warehouse")
        # Configure user.name consistently
        .config("spark.hadoop.user.name", "spark")
        # Add LD_PRELOAD configuration for nss_wrapper - temporary disabled might conflict with HPC hadoop setup
        # .config("spark.executorEnv.LD_PRELOAD", "/opt/bitnami/common/lib/libnss_wrapper.so")
        # Additional file system configurations for Docker
        .config("spark.hadoop.fs.raw.impl", "org.apache.hadoop.fs.RawLocalFileSystem")
        .config("spark.hadoop.fs.hdfs.impl.disable.cache", "true")
        .config("spark.hadoop.fs.file.impl.disable.cache", "true")
        .config("spark.hadoop.fs.raw.impl.disable.cache", "true")
    )
    
    spark = builder.getOrCreate()
    
    
    print("   ✅ PYTHONPATH configured for executors")
    
    print("✅ PySpark session created successfully!")
    print(f"   Spark Version: {spark.version}")
    print(f"   Available Cores: {spark.sparkContext.defaultParallelism}")
    print(f"   Master: {spark.sparkContext.master}")
    print(f"   User Context: Hadoop='{username}', Java='{java_user_name}', Current UID={current_uid}, USER='{current_user}'")
    
    return spark
