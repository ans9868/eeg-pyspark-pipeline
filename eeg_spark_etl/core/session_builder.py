import os
from typing import Any, Dict

from pyspark.sql import SparkSession


def get_spark_session(config: Dict[str, Any]) -> SparkSession:
    """
    Builds and returns a Spark session with verbose logging and strict configuration checks.
    """
    print("🚀 Building PySpark session...")
    
    pyspark_config = config.get('pyspark', {})
    required_keys = ['master', 'driver_memory', 'executor_memory', 'executor_cores', 'shuffle_partitions']
    
    for key in required_keys:
        if key not in pyspark_config:
            raise ValueError(f"❌ Missing required PySpark configuration: '{key}'")
        print(f"  ✅ Found '{key}': {pyspark_config[key]}")

    # Get username from environment (set by entrypoint.sh)
    username = os.getenv('HADOOP_USER_NAME', 'spark')

    builder = (
        SparkSession.builder.appName(config.get('project', {}).get('name', 'EEG_Pipeline'))
        .master(f"local[{pyspark_config['master']}]")
        .config("spark.driver.memory", f"{pyspark_config['driver_memory']}g")
        .config("spark.executor.memory", f"{pyspark_config['executor_memory']}g")
        .config("spark.executor.cores", pyspark_config['executor_cores'])
        .config("spark.sql.shuffle.partitions", pyspark_config['shuffle_partitions'])
        .config("spark.pyspark.python", "python3")
        .config("spark.pyspark.driver.python", "python3")
        # Fix Hadoop Security and file permissions issues
        .config("spark.hadoop.fs.permissions.umask-mode", "022")
        .config("spark.sql.warehouse.dir", "/tmp/spark-warehouse")
        .config("spark.sql.hive.metastore.warehouse.dir", "/tmp/spark-warehouse")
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
                f"-Duser.name={username}")
        .config("spark.executor.extraJavaOptions", 
                f"-Djava.security.auth.login.config= "
                f"-Dhadoop.security.authentication=simple "
                f"-DHADOOP_USER_NAME={username} "
                f"-Dhadoop.home.dir=/tmp "
                f"-Dhadoop.security.authentication=simple "
                f"-Dhadoop.security.authorization=false "
                f"-Duser.name={username}")
        # Environment variable propagation for Singularity compatibility
        .config("spark.executorEnv.HADOOP_USER_NAME", username)
        .config("spark.executorEnv.USER", username)
        .config("spark.executorEnv.LOGNAME", username)
        .config("spark.executorEnv.USERNAME", username)
        .config("spark.executorEnv.HADOOP_CONF_DIR", "/tmp")
        .config("spark.executorEnv.HADOOP_HOME", "/tmp")
        # Force Hadoop to use simple authentication for file operations
        .config("spark.hadoop.mapreduce.jobtracker.address", "local")
        .config("spark.hadoop.fs.file.impl", "org.apache.hadoop.fs.LocalFileSystem")
        .config("spark.hadoop.fs.file.impl.disable.cache", "true")
        # Add LD_PRELOAD configuration for nss_wrapper - temporary disabled might conflict with HPC hadoop setup
        # .config("spark.executorEnv.LD_PRELOAD", "/opt/bitnami/common/lib/libnss_wrapper.so")
        # Additional file system configurations for Docker
        .config("spark.hadoop.fs.raw.impl", "org.apache.hadoop.fs.RawLocalFileSystem")
        .config("spark.hadoop.fs.hdfs.impl.disable.cache", "true")
        .config("spark.hadoop.fs.file.impl.disable.cache", "true")
        .config("spark.hadoop.fs.raw.impl.disable.cache", "true")
        # Centralized Spark/java configurations - all Spark settings in one place
        # Note: spark.jars.ivy is configured in spark-submit command, not here
    )
    
    spark = builder.getOrCreate()
    
    # Conditionally add the package directory to Python path for worker nodes
    # Only needed for distributed execution, not local mode
    # if spark.sparkContext.master.startswith("local"):
    master = spark.sparkContext.master
    if master and master.startswith("local"):
        print("🚀 Local mode detected - skipping file distribution")
        print("   Package files available through container filesystem")
    else:
        print("🌐 Distributed mode detected - configuring file distribution")
        spark.sparkContext.addPyFile("/app/eeg_spark_etl")
        print("   Package files distributed to worker nodes")
    
    print("✅ PySpark session created successfully!")
    print(f"   Spark Version: {spark.version}")
    print(f"   Available Cores: {spark.sparkContext.defaultParallelism}")
    print(f"   Master: {spark.sparkContext.master}")
    
    return spark
