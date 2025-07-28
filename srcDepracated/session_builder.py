from typing import Any, Dict

from pyspark.sql import SparkSession


def get_spark_session(config: dict) -> SparkSession:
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

    builder = (
        SparkSession.builder.appName(config.get('project', {}).get('name', 'EEG_Pipeline'))
        .master(f"local[{pyspark_config['master']}]")
        .config("spark.driver.memory", f"{pyspark_config['driver_memory']}g")
        .config("spark.executor.memory", f"{pyspark_config['executor_memory']}g")
        .config("spark.executor.cores", pyspark_config['executor_cores'])
        .config("spark.sql.shuffle.partitions", pyspark_config['shuffle_partitions'])
        .config("spark.pyspark.python", "python3")
        .config("spark.pyspark.driver.python", "python3")
        .config("spark.submit.pyFiles", "/app/src/*.py")
        .config("spark.files", "/app/src")
    )
    
    spark = builder.getOrCreate()
    
    # Add the source directory to Python path for worker nodes
    spark.sparkContext.addPyFile("/app/src")
    
    print("✅ PySpark session created successfully!")
    print(f"   Spark Version: {spark.version}")
    print(f"   Available Cores: {spark.sparkContext.defaultParallelism}")
    print(f"   Python Path configured for distributed execution")
    
    return spark
