from typing import Any, Dict

from pyspark.sql import SparkSession


def build_spark_session(cfg: Dict[str, Any], verbose: bool = True) -> SparkSession:
    if verbose:
        print("🚀 Building PySpark session...")
        print(f"   Master: local[{cfg['master']}]")
        print(f"   Driver Memory: {cfg['driver_memory']}g")
        print(f"   Executor Memory: {cfg['executor_memory']}g")
        print(f"   Executor Cores: {cfg['executor_cores']}")
        print(f"   Shuffle Partitions: {cfg['shuffle_partitions']}")
        print("   Application Name: EEG-PySpark-Pipeline")
    
    spark = (
        SparkSession.builder.appName("EEG-PySpark-Pipeline")
        .master(f"local[{cfg['master']}]")
        .config("spark.driver.memory", f"{cfg['driver_memory']}g")
        .config("spark.executor.memory", f"{cfg['executor_memory']}g")
        .config("spark.executor.cores", cfg["executor_cores"])
        .config("spark.sql.shuffle.partitions", cfg["shuffle_partitions"])
        # logging and history, handled by config/spark/log4j2.properties
        # .config("spark.eventLog.enabled", "true")
        # .config("spark.eventLog.dir", "/opt/bitnami/spark/logs")
        # .config("spark.history.fs.logDirectory", "/opt/bitnami/spark/logs")
        # # optional fix for security error with hadoop
        # .config("spark.hadoop.hadoop.security.authentication", "simple")
        .getOrCreate()
    )
    
    if verbose:
        print("✅ PySpark session created successfully!")
        print(f"   Spark Version: {spark.version}")
        print(f"   Available Cores: {spark.sparkContext.defaultParallelism}")
        print(f"   Default Parallelism: {spark.sparkContext.defaultParallelism}")
        print("")
    
    return spark
