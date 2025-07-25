from typing import Any, Dict

from pyspark.sql import SparkSession


def build_spark_session(cfg: Dict[str, Any]) -> SparkSession:
    return (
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
