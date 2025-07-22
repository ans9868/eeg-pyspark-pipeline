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
        .getOrCreate()
    )
