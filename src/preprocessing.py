from typing import Any, Dict
from pyspark.sql import DataFrame


def preprocess(df: DataFrame, config: Dict[str, Any]) -> DataFrame:
    bands = config["preprocessing"]["bands"]
    sliding_window = config["preprocessing"]["sliding_window"]
    downsampling = config["preprocessing"]["downsampling"]
    artifact_removal = config["preprocessing"]["artifact_removal"]
    print(
        f"preprocess: bands {bands}, sliding_window {sliding_window}, downsampling {downsampling}, artifact_removal {artifact_removal}"
    )
    return df
