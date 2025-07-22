from typing import Any, Dict
from pyspark.sql import DataFrame


def apply_transformations(df: DataFrame, config: Dict[str, Any]) -> DataFrame:
    transformation = config["feature_transformation"]["transformations"]
    synthetic = config["feature_transformation"]["synthetic"]
    print(f"apply_transformations: transformation {transformation}, synthetic {synthetic}")
    return df
