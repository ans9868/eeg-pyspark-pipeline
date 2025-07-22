from typing import Any, Dict
from pyspark.sql import DataFrame


def extract_features(df: DataFrame, config: Dict[str, Any]) -> DataFrame:
    method = config["feature_extraction"]["method"]
    features = config["feature_extraction"]["features"]
    print(f"extract_features: method {method}, features {features}")
    return df
