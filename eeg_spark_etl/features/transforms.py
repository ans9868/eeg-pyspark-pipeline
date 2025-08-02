from typing import Any, Dict

from pyspark.sql import DataFrame


# TODO make into UDF ? 
def apply_transformations(
    df: DataFrame, config: Dict[str, Any], verbose: bool = True
) -> DataFrame:
    transformation: str = config["feature_transformation"]["transformations"]
    synthetic: str = config["feature_transformation"]["synthetic"]

    if verbose:
        print("🔄 Applying feature transformations...")
        print(f"   Transformation Method: {transformation}")
        print(f"   Synthetic Data Generation: {synthetic}")
        print(
            "   ⚠️  Feature transformations not implemented yet - returning original DataFrame"
        )
        print("")

    return df
