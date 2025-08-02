from typing import Any, Dict

from pyspark.sql import DataFrame
from pyspark.sql.functions import col

# TODO make into UDF or make the feature transformation functions into UDFs? 
def transform_features(df: DataFrame, config: Dict[str, Any]) -> DataFrame:
    """
    Applies feature transformations to the DataFrame based on the config.

    For this dummy implementation, it adds 1 to the numeric dummy data columns.
    """

    # In a real scenario, you would parse the 'feature_transformation' section of the config
    # to apply the specified transformations (e.g., MinMax scaler).

    transformed_df: DataFrame = df

    # Add 1 to dummy_data_2 and dummy_data_3
    if "dummy_data_2" in transformed_df.columns:
        transformed_df = transformed_df.withColumn(
            "dummy_data_2", col("dummy_data_2") + 1
        )

    if "dummy_data_3" in transformed_df.columns:
        transformed_df = transformed_df.withColumn(
            "dummy_data_3", col("dummy_data_3") + 1
        )

    return transformed_df
