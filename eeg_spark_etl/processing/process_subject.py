from typing import Any, Dict, List

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import Row, StructType

from eeg_spark_etl.processing.process_epoch import process_epoch
from eeg_spark_etl.core.shema_definition import get_feature_schema


def process_subject(subject_id: str, spark: SparkSession) -> DataFrame:
    """
    Processes a single subject by iterating through their epochs,
    calling process_epoch for each, and returning a DataFrame.
    """
    # TODO: Check for existing raw data with hash validation
    # - Check if reuse_raw flag is enabled
    # - Validate hash for raw stage (preprocessing, data_input keys)
    # - Load existing raw data if hash matches
    # - Process raw data if no reuse possible
    
    # In a real scenario, you would determine the number of epochs for the subject.
    # For this dummy version, we'll assume a fixed number of epochs.
    num_epochs: int = 5

    # Create empty DataFrame with schema upfront
    schema: StructType = get_feature_schema()
    subject_features_df: DataFrame = spark.createDataFrame([], schema)

    for epoch_id in range(1, num_epochs + 1):
        epoch_features_list: List[Row] = process_epoch(epoch_id, subject_id)
        
        if epoch_features_list:  # Only process if we have features
            # Create DataFrame for this epoch
            epoch_df: DataFrame = spark.createDataFrame(epoch_features_list, schema)
            # Union with the combined DataFrame
            subject_features_df = subject_features_df.union(epoch_df)

    return subject_features_df
