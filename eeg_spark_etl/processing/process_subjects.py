from pyspark.sql import SparkSession
from pyspark.sql.types import (
    FloatType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from eeg_spark_etl.features.feature_transformations import transform_features
from eeg_spark_etl.processing.process_subject import process_subject


def process_subjects(spark: SparkSession, config: dict):
    """
    Processes all subjects using PySpark, applying transformations and returning the final DataFrame.
    """
    # Extract subjects from the config
    groups = config.get("data_input", {}).get("groups", {})
    subjects = [path for group_paths in groups.values() for path in group_paths]

    # Define the schema for the data returned by process_subject
    schema = StructType(
        [
            StructField("subject", StringType(), False),
            StructField("epoch", IntegerType(), False),
            StructField("dummy_data_1", StringType(), False),
            StructField("dummy_data_2", IntegerType(), False),
            StructField("dummy_data_3", FloatType(), False),
        ]
    )

    # Parallelize the subjects and process them
    subjects_rdd = spark.sparkContext.parallelize(subjects)
    processed_rdd = subjects_rdd.flatMap(process_subject)

    # Convert RDD to DataFrame
    df = spark.createDataFrame(processed_rdd, schema)

    # TODO: Save the initial DataFrame
    # output_dir = config.get('project', {}).get('output_dir', './data')
    # df.write.parquet(f"{output_dir}/raw_features.parquet", mode="overwrite")

    # Apply feature transformations
    transformed_df = transform_features(df, config)

    # TODO: Save the transformed DataFrame
    # transformed_df.write.parquet(f"{output_dir}/transformed_features.parquet", mode="overwrite")

    return transformed_df
