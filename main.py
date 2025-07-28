import argparse
import os
import time

import yaml
from pyspark.sql import SparkSession

from eeg_spark_etl.processing.process_subjects import process_subjects
from eeg_spark_etl.core.session_builder import get_spark_session


def main():
    """
    Main function to run the EEG processing pipeline.
    """
    parser = argparse.ArgumentParser(description="EEG Full Pipeline")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the config file"
    )
    args = parser.parse_args()

    # Load config file
    try:
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Error: Config file not found at {args.config}")
        return
    except yaml.YAMLError as e:
        print(f"Error parsing config file: {e}")
        return

    # Check that paths in config exist and are accessible
    for group, paths in config.get("data_input", {}).get("groups", {}).items():
        for path in paths:
            if not os.path.exists(path):
                print(f"Warning: Path for group '{group}' not found: {path}")

    start_time = time.time()

    # Get Spark session
    spark = get_spark_session(config)

    # Process subjects
    final_df = process_subjects(spark, config)

    print("Final DataFrame:")
    final_df.show()

    end_time = time.time()

    print(f"Total execution time: {end_time - start_time:.2f} seconds")

    spark.stop()


if __name__ == "__main__":
    main()
