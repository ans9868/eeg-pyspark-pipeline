import argparse
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, NoReturn

import yaml
from pyspark.sql import SparkSession

from eeg_spark_etl.processing.process_subjects import process_subjects
from eeg_spark_etl.core.session_builder import get_spark_session
from eeg_spark_etl.core.config_loader import load_config
from eeg_spark_etl.core.data_io import check_mounted_data, check_stage_reuse, save_stage_hash


def create_stage_directories(output_dir: Path) -> None:
    """
    Create all stage directories for the pipeline.
    """
    stages = ["raw", "processed_features", "transformed"]
    
    print(f"📁 Creating stage directories...")
    for stage in stages:
        stage_path = output_dir / stage
        stage_path.mkdir(exist_ok=True)
        print(f"   ✅ Created: {stage_path}")
    print("")


def create_output_directory(config: Dict[str, Any]) -> str:
    """
    Create output directory structure based on config.
    Returns the created output path.
    """
    # Get project info from config
    project_config = config.get('project', {})
    project_name = project_config.get('name', 'eeg_pipeline')
    base_output_dir = project_config.get('output_dir', './data')
    
    # Create the full output path: base_output_dir/project_name
    output_path = Path(base_output_dir) / project_name
    
    print(f"📁 Creating output directory structure...")
    print(f"   Base directory: {base_output_dir}")
    print(f"   Project name: {project_name}")
    print(f"   Full path: {output_path}")
    
    try:
        # Create the directory and all parent directories
        output_path.mkdir(parents=True, exist_ok=True)
        print(f"✅ Output directory created: {output_path}")
        print("")
        return str(output_path)
    except PermissionError:
        print(f"❌ Permission denied: Cannot create directory {output_path}")
        print("   Make sure the mount point is writable in Singularity/Docker")
        raise
    except Exception as e:
        print(f"❌ Error creating output directory: {e}")
        raise


def copy_config_to_output(config_path: str, output_path: str) -> None:
    """
    Copy the config file to the output directory for record keeping.
    """
    config_file = Path(config_path)
    output_dir = Path(output_path)
    
    if not config_file.exists():
        print(f"⚠️  Warning: Config file not found at {config_path}")
        return
    
    try:
        # Create a timestamped copy of the config
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Copy with timestamp: config_YYYYMMDD_HHMMSS.yaml
        config_copy_name = f"config_{timestamp}.yaml"
        config_copy_path = output_dir / config_copy_name
        
        shutil.copy2(config_file, config_copy_path)
        print(f"📋 Config copied to output directory:")
        print(f"   Source: {config_file}")
        print(f"   Destination: {config_copy_path}")
        print("")
        
    except PermissionError:
        print(f"⚠️  Warning: Cannot copy config file to {output_path}")
        print("   Continuing without config backup...")
    except Exception as e:
        print(f"⚠️  Warning: Error copying config file: {e}")
        print("   Continuing without config backup...")


def main() -> None:
    """
    Main function to run the EEG processing pipeline.
    """
    parser = argparse.ArgumentParser(description="EEG Full Pipeline")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the config file"
    )
    args = parser.parse_args()

    # Load config file using the package's config loader
    try:
        config = load_config(args.config)
    except FileNotFoundError:
        print(f"Error: Config file not found at {args.config}")
        return
    except yaml.YAMLError as e:
        print(f"Error parsing config file: {e}")
        return

    # Check that paths in config exist and are accessible using data_io
    if not check_mounted_data(config):
        print("Error: Some data paths are not accessible. Please check the configuration.")
        return

    # Create output directory structure
    try:
        output_path = create_output_directory(config)
    except Exception as e:
        print(f"Error: Failed to create output directory: {e}")
        return

    # Create stage directories
    create_stage_directories(Path(output_path))

    # Copy config file to output directory for record keeping
    copy_config_to_output(args.config, output_path)

    # Check for reuse of existing outputs
    output_dir = Path(output_path)
    
    # ** Check raw data reuse ** 
    # raw_reuse = config.get('data_input', {}).get('reuse_raw', 'No')
    # if raw_reuse == "Yes":
    #     raw_keys = ["data_input"]
    #     if check_stage_reuse(output_dir, "raw", config, raw_keys, raw_reuse):
    #         print("🔄 Reusing existing raw data processing")
    #     else:
    #         print("🔄 Processing raw data (config changed or no existing output)")
    
    # # Check processed features reuse
    # processed_reuse = config.get('data_input', {}).get('reuse_processed_features', 'No')
    # if processed_reuse == "Yes":
    #     processed_keys = ["preprocessing", "feature_extraction"]
    #     if check_stage_reuse(output_dir, "processed_features", config, processed_keys, processed_reuse):
    #         print("🔄 Reusing existing processed features")
    #     else:
    #         print("🔄 Processing features (config changed or no existing output)")
    
    # # Check transformed output reuse
    # transformed_reuse = config.get('data_input', {}).get('reuse_transformed', 'No')
    # if transformed_reuse == "Yes":
    #     transformed_keys = ["transformation", "feature_extraction"]
    #     if check_stage_reuse(output_dir, "transformed", config, transformed_keys, transformed_reuse):
    #         print("🔄 Reusing existing transformed output")
    #         print("✅ Pipeline completed - using existing transformed data")
    #         return
    #     else:
    #         print("🔄 Processing transformed output (config changed or no existing output)")

    transformed_reuse = config.get('data_input', {}).get('reuse_transformed', 'No')
    if transformed_reuse == "Yes":
        transformed_keys = ["transformation"]
        if check_stage_reuse(output_dir, "transformed", config, transformed_keys, transformed_reuse):
            print("🔄 Reusing existing transformed output")
            print("✅ Pipeline completed - using existing transformed data")
            return
    else:
        print("🔄 Processing transformed output (config changed or no existing output)")

    start_time = time.time()

    # Get Spark session
    spark = get_spark_session(config)

    # Process subjects
    result = process_subjects(spark, config)

    print(f"Processing result: {result}")

    end_time = time.time()

    print(f"Total execution time: {end_time - start_time:.2f} seconds")

    spark.stop()


if __name__ == "__main__":
    main()
