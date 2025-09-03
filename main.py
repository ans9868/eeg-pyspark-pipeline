import argparse
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, NoReturn, Optional

import yaml
from pyspark.sql import SparkSession

# Import the unified config handler (both files are in /app directory in container)
from config_handler import UnifiedConfigHandler
from eeg_spark_etl.core.data_io import (
    check_mounted_data,
    check_stage_reuse_robust,
    save_stage_hash,
)
from eeg_spark_etl.core.session_builder import get_spark_session
from eeg_spark_etl.processing.process_subjects import process_subjects

# Removed global_broadcast_config - now using function parameter passing
# Updated to use unified config handler from config-handler.py


def create_stage_directories(output_dir: Path) -> None:
    """Create all stage directories for the pipeline.

    Parameters
    ----------
    output_dir : Path
        The output directory path where stage directories will be created
    """    
    stages: List[str] = ["processed_subjects", "transformed"]

    print(f"📁 Creating stage directories...")
    for stage in stages:
        stage_path: Path = output_dir / stage
        stage_path.mkdir(exist_ok=True)
        print(f"   ✅ Created: {stage_path}")
    print("")


def create_output_directory(config: Dict[str, Any]) -> str:
    """Create output directory structure based on config.

    Parameters
    ----------
    config : Dict[str, Any]
        Configuration dictionary containing project settings

    Returns
    -------
    str
        The created output path as a string

    Raises
    ------
    PermissionError: If directory creation fails due to permissions
    Exception: If directory creation fails for other reasons
    """    
    # Get project info from config
    project_config: Dict[str, Any] = config.get("project", {})
    project_name: str = project_config.get("name", "eeg_pipeline")
    base_output_dir: str = project_config.get("output_dir", "./data")

    # Create the full output path: base_output_dir/project_name
    output_path: Path = Path(base_output_dir) / project_name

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


def validate_loso_config(config: Dict[str, Any]) -> None:
    """Validate the LOSO configuration to ensure it doens't leave out all subjects.

    Parameters
    ----------
    config : Dict[str, Any]
        Configuration dictionary containing project settings

    Returns
    -------
    None
        _description_

    Raises
    ------
    ValueError
        If LOSO configuration would leave no training subjects
    """    
    # Check if LOSO is enabled
    data_leakage_config = config.get("data_leakage_prevention", {})
    strategy = data_leakage_config.get("strategy", "")

    if "LOSO" not in strategy:
        return  # Not LOSO, no validation needed

    # Check if LOSO folds are configured
    loso_folds = data_leakage_config.get("loso_folds", [])
    if not loso_folds:
        return  # No folds configured, validation will happen later

    # Get data input groups to calculate total subjects
    data_input_config = config.get("data_input", {})
    groups = data_input_config.get("groups", {})

    if not groups:
        return  # No groups configured, validation will happen later

    # Calculate total subjects
    total_subjects = sum(len(paths) for paths in groups.values())

    # Check each fold to ensure it doesn't leave out all subjects
    for fold_idx, fold_subjects in enumerate(loso_folds):
        if len(fold_subjects) >= total_subjects:
            raise ValueError(
                f"❌ Invalid LOSO configuration detected in main.py validation! "
                f"Fold {fold_idx + 1} leaves out {len(fold_subjects)} subjects >= {total_subjects} total subjects. "
                f"This would leave no training subjects, preventing transformers from fitting. "
                f"Please ensure at least one subject remains for training."
            )

    print(
        f"✅ LOSO configuration validation passed: {len(loso_folds)} folds, {total_subjects} total subjects"
    )


def copy_config_to_output(config_path: str, output_path: str) -> None:
    """Copy the config file to the output directory for record keeping.

    Parameters
    ----------
    config_path : str
        Path to the source configuration file
    output_path : str
        Path to the output directory where config will be copied
    """    
    config_file: Path = Path(config_path)
    output_dir: Path = Path(output_path)

    if not config_file.exists():
        print(f"⚠️  Warning: Config file not found at {config_path}")
        return

    try:
        # Create a timestamped copy of the config
        from datetime import datetime

        timestamp: str = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Copy with timestamp: config_YYYYMMDD_HHMMSS.yaml
        config_copy_name: str = f"config_{timestamp}.yaml"
        config_copy_path: Path = output_dir / config_copy_name

        shutil.copy2(config_file, config_copy_path)
        print(f"📋 Config copied to output directory:")
        print(f"   Source: {config_file}")
        print(f"   Destination: {config_copy_path}\n")

    except PermissionError:
        print(f"⚠️  Warning: Cannot copy config file to {output_path}")
        print("   Continuing without config backup...")
    except Exception as e:
        print(f"⚠️  Warning: Error copying config file: {e}")
        print("   Continuing without config backup...")


def main() -> None:
    """
    Main function to run the EEG processing pipeline.

    This function:
    1. Parses command line arguments
    2. Loads and validates configuration
    3. Creates output directories
    4. Checks for existing transformed data (final output)
    5. If transformed data exists, returns early
    6. Otherwise, runs the PySpark processing pipeline
    7. Reports execution time and results
    """
    # 1. PIPELINE INITIALIZATION & TIMING
    abs_start_time: float = time.time()
    
    # 2. COMMAND LINE ARGUMENT PARSING
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="EEG Full Pipeline"
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to the config file"
    )
    args: argparse.Namespace = parser.parse_args()

    # 3. CONFIGURATION LOADING & VALIDATION
    try:
        config_handler = UnifiedConfigHandler(args.config)
        config = config_handler.get_raw_config()  # For backward compatibility
        
        # Validate all configuration sections upfront
        config_handler.validate_all_sections()
        
    except FileNotFoundError:
        print(
            f"Error: Config file not found at {args.config} ... The config file is required to run the pipeline and should be the name of the config file in the config folder"
        )
        return
    except yaml.YAMLError as e:
        print(f"Error parsing config file: {e}")
        return
    except ValueError as e:
        print(f"❌ Configuration validation failed: {e}")
        return

    # 4. LOSO CONFIGURATION VALIDATION
    try:
        validate_loso_config(config)
    except ValueError as e:
        print(f"❌ Configuration validation failed: {e}")
        return

    # 5. DATA ACCESSIBILITY CHECK
    if not check_mounted_data(config):
        print(
            "Error: Some data paths are not accessible. Please check the configuration."
        )
        return

    # 6. OUTPUT DIRECTORY SETUP
    print("\n🔄 Setting up output directory structure...")
    
    # Create output directory structure
    try:
        output_path: str = create_output_directory(config)
    except Exception as e:
        print(f"Error: Failed to create output directory: {e}")
        return

    # Create stage directories
    create_stage_directories(Path(output_path))

    # Copy config file to output directory for record keeping
    copy_config_to_output(args.config, output_path)

    # 7. DATA REUSE VALIDATION
    output_dir: Path = Path(output_path)

    # Check if transformed data already exists using robust checking
    transformed_reuse: str = config.get("data_input", {}).get("reuse_transformed", "No")
    if transformed_reuse == "Yes":
        transformed_keys: List[str] = ["feature_transformation", "feature_extraction"]
        can_reuse, reason = check_stage_reuse_robust(
            output_dir, "transformed", config, transformed_keys, transformed_reuse
        )
        if can_reuse:
            print(f"✅ {reason}")
            print("🎯 Transformed data already exists - pipeline completed! 🎯 🎯 🎯")
            print("   No processing needed, final output is ready.")
            return
        else:
            print(f"⚠️  {reason}")
            print(
                "🔄 Transformed data not found or config changed - proceeding with processing..."
            )
    else:
        print("🔄 Reuse not enabled - proceeding with processing...")

    # 8. SPARK PROCESSING EXECUTION
    print("\n🚀 Initializing Spark and processing subjects...")
    
    # Process subjects with spark (this will handle processed_subjects stage internally)
    spark: SparkSession = get_spark_session(config)
    spark_start_time: float = time.time()
    result: Dict[str, str] = process_subjects(spark, config)

    print(f"Processing result: {result}")

    # 9. PIPELINE COMPLETION & CLEANUP
    spark_end_time: float = time.time()

    print(
        f"Total execution spark execution time: {spark_end_time - spark_start_time:.2f} seconds"
    )
    print(f"Total execution time: {spark_end_time - abs_start_time:.2f} seconds")

    spark.stop()


if __name__ == "__main__":
    main()
