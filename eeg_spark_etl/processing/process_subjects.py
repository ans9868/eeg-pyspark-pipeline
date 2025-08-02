from typing import Any, Dict, List
from pathlib import Path

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col, lit
from pyspark.sql.types import StructType

from eeg_spark_etl.features.feature_transformations import transform_features
from eeg_spark_etl.processing.process_subject import process_subject
from eeg_spark_etl.core.data_io import check_stage_reuse, save_stage_hash
from eeg_spark_etl.core.shema_definition import get_feature_schema


def process_subjects(spark: SparkSession, config: Dict[str, Any]) -> Dict[str, str]:
    """
    Processes all subjects using PySpark DataFrames, applying transformations and returning status.
    Checks for existing processed_features data with matching config hash before processing.
    """
    # Get output directory and project info
    project_config: Dict[str, Any] = config.get('project', {})
    project_name: str = project_config.get('name', 'eeg_pipeline')
    base_output_dir: str = project_config.get('output_dir', './data')
    output_dir: Path = Path(base_output_dir) / project_name
    
    # Check if we can reuse existing processed_features data
    reuse_processed_features: str = config.get('data_input', {}).get('reuse_processed_features', 'No')
    processed_features_keys: List[str] = ["feature_extraction", "preprocessing"]
    
    print(f"🔍 Checking for existing processed_features data...")
    print(f"   Output directory: {output_dir}")
    print(f"   Reuse flag: {reuse_processed_features}")
    
    # Check if we can reuse existing processed_features data
    if check_stage_reuse(output_dir, "processed_features", config, processed_features_keys, reuse_processed_features):
        # Try to load existing processed_features data
        processed_features_path: Path = output_dir / "processed_features"
        parquet_files: List[Path] = list(processed_features_path.glob("*.parquet"))
        
        if parquet_files:
            # Load the first parquet file found
            parquet_file: Path = parquet_files[0]
            print(f"📥 Loading existing processed_features data: {parquet_file}")
            return {"status": "completed", "message": "reused existing processed_features data"}
        else:
            print(f"⚠️  Hash matches but no parquet files found in {processed_features_path}")
    
    print(f"🔄 Processing subjects using DataFrames...")
    
    # Extract subjects from the config
    groups: Dict[str, List[str]] = config.get("data_input", {}).get("groups", {})
    file_paths: List[str] = [path for group_paths in groups.values() for path in group_paths]
    
    # Extract subject IDs from file paths (assuming format like /path/to/sub-001/...)
    subjects: List[str] = []
    for file_path in file_paths:
        # Extract subject ID from path (e.g., "sub-001" from "/path/to/sub-001/eeg/...")
        path_parts = file_path.split('/')
        for part in path_parts:
            if part.startswith('sub-'):
                subjects.append(part)
                break
        else:
            # Fallback: use filename as subject ID
            import os
            filename = os.path.basename(file_path)
            fallback_subject_id = filename.split('_')[0] if '_' in filename else filename
            subjects.append(fallback_subject_id)

    # Create DataFrame from subjects
    subjects_df: DataFrame = spark.createDataFrame([(subject,) for subject in subjects], ["subject"])
    print(f"   Processing {subjects_df.count()} subjects")

    # Create empty DataFrame with schema upfront
    schema: StructType = get_feature_schema()
    combined_df: DataFrame = spark.createDataFrame([], schema)

    # Process each subject and union the results
    for subject_row in subjects_df.collect():
        subject_id: str = subject_row["subject"]
        print(f"   Processing subject: {subject_id}")
        
        # Process subject and get DataFrame
        subject_features_df: DataFrame = process_subject(subject_id, spark)
        
        # Union with the combined DataFrame
        combined_df = combined_df.union(subject_features_df)

    print(f"   Total features generated: {combined_df.count()}")
    print(f"   Schema: {combined_df.schema}")

    # Apply feature transformations
    transformed_df: DataFrame = transform_features(combined_df, config)

    # Save the processed features
    save_features_path: Path = output_dir / "processed_features"
    save_features_path.mkdir(parents=True, exist_ok=True)
    
    print(f"💾 Saving processed_features data: {save_features_path}")
    # ✅ CORRECT - writing to a directory
    transformed_df.write.parquet(str(save_features_path), mode="overwrite")
    
    # Save config hash for this stage
    save_processed_features: str = config.get('data_input', {}).get('save_processed_features', 'No')
    if save_processed_features == "Yes":
        save_stage_hash(output_dir, "processed_features", config, processed_features_keys)

    print("--------------------------------")
    print(f"Processed features saved to: {save_features_path}")
    print("--------------------------------")
    print("preview of the processed features")
    print(transformed_df.show(10))
    print("--------------------------------")
    return {"status": "completed", "message": "processed and saved new processed_features data"}