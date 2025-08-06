from typing import Any, Dict, List
from pathlib import Path
import os

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import StructType

from eeg_spark_etl.features.feature_transformations import transform_features
from eeg_spark_etl.processing.process_subject import process_subject
from eeg_spark_etl.core.data_io import check_stage_reuse_robust, save_stage_hash, load_stage_data
from eeg_spark_etl.core.schema_definition import get_feature_schema


# should make into UDTF? 
def process_subjects(spark: SparkSession, config: Dict[str, Any]) -> Dict[str, str]:
    """
    Processes all subjects using PySpark DataFrames, applying transformations and returning status.
    Handles processed_subjects stage and transformation stage.
    Main.py already checked for existing transformed data, so this will always proceed to transformation.
    """
    # Validate configuration first
    print("🔧 Validating configuration...")
    
    # Get output directory and project info
    project_config: Dict[str, Any] = config.get('project', {})
    project_name: str = project_config.get('name', 'eeg_pipeline')
    base_output_dir: str = project_config.get('output_dir', './data')
    output_dir: Path = Path(base_output_dir) / project_name
    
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
    subjects_df.rdd.setName("subjects_list")
    print(f"   Processing {subjects_df.rdd.setName('subjects_list').count()} subjects")

    # ========================================
    # STEP 1: PROCESS SUBJECTS (Feature Extraction)
    # ========================================
    reuse_processed_subjects: str = config.get('data_input', {}).get('reuse_processed_subjects', 'No')
    processed_subjects_path: Path = output_dir / "processed_subjects"
    processed_subjects_keys: List[str] = ["feature_extraction", "preprocessing"]
    
    print(f"🔍 Checking for existing processed subjects data...")
    print(f"   Reuse flag: {reuse_processed_subjects}")
    print(f"   Check path: {processed_subjects_path}")
    
    # Get display settings from config
    feature_config = config.get('feature_extraction', {})
    show_intermediate_results = feature_config.get('show_intermediate_results', 'No') == 'Yes'
    show_intermediate_counts = feature_config.get('show_intermediate_counts', 'No') == 'Yes'
    
    # Track whether we're reusing existing data
    is_reusing_data: bool = False
    
    # Check if we can reuse existing processed subjects data
    can_reuse, reason = check_stage_reuse_robust(output_dir, "processed_subjects", config, processed_subjects_keys, reuse_processed_subjects)
    
    if can_reuse:
        print(f"✅ {reason}")
        try:
            processed_subjects_df: DataFrame = load_stage_data(spark, output_dir, "processed_subjects")
            print(f"   ✅ Loaded {processed_subjects_df.count()} processed subjects")
            
            # Skip processing and go directly to transformations
            print("🔄 STEP 1: SKIPPING - Using existing processed subjects data")
            is_reusing_data = True
            
        except Exception as e:
            print(f"❌ Error loading existing data: {e}")
            print("🔄 STEP 1: PROCEEDING - Processing subjects (feature extraction)...")
            processed_subjects_df = None
    else:
        print(f"⚠️  {reason}")
        print("🔄 STEP 1: PROCEEDING - Processing subjects (feature extraction)...")
        processed_subjects_df = None

    # ========================================
    # PROCESS SUBJECTS (if not reusing existing data)
    # ========================================
    if processed_subjects_df is None:
        print("🔄 STEP 1: PROCESSING SUBJECTS - Feature extraction...")
        
        # Create empty DataFrame with schema upfront
        schema: StructType = get_feature_schema()
        processed_subjects_df: DataFrame = spark.createDataFrame([], schema)
        processed_subjects_df.rdd.setName("processed_subjects_combined")

        # Process each subject and union the results
        for subject_row in subjects_df.collect():
            subject_id: str = subject_row["subject"]
            print(f"   Processing subject: {subject_id}")
            
            # Process subject and get DataFrame
            processed_subject_df: DataFrame = process_subject(subject_id, spark, config)
            processed_subject_df.rdd.setName(f"processed_subject_{subject_id}")

            # Union with the combined DataFrame
            processed_subjects_df = processed_subjects_df.union(processed_subject_df)

        if show_intermediate_counts:
            print(f"   Total features generated: {processed_subjects_df.rdd.setName('processed_subjects_combined').count()}")
    else:
        if show_intermediate_counts:
            print(f"   Using existing processed subjects: {processed_subjects_df.rdd.setName('processed_subjects_combined').count()} features")

    # ========================================
    # STEP 2: SAVE PROCESSED SUBJECTS (if configured and not reusing)
    # ========================================
    save_processed_subjects: str = config.get('data_input', {}).get('save_processed_subjects', 'No')
    
    if save_processed_subjects == "Yes" and not is_reusing_data:
        print("💾 STEP 2: SAVE CONFIGURED - Saving processed subjects...")
        # Create output directory
        save_processed_subjects_path: Path = output_dir / "processed_subjects"
        save_processed_subjects_path.mkdir(parents=True, exist_ok=True)
        
        print(f"   📁 Saving to directory: {save_processed_subjects_path}")
        if show_intermediate_counts:
            print(f"   📊 Data shape: {processed_subjects_df.rdd.setName('processed_subjects_combined').count()} rows")

        # Save the processed subjects
        processed_subjects_df.write.parquet(str(save_processed_subjects_path), mode="overwrite")
        
        # Save config hash for this stage
        print("   🔐 Saving configuration hash for reproducibility...")
        save_stage_hash(output_dir, "processed_subjects", config, processed_subjects_keys)
        
        print("   ✅ Successfully saved processed subjects!")
        
        # Show preview of saved data if configured
        if show_intermediate_results:
            print("   📋 Preview of saved processed subjects:")
            processed_subjects_df.rdd.setName("processed_subjects_combined")
            processed_subjects_df.show(10)
    elif save_processed_subjects == "Yes" and is_reusing_data:
        print("💾 STEP 2: SKIPPING SAVE - Using existing processed subjects data")
        print("   Data already exists and is being reused, no need to save again")
    else:
        print("⚠️  STEP 2: SAVE NOT CONFIGURED - Skipping save of processed subjects")
        print(f"   Set 'save_processed_subjects': 'Yes' in config to save data")
    # ========================================
    # STEP 3: FEATURE TRANSFORMATION (always proceed since main.py already checked)
    # ========================================
    transform_features_flag: str = config.get('feature_transformation', {}).get('transformations', 'None')
    
    if transform_features_flag != 'None':
        print("🔄 STEP 3: APPLYING FEATURE TRANSFORMATIONS...")
        transformed_df: DataFrame = transform_features(processed_subjects_df, config)
        transformed_df.rdd.setName("transformed_features")
        if show_intermediate_counts:
            print(f"   Transformed features count: {transformed_df.rdd.setName('transformed_features').count()}")
        
        # ========================================
        # STEP 4: SAVE TRANSFORMED FEATURES (always save if configured)
        # ========================================
        save_transformed: str = config.get('data_input', {}).get('save_transformed', 'No')
        
        if save_transformed == "Yes":
            print("💾 STEP 4: SAVE CONFIGURED - Saving transformed features...")
            
            # Create output directory
            save_transformed_path: Path = output_dir / "transformed"
            save_transformed_path.mkdir(parents=True, exist_ok=True)
            
            if show_intermediate_counts:
                print(f"   📊 Data shape: {transformed_df.rdd.setName('transformed_features').count()} rows")
            
            # Save the transformed features
            transformed_df.write.parquet(str(save_transformed_path), mode="overwrite")
            
            # Save config hash for this stage
            print("   🔐 Saving configuration hash for reproducibility...")
            transformed_keys: List[str] = ["feature_transformation", "feature_extraction"]
            save_stage_hash(output_dir, "transformed", config, transformed_keys)
            
            print("   ✅ Successfully saved transformed features!")
            
            # Show preview of saved data if configured
            if show_intermediate_results:
                print("   📋 Preview of saved transformed features:")
                transformed_df.rdd.setName("transformed_features")
                transformed_df.show(10)
            
        else:
            print("⚠️  STEP 4: SAVE NOT CONFIGURED - Skipping save of transformed features")
            print(f"   Set 'save_transformed': 'Yes' in config to save data")
            if show_intermediate_results:
                print("   📋 Preview of transformed features (not saved):")
                transformed_df.rdd.setName("transformed_features")
                transformed_df.show(10)
            
        final_df = transformed_df
        final_count = transformed_df.rdd.setName('transformed_features').count()
        
    else:
        print("⚠️  STEP 3: TRANSFORMATION SKIPPED - transform_features set to 'None'")
        final_df = processed_subjects_df
        final_count = processed_subjects_df.rdd.setName('processed_subjects_combined').count()

    # ========================================
    # FINAL SUMMARY
    # ========================================
    print("=" * 50)
    print(f"🎯 PROCESSING COMPLETED SUCCESSFULLY!")
    if show_intermediate_counts:
        print(f"   📊 Total final features: {final_count}")
    print(f"   💾 Processed subjects saved: {'✅ Yes' if save_processed_subjects == 'Yes' else '❌ No'}")
    print(f"   🔄 Transformations applied: {'✅ Yes' if transform_features_flag != 'None' else '❌ No'}")
    print(f"   💾 Transformed features saved: {'✅ Yes' if transform_features_flag != 'None' and config.get('data_input', {}).get('save_transformed', 'No') == 'Yes' else '❌ No'}")
    print("=" * 50)
    
    return {"status": "completed", "message": f"processed subjects - saved_subjects:{save_processed_subjects}, transformed:{transform_features_flag != 'None'}, saved_transformed:{config.get('data_input', {}).get('save_transformed', 'No')}"}
