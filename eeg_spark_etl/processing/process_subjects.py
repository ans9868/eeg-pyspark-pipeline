from typing import Any, Dict, List, Tuple
from pathlib import Path
import os

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import StructType
from pyspark.sql.functions import lit

from eeg_spark_etl.features.feature_transformations import transform_features
from eeg_spark_etl.processing.process_subject import ProcessSubjectUDTF
from eeg_spark_etl.core.data_io import check_stage_reuse_robust, save_stage_hash, load_stage_data
from eeg_spark_etl.core.schema_definition import get_feature_schema, get_subject_schema

# should make into UDTF? 
def process_subjects(spark: SparkSession, config: Dict[str, Any] = None) -> Dict[str, str]:
    """
    Processes all subjects using PySpark DataFrames, applying transformations and returning status.
    Handles processed_subjects stage and transformation stage.
    Main.py already checked for existing transformed data, so this will always proceed to transformation.
    """
    # Always use global broadcast config
    try:
        from eeg_spark_etl.core.global_config import get_global_broadcast_config
        global_broadcast_config = get_global_broadcast_config()
        
        print(f"🔍 Debug: global_broadcast_config = {global_broadcast_config}")
        print(f"🔍 Debug: type = {type(global_broadcast_config)}")
        
        if global_broadcast_config is not None:
            print("🌐 process_subjects: Using global broadcast ConfigManager")
            try:
                config_manager = global_broadcast_config.value
                print(f"   📋 ConfigManager project: {config_manager.project_name}")
                config = config_manager.get_raw_config()
            except Exception as e:
                print(f"❌ Error accessing global broadcast config: {e}")
                raise ValueError("Global broadcast config failed - cannot proceed")
        else:
            print("❌ Global broadcast config not available")
            raise ValueError("Global broadcast config not initialized - cannot proceed")
    except ImportError as e:
        print(f"❌ Global broadcast config module not found: {e}")
        raise ValueError("Global broadcast config module not available")
    
    # Validate configuration first
    print("🔧 Validating configuration...")
    
    # Get output directory and project info
    project_config: Dict[str, Any] = config.get('project', {})
    project_name: str = project_config.get('name', 'eeg_pipeline')
    base_output_dir: str = project_config.get('output_dir', './data')
    output_dir: Path = Path(base_output_dir) / project_name
    
    print(f"🔄 Processing subjects using DataFrames...")
    
    # Extract subjects from the config and create DataFrame with proper schema
    groups: Dict[str, List[str]] = config.get("data_input", {}).get("groups", {})
    
    # Create list of subject data with group information
    subject_data: List[Tuple[str, str, str]] = []
    
    for group_name, file_paths in groups.items():
        for file_path in file_paths:
            # Extract subject ID from path (e.g., "sub-001" from "/path/to/sub-001/eeg/...")
            path_parts = file_path.split('/')
            subject_id = None
            
            # Look for subject ID in path parts
            for part in path_parts:
                if part.startswith('sub-'):
                    subject_id = part
                    break
            
            # Fallback: use filename as subject ID (after last '/' or '\')
            if subject_id is None:
                import os
                filename = os.path.basename(file_path)
                # Remove file extension if present
                subject_id = os.path.splitext(filename)[0]
            
            # Add to subject data with group information
            subject_data.append((subject_id, group_name, file_path))
    
    # Create DataFrame from subjects using proper schema
    subjects_metadata_df: DataFrame = spark.createDataFrame(subject_data, get_subject_schema())
    subjects_metadata_df.rdd.setName("subjects_list")
    
    # Get display settings from config
    feature_config = config.get('feature_extraction', {})
    show_intermediate_results = feature_config.get('show_intermediate_results', 'No') == 'Yes'
    show_intermediate_counts = feature_config.get('show_intermediate_counts', 'No') == 'Yes'
    
    if show_intermediate_counts:
        print(f"   Processing {subjects_metadata_df.rdd.setName('subjects_list').count()} subjects")
    else:
        print(f"   Processing subjects...")
    
    # Show DataFrame structure for debugging
    if show_intermediate_results:
        print("   📋 Subjects DataFrame structure:")
        subjects_metadata_df.show(truncate=False)

    # ========================================
    # STEP 1: PROCESS SUBJECTS (Feature Extraction)
    # ========================================
    reuse_processed_subjects: str = config.get('data_input', {}).get('reuse_processed_subjects', 'No')
    processed_subjects_path: Path = output_dir / "processed_subjects"
    processed_subjects_keys: List[str] = ["feature_extraction", "preprocessing"]
    
    print(f"🔍 Checking for existing processed subjects data...")
    print(f"   Reuse flag: {reuse_processed_subjects}")
    print(f"   Check path: {processed_subjects_path}")
    
    # Track whether we're reusing existing data
    is_reusing_data: bool = False
    
    # Check if we can reuse existing processed subjects data
    can_reuse, reason = check_stage_reuse_robust(output_dir, "processed_subjects", config, processed_subjects_keys, reuse_processed_subjects)
    
    # Initialize processed_subjects_df
    processed_subjects_df: DataFrame = spark.createDataFrame([], get_feature_schema())
    processed_subjects_df.rdd.setName("processed_subjects_df")
    
    if can_reuse:
        print(f"✅ {reason}")
        try:
            processed_subjects_df = load_stage_data(spark, output_dir, "processed_subjects")
            if show_intermediate_counts:
                print(f"   ✅ Loaded {processed_subjects_df.count()} processed subjects")
            else:
                print(f"   ✅ Loaded existing processed subjects")
            
            # Skip processing and go directly to transformations
            print("🔄 STEP 1: SKIPPING - Using existing processed subjects data")
            is_reusing_data = True
            
        except Exception as e:
            print(f"❌ Error loading existing data: {e}")
            print("🔄 STEP 1: PROCEEDING - Processing subjects (feature extraction)...")
    else:
        print(f"⚠️  {reason}")
        print("🔄 STEP 1: PROCEEDING - Processing subjects (feature extraction)...")

    # ========================================
    # PROCESS SUBJECTS (if not reusing existing data) - UDTF Approach
    # ========================================
    if not is_reusing_data:
        print("🔄 STEP 1: PROCESSING SUBJECTS - Feature extraction using UDTF...")
        
        # Convert config to JSON string for UDTF
        import json
        config_json = json.dumps(config)
        # Use UDTF with SQL TABLE pattern (matching the example FilterUDTF approach)
        print("   🔄 Using UDTF approach: SQL with TABLE ProcessSubjectUDTF")
        
        # Register the UDTF with Spark
        spark.udtf.register("ProcessSubjectUDTF", ProcessSubjectUDTF)
        
        # Add config column to subjects DataFrame
        subjects_with_config_df = subjects_metadata_df.withColumn("config", lit(config_json))
        subjects_with_config_df.createOrReplaceTempView("subjects_metadata")
        
        # Execute SQL with TABLE pattern
        sql_query = """
        -- Process subjects using UDTF for EEG feature extraction
        SELECT * FROM ProcessSubjectUDTF(TABLE(subjects_metadata))
        """
        
        print(f"   🔍 SQL Query: {sql_query}")
        processed_subjects_df = spark.sql(sql_query)
        processed_subjects_df.rdd.setName("processed_subjects_udtf_from_process_subjects_py")

        if show_intermediate_counts:
            processed_subjects_df.rdd.setName("count_processed_subjects_features")
            print(f"   Total features generated: {processed_subjects_df.count()}")
    else:
        if show_intermediate_counts:
            processed_subjects_df.rdd.setName("count_existing_processed_subjects")
            print(f"   Using existing processed subjects: {processed_subjects_df.count()} features")

    if show_intermediate_results:
        print(f"   Preview of processed subjects:")
        processed_subjects_df.show(10)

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
            processed_subjects_df.rdd.setName("count_processed_subjects_for_save")
            print(f"   📊 Data shape: {processed_subjects_df.count()} rows")

        # Save the processed subjects
        processed_subjects_df.rdd.setName("save_processed_subjects_parquet")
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
            transformed_df.rdd.setName("count_transformed_features")
            print(f"   Transformed features count: {transformed_df.count()}")
        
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
                transformed_df.rdd.setName("count_transformed_features_for_save")
                print(f"   📊 Data shape: {transformed_df.count()} rows")
            
            # Save the transformed features
            transformed_df.rdd.setName("save_transformed_features_parquet")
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
        if show_intermediate_counts:
            final_df.rdd.setName("count_final_transformed_features")
            final_count = final_df.count()
        
    else:
        print("⚠️  STEP 3: TRANSFORMATION SKIPPED - transform_features set to 'None'")
        final_df = processed_subjects_df
        if show_intermediate_counts:
            final_df.rdd.setName("count_final_processed_subjects")
            final_count = final_df.count()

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
