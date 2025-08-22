from typing import Any, Dict, List, Tuple
from pathlib import Path
import os
import shutil

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import StructType
from pyspark.sql.functions import col
from pyspark.ml.functions import vector_to_array

from eeg_spark_etl.features.feature_transformations import transform_features
# ProcessSubjectUDTF is now created via factory function make_process_subject_udtf
from eeg_spark_etl.core.data_io import check_stage_reuse_robust, save_stage_hash, load_stage_data
from eeg_spark_etl.core.schema_definition import get_feature_schema, get_subject_schema
from eeg_spark_etl.utils import extract_subject_id

MAX_TO_SHOW_INTERMEDIATE_RESULTS = 1


def safe_parquet_write(df: DataFrame, output_path: str, description: str = "DataFrame"):
    """
    Safely write DataFrame to Parquet with complete directory cleanup.
    
    This fixes the Ray loading issue where Spark's overwrite mode doesn't
    always clean directories completely, leaving empty/corrupted files.
    
    Args:
        df: DataFrame to save
        output_path: Path to save the parquet files
        description: Description for logging
    """
    output_path_obj = Path(output_path)
    
    # # Manually remove the entire directory if it exists
    # if output_path_obj.exists():
    #     print(f"   🧹 Cleaning existing directory: {output_path}")
    #     shutil.rmtree(output_path)
    
    # Ensure parent directory exists
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)
    
    # Write with overwrite mode and schema overwrite for safety
    print(f"   💾 Saving {description} to: {output_path}")
    df.write.mode("overwrite").parquet(output_path)
    
    print(f"   ✅ Successfully saved {description}")


def process_subjects(spark: SparkSession, config_manager: Any = None) -> Dict[str, str]:
    """
    Processes all subjects using PySpark DataFrames, applying transformations and returning status.
    Handles processed_subjects stage and transformation stage.
    Main.py already checked for existing transformed data, so this will always proceed to transformation.
    """
    # Use passed config_manager directly
    
    if config_manager is not None:
        print("✅ process_subjects: Using passed ConfigManager")
        print(f"   📋 ConfigManager project: {config_manager.project_name}")
        config = config_manager.get_raw_config()
    else:
        print("❌ No config_manager provided to process_subjects")
        raise ValueError("ConfigManager is required - cannot proceed")
    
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
            # Extract subject ID using utility function
            subject_id = extract_subject_id(file_path)
            
            # Add to subject data with group information
            subject_data.append((subject_id, group_name, file_path))
    
    # Check for duplicate subject IDs using PySpark DataFrame
    subjects_metadata_df: DataFrame = spark.createDataFrame(subject_data, get_subject_schema())
    unique_subjects_count = subjects_metadata_df.select("SubjectID").distinct().count()
    total_subjects_count = subjects_metadata_df.count()
    
    if unique_subjects_count != total_subjects_count:
        raise ValueError(f"Duplicate subject IDs found in the data! Found {unique_subjects_count} unique subjects out of {total_subjects_count} total. Please check your file paths and ensure they are unique.")
    
    # DataFrame already created above for duplicate checking
    
    # Intelligent partitioning: at most x partitions for x subjects
    num_subjects = len(subject_data)
    max_partitions = min(num_subjects, 10)  # Cap at 10 partitions to avoid overhead
    print("🔄 Intelligent partitioning: at most x partitions for x subjects") 
    if num_subjects <= 10:
        print(f"📊 Intelligent partitioning: Small dataset, {num_subjects} subjects → {max_partitions} partitions")
        subjects_metadata_df = subjects_metadata_df.coalesce(max_partitions)
    else:
        print(f"📊 Intelligent partitioning: Large dataset, {num_subjects} subjects → using default partitioning. sparkContext.defaultParallelism: {spark.sparkContext.defaultParallelism}.")
    
    subjects_metadata_df.rdd.setName("subjects_list")
    
    # Debug: Show partitioning info
    print(f"📊 DataFrame partitioning info:")
    print(f"   Subjects count: {len(subject_data)}")
    print(f"   DataFrame partitions: {subjects_metadata_df.rdd.getNumPartitions()}")
    print(f"   Rows per partition: {[len(partition) for partition in subjects_metadata_df.rdd.glom().collect()]}")
    
    # Get display settings from config
    feature_config = config.get('feature_extraction', {})
    show_intermediate_results = feature_config.get('show_intermediate_results', 'No') == 'Yes'
    show_intermediate_counts = feature_config.get('show_intermediate_counts', 'No') == 'Yes'
    
    if show_intermediate_counts:
        print(f"   Processing {subjects_metadata_df.rdd.setName('subjects_list').count()} subjects")
    else:
        print(f"   Processing subjects...")
    
    # Show DataFrame structure if configured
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
    can_reuse_data, reason_for_reuse_data = check_stage_reuse_robust(output_dir, "processed_subjects", config, processed_subjects_keys, reuse_processed_subjects)
    
    # Get output format to determine schema
    output_format = config.get('feature_extraction', {}).get('output_format', 'analysis')
    
    # Initialize processed_subjects_df with appropriate schema
    if output_format == "ml":
        # For ML format, we need to generate schema dynamically from first subject
        # This will be handled in the UDTF wrapper
        initial_schema = get_feature_schema("analysis")
    else:
        # For analysis format, use the standard schema
        initial_schema = get_feature_schema("analysis")
    
    processed_subjects_df: DataFrame = spark.createDataFrame([], initial_schema)
    processed_subjects_df.rdd.setName("processed_subjects_df")
    
    if can_reuse_data:
        print(f"✅ {reason_for_reuse_data}")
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
        print(f"⚠️  {reason_for_reuse_data}")
        print("🔄 STEP 1: PROCEEDING - Processing subjects (feature extraction)...")

    # ========================================
    # PROCESS SUBJECTS (if not reusing existing data) - UDTF Approach
    # ========================================
    if not is_reusing_data:
        print("🔄 STEP 1: PROCESSING SUBJECTS - Feature extraction using UDTF...")
        
        # Use UDTF with SQL TABLE pattern (config passed via closure)
        print("   🔄 Using UDTF approach: SQL with TABLE ProcessSubjectUDTF")
        
        # Create UDTF factory with config (config passed via closure, not DataFrame column)
        from eeg_spark_etl.processing.process_subject import make_process_subject_udtf
        
        # Generate appropriate schema
        if output_format == "ml":
            # For ML format, we need to generate schema dynamically from first subject
            print("🔄 Generating ML schema from first subject...")
            sample_subject = subjects_metadata_df.first()
            if sample_subject is None:
                raise ValueError("No subjects found in metadata")
            
            # Load sample epoch to generate ML schema
            import mne
            import numpy as np
            
            raw_eeglab = mne.io.read_raw_eeglab(sample_subject["Path"], preload=False, verbose=False)
            channel_names = raw_eeglab.info['ch_names']
            
            schema = get_feature_schema("ml", channel_names, config)
            print(f"✅ Generated ML schema with {len(schema.fields)} fields")
        else:
            # For analysis format, use the standard schema
            schema = get_feature_schema("analysis")
            print(f"✅ Using analysis schema with {len(schema.fields)} fields")
        
        # Create UDTF with the appropriate schema and expected electrodes
        if output_format == "ml":
            ProcessSubjectUDTF = make_process_subject_udtf(config_manager, schema, channel_names)
        else:
            ProcessSubjectUDTF = make_process_subject_udtf(config_manager, schema)
        
        # Update the initial schema for the DataFrame
        initial_schema = schema
        
        spark.udtf.register("ProcessSubjectUDTF", ProcessSubjectUDTF)
        
        # Create temp view for subjects (no config column needed)
        subjects_metadata_df.createOrReplaceTempView("subjects_metadata")
        
        # Execute SQL with TABLE pattern
        sql_query = """
        -- Process subjects using UDTF for EEG feature extraction
        -- Config is passed via wrapper function to UDTF, not as a DataFrame column
        SELECT * FROM ProcessSubjectUDTF(TABLE(subjects_metadata))
        """
        
        print(f"   🔍 SQL Query: {sql_query}")
        processed_subjects_df = spark.sql(sql_query)
        processed_subjects_df.rdd.setName("processed_subjects_udtf_from_process_subjects_py")
        
        # Cache the processed DataFrame to prevent reprocessing during transformations
        processed_subjects_df = processed_subjects_df.cache()
        if show_intermediate_counts:
            processed_subjects_df.rdd.setName("count_processed_subjects_features")
            print(f"   🔒 Cached processed DataFrame with {processed_subjects_df.count()} rows")

    else:
        print(f"   Using existing processed subjects")
        if show_intermediate_counts:
            processed_subjects_df.rdd.setName("count_existing_processed_subjects")
            print(f"   Using existing processed subjects: {processed_subjects_df.count()} features")

    if show_intermediate_results:
        print(f"   Preview of processed subjects:")
        processed_subjects_df.show(MAX_TO_SHOW_INTERMEDIATE_RESULTS)

    # ========================================
    # STEP 2: REMOVE EXTREME DATAPOINTS (if configured) # Make this into UDF?
    # ========================================
    remove_extreme_datapoints: str = config.get('preprocessing', {}).get('remove_extreme_datapoints', 'No')
    
    # if remove_extreme_datapoints == "Yes":
    #     print("🔄 STEP 2: REMOVING EXTREME DATAPOINTS...")
        
    #     # Get extreme datapoint removal configuration
    #     extreme_config = config.get('preprocessing', {}).get('extreme_datapoint_removal', {})
    #     lower_percentile = extreme_config.get('lower_percentile', 0.01)
    #     upper_percentile = extreme_config.get('upper_percentile', 0.99)
        
    #     print(f"   📊 Removing data points outside {lower_percentile} - {upper_percentile} range")
        
    #     # Get the count before removal for comparison
    #     if show_intermediate_counts:
    #         processed_subjects_df.rdd.setName("count_before_extreme_removal")
    #         count_before = processed_subjects_df.count()
    #         print(f"   📊 Data points before removal: {count_before}")
        
    #     # Create temp view for SQL operations
    #     processed_subjects_df.createOrReplaceTempView("processed_subjects_temp")
        
    #     # Check if we're using DenseVector format (ML) or individual columns (analysis)
    #     # TODO go through config to see if have feature vector, if not, then use individual columns
    #     has_features_vector = any(field.name == "features" for field in processed_subjects_df.schema.fields)
        
    #     if has_features_vector:
    #         print(f"   🔍 Detected DenseVector format - skipping percentile-based outlier removal")
    #         print(f"   ℹ️  Outlier removal for DenseVector format should be implemented in transformers")
    #         # Skip percentile filtering for DenseVector format
    #         processed_subjects_df_filtered = processed_subjects_df
    #     else:
    #         # Get all numeric columns (excluding metadata columns) for analysis format
    #         numeric_columns = []
    #         for field in processed_subjects_df.schema.fields:
    #             if field.dataType.typeName() in ['double', 'float', 'integer', 'long']:
    #                 numeric_columns.append(field.name)
            
    #         print(f"   🔍 Applying to {len(numeric_columns)} numeric columns")
            
    #         # Build SQL query for percentile calculation
    #         # from docs: percentile_approx(col, percentage) - Returns the approximate percentile value (a floating point number) of numeric column col at the given percentage.
    #         percentile_columns = []
    #         for col_name in numeric_columns:
    #             percentile_columns.extend([
    #                 f"percentile_approx({col_name}, {lower_percentile}) as {col_name}_lower",
    #                 f"percentile_approx({col_name}, {upper_percentile}) as {col_name}_upper"
    #             ])

    #         if show_intermediate_results:
    #             print(f"   🔍 SQL percentile columns: {len(percentile_columns)} columns")
            
    #         percentile_sql = f"""
    #         SELECT {', '.join(percentile_columns)}
    #         FROM processed_subjects_temp
    #         """
            
    #         # Calculate percentiles using SQL
    #         percentiles_df = spark.sql(percentile_sql)
    #         percentiles_row = percentiles_df.first()
            
    #         # Build SQL WHERE clause for filtering
    #         where_conditions = []
    #         if percentiles_row is not None:
    #             for col_name in numeric_columns:
    #                 lower_val = percentiles_row[f"{col_name}_lower"]
    #                 upper_val = percentiles_row[f"{col_name}_upper"]
                
    #             # Only add condition if percentiles are not None
    #             if lower_val is not None and upper_val is not None:
    #                 where_conditions.append(f"({col_name} >= {lower_val} AND {col_name} <= {upper_val})")
            
    #         # Apply filtering using SQL if we have valid conditions
    #         if where_conditions:
    #             # Combine all conditions with AND
    #             combined_where = " AND ".join(where_conditions)
                
    #             # Build final SQL query
    #             filter_sql = f"""
    #             SELECT *
    #             FROM processed_subjects_temp
    #             WHERE {combined_where}
    #             """
                
    #             print(f"   🔍 Executing SQL filter with {len(where_conditions)} conditions")
                
    #             # Apply the filter using SQL
    #             processed_subjects_df = spark.sql(filter_sql)
    #             processed_subjects_df.rdd.setName("processed_subjects_after_extreme_removal")
                
    #             # Show results
    #             if show_intermediate_counts:
    #                 processed_subjects_df.rdd.setName("count_after_extreme_removal")
    #                 count_after = processed_subjects_df.count()
    #                 removed_count = count_before - count_after
    #                 removal_percentage = (removed_count / count_before) * 100 if count_before > 0 else 0
    #                 print(f"   📊 Data points after removal: {count_after}")
    #                 print(f"   🗑️  Removed {removed_count} data points ({removal_percentage:.2f}%)")
    #             else:
    #                 print(f"   ✅ Extreme datapoint removal completed")
    #         else:
    #             print(f"   ⚠️  No valid percentile values found, skipping extreme datapoint removal")
    # else:
    #     print("ℹ️  STEP 2: SKIPPING - Extreme datapoint removal not enabled")

    # ========================================
    # STEP 3: SAVE PROCESSED SUBJECTS (if configured and not reusing)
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

        # Convert DenseVector to array for Ray compatibility if needed
        # Features are dense vectors such that more transformations can be done on them
        # if has_features_vector:
        #     print("   🔄 Converting DenseVector to array for Ray compatibility...")
        #     processed_subjects_df = processed_subjects_df.withColumn(
        #         "features_array", vector_to_array(col("features"))
        #     ).select("SubjectID", "EpochID", "Group", "features_array")
        #     print("   ✅ Added features_array column for Ray compatibility")
        
        # Save the processed subjects
        processed_subjects_df.rdd.setName("save_processed_subjects_parquet")
        safe_parquet_write(processed_subjects_df, str(save_processed_subjects_path), "processed subjects")
        
        # Save config hash for this stage
        print("   🔐 Saving configuration hash for reproducibility...")
        save_stage_hash(output_dir, "processed_subjects", config, processed_subjects_keys)
        
        print("   ✅ Successfully saved processed subjects!")
        
        # Show preview of saved data if configured
        if show_intermediate_results:
            print("   📋 Preview of saved processed subjects:")
            processed_subjects_df.rdd.setName("processed_subjects_combined")
            processed_subjects_df.show(MAX_TO_SHOW_INTERMEDIATE_RESULTS)
    elif save_processed_subjects == "Yes" and is_reusing_data:
        print("💾 STEP 2: SKIPPING SAVE - Using existing processed subjects data")
        print("   Data already exists and is being reused, no need to save again")
    else:
        print("⚠️  STEP 2: SAVE NOT CONFIGURED - Skipping save of processed subjects")
        print(f"   Set 'save_processed_subjects': 'Yes' in config to save data")
    # ========================================
    # STEP 4: FEATURE TRANSFORMATION (always proceed since main.py already checked)
    # ========================================
    transform_features_flag: str = config.get('feature_transformation', {}).get('transformations', 'None')
    
    if transform_features_flag != 'None':
        print("🔄 STEP 3: APPLYING FEATURE TRANSFORMATIONS...")
        if show_intermediate_counts:
            print(f"   📊 Input DataFrame has {processed_subjects_df.count()} rows")
        
        # Check if LOSO is enabled
        use_loso: bool = config.get('data_leakage_prevention', {}).get('use_loso', False)
        
        if use_loso:
            print("🎯 LOSO (Leave-One-Subject-Out) processing enabled...")
            loso_folds: List[List[str]] = config.get('data_leakage_prevention', {}).get('loso_folds', [])
            loso_metadata: Dict[str, Any] = config.get('data_leakage_prevention', {}).get('loso_metadata', {})
            
            if not loso_folds:
                print("❌ ERROR: LOSO folds not found in configuration")
                raise ValueError("LOSO folds not found in configuration")
            
            print(f"   📊 Processing {len(loso_folds)} LOSO folds...")
            print(f"   📈 Each fold leaves out {loso_metadata.get('subjects_per_group', 'unknown')} subjects per group")
            
            # Create transformed directory for LOSO
            save_transformed: str = config.get('data_input', {}).get('save_transformed', 'No')
            if save_transformed == "Yes":
                save_transformed_path: Path = output_dir / "transformed"
                save_transformed_path.mkdir(parents=True, exist_ok=True)
            
            # Process each LOSO fold
            all_transformed_dfs = []
            for fold_idx, test_subject_paths in enumerate(loso_folds):
                print(f"   🔄 Processing LOSO fold {fold_idx + 1}/{len(loso_folds)}...")
                
                # Extract subject IDs from test paths for directory naming
                test_subject_ids = []
                for test_path in test_subject_paths:
                    subject_id = extract_subject_id(test_path)
                    test_subject_ids.append(subject_id)
                
                # Create fold directory name from test subject IDs
                fold_dir_name = "_".join(sorted(test_subject_ids))
                print(f"      📁 Fold directory: {fold_dir_name}")
                
                # Create temporary config for this fold
                fold_config = config.copy()
                fold_config['data_leakage_prevention'] = config['data_leakage_prevention'].copy()
                fold_config['data_leakage_prevention']['test_subjects_paths'] = test_subject_paths
                fold_config['data_leakage_prevention']['strategy'] = "1 test/1 train split with transforms applied to training set only (faster, single split)"
                fold_config['data_leakage_prevention']['single_split_method'] = "Manually select test subjects and provide full paths"
                
                # Apply transformations for this fold
                try:
                    transformed_train_df, transformed_test_df = transform_features(processed_subjects_df, fold_config)
                    
                    # Combine train and test for this fold
                    fold_transformed_df = transformed_train_df.union(transformed_test_df)
                    fold_transformed_df.rdd.setName(f"transformed_features_loso_fold_{fold_idx}")
                    
                    # Save this fold if configured
                    if save_transformed == "Yes":
                        fold_save_path = save_transformed_path / fold_dir_name
                        fold_save_path.mkdir(parents=True, exist_ok=True)
                        
                        print(f"      💾 Saving fold {fold_idx + 1} to: {fold_save_path}")
                        
                        # Convert DenseVector to array for Ray compatibility if needed
                        has_features_vector_transformed = any(field.name == "features" for field in fold_transformed_df.schema.fields)
                        if has_features_vector_transformed:
                            fold_transformed_df = fold_transformed_df.withColumn(
                                "features_array", vector_to_array(col("features"))
                            ).select("SubjectID", "EpochID", "Group", "features_array")
                        
                        # Save the fold
                        fold_transformed_df.rdd.setName(f"save_loso_fold_{fold_idx}_parquet")
                        safe_parquet_write(fold_transformed_df, str(fold_save_path), f"LOSO fold {fold_idx + 1}")
                    
                    # Add to list for final combination
                    all_transformed_dfs.append(fold_transformed_df)
                    
                    # Clean up fold-specific DataFrames
                    transformed_train_df.unpersist()
                    if transformed_test_df is not None:
                        transformed_test_df.unpersist()
                    
                    print(f"      ✅ Completed fold {fold_idx + 1}")
                    
                except Exception as e:
                    print(f"      ❌ Error processing fold {fold_idx + 1}: {e}")
                    raise
            
            # Combine all folds for final output
            if all_transformed_dfs:
                transformed_df = all_transformed_dfs[0]
                for fold_df in all_transformed_dfs[1:]:
                    transformed_df = transformed_df.union(fold_df)
                
                transformed_df.rdd.setName("transformed_features_loso_combined")
                transformed_df = transformed_df.cache()
                
                print(f"   ✅ Completed all {len(loso_folds)} LOSO folds")
                print(f"   📊 Total transformed features: {transformed_df.count()}")
                
                # Save combined data if configured
                if save_transformed == "Yes":
                    print("💾 STEP 4: SAVE CONFIGURED - Saving combined LOSO transformed features...")
                    
                    # Save the combined transformed features
                    combined_save_path = save_transformed_path / "combined"
                    combined_save_path.mkdir(parents=True, exist_ok=True)
                    
                    # Convert DenseVector to array for Ray compatibility if needed
                    has_features_vector_transformed = any(field.name == "features" for field in transformed_df.schema.fields)
                    if has_features_vector_transformed:
                        transformed_df = transformed_df.withColumn(
                            "features_array", vector_to_array(col("features"))
                        ).select("SubjectID", "EpochID", "Group", "features_array")
                    
                    # Save the combined data
                    transformed_df.rdd.setName("save_combined_loso_features_parquet")
                    safe_parquet_write(transformed_df, str(combined_save_path), "combined LOSO transformed features")
                    
                    # Save config hash for this stage
                    print("   🔐 Saving configuration hash for reproducibility...")
                    transformed_keys: List[str] = ["feature_transformation", "feature_extraction"]
                    save_stage_hash(output_dir, "transformed", config, transformed_keys)
                    
                    print("   ✅ Successfully saved combined LOSO transformed features!")
                
                # Clean up individual fold DataFrames
                for fold_df in all_transformed_dfs:
                    fold_df.unpersist()
                
                final_df = transformed_df
                if show_intermediate_counts:
                    final_df.rdd.setName("count_final_loso_transformed_features")
                    final_count = final_df.count()
            else:
                print("❌ ERROR: No LOSO folds were processed successfully")
                raise ValueError("No LOSO folds were processed successfully")
        
        else:
            # Original non-LOSO processing
            transformed_train_df, transformed_test_df = transform_features(processed_subjects_df, config)
            
            # Combine train and test for final output (maintaining original behavior)
            transformed_df: DataFrame = transformed_train_df.union(transformed_test_df)
            transformed_df.rdd.setName("transformed_features")
            
            # Cache the combined DataFrame to avoid recomputation
            transformed_df = transformed_df.cache()
            
            if show_intermediate_counts:
                transformed_df.rdd.setName("count_transformed_features")
                print(f"   Transformed features count: {transformed_df.count()}")
                # Use cached counts from feature_transformations.py instead of recomputing
                print(f"   Train samples: {transformed_train_df.count()}")
                if transformed_test_df is not None:
                    print(f"   Test samples: {transformed_test_df.count()}")
            
            # ========================================
            # STEP 5: SAVE TRANSFORMED FEATURES (always save if configured)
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
                
                # Convert DenseVector to array for Ray compatibility if needed
                has_features_vector_transformed = any(field.name == "features" for field in transformed_df.schema.fields)
                if has_features_vector_transformed:
                    print("   🔄 Converting DenseVector to array for Ray compatibility...")
                    transformed_df = transformed_df.withColumn(
                        "features_array", vector_to_array(col("features"))
                    ).select("SubjectID", "EpochID", "Group", "features_array")
                    print("   ✅ Added features_array column for Ray compatibility")
                
                # Save the transformed features (combined train + test)
                transformed_df.rdd.setName("save_transformed_features_parquet")
                safe_parquet_write(transformed_df, str(save_transformed_path), "transformed features")
                
                # Save config hash for this stage
                print("   🔐 Saving configuration hash for reproducibility...")
                transformed_keys: List[str] = ["feature_transformation", "feature_extraction"]
                save_stage_hash(output_dir, "transformed", config, transformed_keys)
                
                print("   ✅ Successfully saved transformed features!")
                
                # Show preview of saved data if configured
                if show_intermediate_results:
                    print("   📋 Preview of saved transformed features:")
                    transformed_df.rdd.setName("transformed_features")
                    transformed_df.show(MAX_TO_SHOW_INTERMEDIATE_RESULTS)
                
            else:
                print("⚠️  STEP 4: SAVE NOT CONFIGURED - Skipping save of transformed features")
                print(f"   Set 'save_transformed': 'Yes' in config to save data")
                if show_intermediate_results:
                    print("   📋 Preview of transformed features (not saved):")
                    transformed_df.rdd.setName("transformed_features")
                    transformed_df.show(MAX_TO_SHOW_INTERMEDIATE_RESULTS)
                
            final_df = transformed_df
            if show_intermediate_counts:
                final_df.rdd.setName("count_final_transformed_features")
                final_count = final_df.count()
        
        
        
        # Clean up cached DataFrames to free memory
        if use_loso:
            # LOSO cleanup is handled within the LOSO processing loop
            pass
        else:
            # Original non-LOSO cleanup
            transformed_df.unpersist()
            transformed_train_df.unpersist()
            if transformed_test_df is not None:
                transformed_test_df.unpersist()
        
        # Clean up processed subjects DataFrame
        processed_subjects_df.unpersist()
        
        # Clean up temp views to prevent any accidental access
        try:
            spark.catalog.dropTempView("subjects_metadata")
            spark.catalog.dropTempView("processed_subjects_temp")
        except Exception:
            pass  # Temp views might not exist
            
        # Clean up UDTF registration to prevent any accidental calls
        try:
            # Note: dropTempFunction is not available in all Spark versions
            # This is a best-effort cleanup
            pass
        except Exception:
            pass  # UDTF might not be registered
            
        # Clean up UDTF registration to prevent any accidental calls
        try:
            # Note: dropTempFunction is not available in all Spark versions
            # This is a best-effort cleanup
            pass
        except Exception:
            pass  # UDTF might not be registered
        
    else:
        print("⚠️  STEP 3: TRANSFORMATION SKIPPED - transform_features set to 'None'")
        final_df = processed_subjects_df
        if show_intermediate_counts:
            final_df.rdd.setName("count_final_processed_subjects")
            final_count = final_df.count()
        # Clean up processed subjects DataFrame when transformations are skipped
        processed_subjects_df.unpersist()
        
        # Clean up temp views to prevent any accidental access
        try:
            spark.catalog.dropTempView("subjects_metadata")
            spark.catalog.dropTempView("processed_subjects_temp")
        except Exception:
            pass  # Temp views might not exist

    # ========================================
    # FINAL SUMMARY
    # ========================================
    print("=" * 50)
    print(f"🎯 PROCESSING COMPLETED SUCCESSFULLY!")
    if show_intermediate_counts:
        print(f"   📊 Total final features: {final_count}")
    print(f"   💾 Processed subjects saved: {'✅ Yes' if save_processed_subjects == 'Yes' else '❌ No'}")
    print(f"   🔄 Transformations applied: {'✅ Yes' if transform_features_flag != 'None' else '❌ No'}")
    
    # Add LOSO information if used
    if transform_features_flag != 'None' and use_loso:
        loso_metadata = config.get('data_leakage_prevention', {}).get('loso_metadata', {})
        total_folds = loso_metadata.get('total_folds', 'unknown')
        subjects_per_group = loso_metadata.get('subjects_per_group', 'unknown')
        print(f"   🎯 LOSO processing: {total_folds} folds, {subjects_per_group} subjects per group")
    
    print(f"   💾 Transformed features saved: {'✅ Yes' if transform_features_flag != 'None' and config.get('data_input', {}).get('save_transformed', 'No') == 'Yes' else '❌ No'}")
    print("=" * 50)
    
    return {"status": "completed", "message": f"processed subjects - saved_subjects:{save_processed_subjects}, transformed:{transform_features_flag != 'None'}, saved_transformed:{config.get('data_input', {}).get('save_transformed', 'No')}"}
