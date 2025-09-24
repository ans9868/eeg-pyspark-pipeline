from typing import Any, Dict, List, Tuple, Union
from pathlib import Path
import os
import shutil
import tempfile
import yaml

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import StructType
from pyspark.sql.functions import col
from pyspark.ml.functions import vector_to_array

from eeg_spark_etl.features.feature_transformations import transform_features
# ProcessSubjectUDTF is now created via factory function make_process_subject_udtf
from eeg_spark_etl.core.data_io import check_stage_reuse_robust, save_stage_hash, load_stage_data
from eeg_spark_etl.core.schema_definition import get_feature_schema, get_subject_schema
from eeg_spark_etl.utils import extract_subject_id
from pyspark.ml.feature import StringIndexer

# Import UnifiedConfigHandler for type hints
try:
    from config_handler import UnifiedConfigHandler
except ImportError:
    # Fallback for when config_handler is not available
    UnifiedConfigHandler = None

MAX_TO_SHOW_INTERMEDIATE_RESULTS = 1


def encode_groups_to_labels(df: DataFrame, config: 'UnifiedConfigHandler', show_intermediate_counts: bool = False) -> DataFrame:
    """
    Encode group column to numeric labels for ML training using Spark's StringIndexer.
    
    Args:
        df: DataFrame with potential 'Group' and 'label' columns
        config: UnifiedConfigHandler
        
    Returns:
        DataFrame with 'label' column (either existing or newly created)
    """
    print("🔄 Checking for group/label encoding requirements...")
    
    # Check which columns exist
    has_group = "Group" in df.columns
    has_label = "label" in df.columns
    
    if has_label and not has_group:
        print("   ✅ Label column already exists, no Group column - returning DataFrame as-is")
        # Add debugging to check label distribution
        if show_intermediate_counts:
            label_counts = df.groupBy("label").count().orderBy("label")
            print(f"   📊 Existing label distribution:")
            for row in label_counts.collect():
                print(f"      Label {row['label']}: {row['count']} samples")
        return df
    elif not has_group and not has_label:
        print("   ❌ ERROR: Neither 'Group' nor 'label' column found in DataFrame")
        print(f"   📋 Available columns: {df.columns}")
        raise ValueError("DataFrame must contain either 'Group' column for encoding or 'label' column for ML training")
    elif has_group and not has_label:
        print("   🔄 Group column found, no label column - encoding groups to labels...")
        
        # Create StringIndexer with alphabetical ascending order
        string_indexer = StringIndexer(
            inputCol="Group", 
            outputCol="label",
            stringOrderType="alphabetAsc",  # Alphabetical ascending order
            handleInvalid="error"  # Throw error for unseen groups
        )
        
        # Fit the indexer on the data
        print("   🔧 Fitting StringIndexer on group data...")
        indexer_model = string_indexer.fit(df)
        
        # Transform the data to add labels
        df_with_labels = indexer_model.transform(df)
        
        # Get the mapping for display
        labels = indexer_model.labels
        label_mapping = {group: idx for idx, group in enumerate(labels)}
        
        print(f"   ✅ Encoded {len(labels)} groups to labels: {label_mapping}")
        print(f"   📊 Label distribution:")
        
        # Show label distribution
        if show_intermediate_counts:
            label_counts = df_with_labels.groupBy("label", "Group").count().orderBy("label")
            for row in label_counts.collect():
                print(f"      Label {row['label']} ({row['Group']}): {row['count']} samples")
        
        df_with_labels = df_with_labels.drop("Group")
        return df_with_labels
    else:
        # Both Group and label columns exist
        print("   ❌ ERROR: Both 'Group' and 'label' columns found - this is ambiguous")
        print(f"   📋 Available columns: {df.columns}")
        raise ValueError("DataFrame contains both 'Group' and 'label' columns - this is ambiguous. Please ensure only one exists.")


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


def save_transformed_data(
    transformed_train_df: DataFrame,
    output_dir: Path,
    config: Union['UnifiedConfigHandler', Dict[str, Any]],
    strategy_type: str,
    transformed_test_df: DataFrame = None,
    fold_info: Dict[str, Any] = None,
    show_intermediate_results: bool = False,
    show_intermediate_counts: bool = False
) -> None:
    """
    Reusable function to save transformed data for all strategies (transform all, 1 train/1 test, LPSO).

    Args:
        transformed_train_df: DataFrame with training data to save
        transformed_test_df: DataFrame with test data to save (can be None for all_data_together)
        output_dir: Base output directory
        config: UnifiedConfigHandler instance or legacy configuration dictionary
        strategy_type: Type of strategy ('lpso', 'train_test_split', 'all_data_together')
        fold_info: Dictionary with fold information (for LPSO)
        show_intermediate_results: Whether to show intermediate results
        show_intermediate_counts: Whether to show intermediate counts
    """
    # Handle both UnifiedConfigHandler and legacy dict
    if hasattr(config, 'save_transformed'):
        save_transformed_flag = config.save_transformed
    else:
        save_transformed_flag = config.get('data_input', {}).get('save_transformed', 'No') == 'Yes'

    save_transformed: str = "Yes" if save_transformed_flag else "No"
    
    if save_transformed != "Yes":
        print("⚠️  SAVE NOT CONFIGURED - Skipping save of transformed features")
        print(f"   Set 'save_transformed': 'Yes' in config to save data")
        if show_intermediate_results:
            print("   📋 Preview of transformed features (not saved):")
            if transformed_train_df is not None:
                transformed_train_df.rdd.setName("transformed_train_features")
                transformed_train_df.show(MAX_TO_SHOW_INTERMEDIATE_RESULTS)
            if transformed_test_df is not None:
                transformed_test_df.rdd.setName("transformed_test_features")
                transformed_test_df.show(MAX_TO_SHOW_INTERMEDIATE_RESULTS)
        return
    
    # Create base transformed directory
    save_transformed_path: Path = output_dir / "transformed"
    save_transformed_path.mkdir(parents=True, exist_ok=True)
    
    # Helper function to convert DenseVector to array for Ray compatibility
    def convert_for_ray_compatibility(df: DataFrame) -> DataFrame:
        if df is None:
            return None
        has_features_vector = any(field.name == "features" for field in df.schema.fields)
        if has_features_vector:
            print("   🔄 Converting DenseVector to array for Ray compatibility...")
            df = df.withColumn(
                "features_array", vector_to_array(col("features"))
            ).select("SubjectID", "EpochID", "label", "features_array")
            print("   ✅ Added features_array column for Ray compatibility")
        return df
    
    # Convert both DataFrames for Ray compatibility
    transformed_train_df = convert_for_ray_compatibility(transformed_train_df)
    transformed_test_df = convert_for_ray_compatibility(transformed_test_df)
    
    if show_intermediate_counts:
        if transformed_train_df is not None:
            transformed_train_df.rdd.setName("count_transformed_train_features_for_save")
            print(f"   📊 Train data shape: {transformed_train_df.count()} rows")
        if transformed_test_df is not None:
            transformed_test_df.rdd.setName("count_transformed_test_features_for_save")
            print(f"   📊 Test data shape: {transformed_test_df.count()} rows")
    
    # Determine save path based on strategy type
    if strategy_type == 'lpso':
        if fold_info and fold_info.get('is_lpso_fold'):
            # LPSO individual fold: save in subdirectory named after test subjects
            test_subject_ids = fold_info.get('test_subject_ids', [])
            fold_dir_name = "_".join(sorted(test_subject_ids))
            fold_save_path = save_transformed_path / fold_dir_name
            fold_save_path.mkdir(parents=True, exist_ok=True)
            
            # Create train_data and test_data subdirectories
            train_data_path = fold_save_path / "train_data"
            test_data_path = fold_save_path / "test_data"
            train_data_path.mkdir(parents=True, exist_ok=True)
            test_data_path.mkdir(parents=True, exist_ok=True)
            
            print(f"   📁 Saving LPSO fold to: {fold_save_path}")
            print(f"      📁 Train data: {train_data_path}")
            print(f"      📁 Test data: {test_data_path}")
            
            # Save train data
            if transformed_train_df is not None:
                transformed_train_df.rdd.setName(f"save_lpso_fold_{fold_info.get('fold_idx', 'unknown')}_train_parquet")
                safe_parquet_write(transformed_train_df, str(train_data_path), f"LPSO fold {fold_info.get('fold_idx', 'unknown')} train data")
            
            # Save test data
            if transformed_test_df is not None:
                transformed_test_df.rdd.setName(f"save_lpso_fold_{fold_info.get('fold_idx', 'unknown')}_test_parquet")
                safe_parquet_write(transformed_test_df, str(test_data_path), f"LPSO fold {fold_info.get('fold_idx', 'unknown')} test data")
            
        elif fold_info and fold_info.get('is_lpso_combined'):
            # LPSO combined: Skip saving combined directory to prevent data leakage
            print("   ⚠️  Skipping combined LPSO directory to prevent data leakage")
            print("   💡 Use individual fold directories for proper cross-validation")
            
            # Save config hash for this stage (but not the data)
            print("   🔐 Saving configuration hash for reproducibility...")
            transformed_keys: List[str] = ["feature_transformation", "feature_extraction"]
            save_stage_hash(output_dir, "transformed", config_handler, transformed_keys)
            
            print("   ✅ Configuration saved (combined data skipped for data leakage prevention)")
            
    elif strategy_type == 'train_test_split':
        # 1 train/1 test split: save in train_test_split subdirectory
        train_test_save_path = save_transformed_path / "train_test_split"
        train_test_save_path.mkdir(parents=True, exist_ok=True)
        
        # Create train_data and test_data subdirectories
        train_data_path = train_test_save_path / "train_data"
        test_data_path = train_test_save_path / "test_data"
        train_data_path.mkdir(parents=True, exist_ok=True)
        test_data_path.mkdir(parents=True, exist_ok=True)
        
        print(f"   📁 Saving train/test split data to: {train_test_save_path}")
        print(f"      📁 Train data: {train_data_path}")
        print(f"      📁 Test data: {test_data_path}")
        
        # Save train data
        if transformed_train_df is not None:
            transformed_train_df.rdd.setName("save_train_test_split_train_features_parquet")
            safe_parquet_write(transformed_train_df, str(train_data_path), "train/test split train features")
        
        # Save test data
        if transformed_test_df is not None:
            transformed_test_df.rdd.setName("save_train_test_split_test_features_parquet")
            safe_parquet_write(transformed_test_df, str(test_data_path), "train/test split test features")
        
        # Save config hash for this stage
        print("   🔐 Saving configuration hash for reproducibility...")
        transformed_keys: List[str] = ["feature_transformation", "feature_extraction"]
        save_stage_hash(output_dir, "transformed", config_handler, transformed_keys)
        
        print("   ✅ Successfully saved train/test split transformed features!")
        
    elif strategy_type == 'within_subject_split':
        # Within-subject split: save in within_subject_split subdirectory
        within_subject_save_path = save_transformed_path / "within_subject_split"
        within_subject_save_path.mkdir(parents=True, exist_ok=True)
        
        # Create train_data and test_data subdirectories
        train_data_path = within_subject_save_path / "train_data"
        test_data_path = within_subject_save_path / "test_data"
        train_data_path.mkdir(parents=True, exist_ok=True)
        test_data_path.mkdir(parents=True, exist_ok=True)
        
        print(f"   📁 Saving within-subject split data to: {within_subject_save_path}")
        print(f"      📁 Train data: {train_data_path}")
        print(f"      📁 Test data: {test_data_path}")
        
        # Save train data
        if transformed_train_df is not None:
            transformed_train_df.rdd.setName("save_within_subject_split_train_features_parquet")
            safe_parquet_write(transformed_train_df, str(train_data_path), "within-subject split train features")
        
        # Save test data
        if transformed_test_df is not None:
            transformed_test_df.rdd.setName("save_within_subject_split_test_features_parquet")
            safe_parquet_write(transformed_test_df, str(test_data_path), "within-subject split test features")
        
        # Save config hash for this stage
        print("   🔐 Saving configuration hash for reproducibility...")
        transformed_keys: List[str] = ["feature_transformation", "feature_extraction", "data_leakage_prevention"]
        save_stage_hash(output_dir, "transformed", config_handler, transformed_keys)
        
        print("   ✅ Successfully saved within-subject split transformed features!")
        
    elif strategy_type == 'all_data_together':
        # Transform all together: save in all_data_together subdirectory
        all_data_save_path = save_transformed_path / "all_data_together"
        all_data_save_path.mkdir(parents=True, exist_ok=True)
        
        # Create train_data and test_data subdirectories
        train_data_path = all_data_save_path / "train_data"
        test_data_path = all_data_save_path / "test_data"
        train_data_path.mkdir(parents=True, exist_ok=True)
        test_data_path.mkdir(parents=True, exist_ok=True)
        
        print(f"   📁 Saving all data together to: {all_data_save_path}")
        print(f"      📁 Train data: {train_data_path}")
        print(f"      📁 Test data: {test_data_path} (empty for all_data_together)")
        
        # For all_data_together, all data goes to train_data, test_data remains empty
        if transformed_train_df is not None:
            transformed_train_df.rdd.setName("save_all_data_together_train_features_parquet")
            safe_parquet_write(transformed_train_df, str(train_data_path), "all data together train features")
        
        # test_data directory will be empty for all_data_together strategy
        print("   ℹ️  Test data directory left empty for all_data_together strategy")
        
        # Save config hash for this stage
        print("   🔐 Saving configuration hash for reproducibility...")
        transformed_keys: List[str] = ["feature_transformation", "feature_extraction"]
        save_stage_hash(output_dir, "transformed", config_handler, transformed_keys)
        
        print("   ✅ Successfully saved all data together transformed features!")
    
    # Show preview of saved data if configured
    if show_intermediate_results:
        print("   📋 Preview of saved transformed features:")
        if transformed_train_df is not None:
            print("   📋 Train data preview:")
            transformed_train_df.rdd.setName("transformed_train_features")
            transformed_train_df.show(MAX_TO_SHOW_INTERMEDIATE_RESULTS)
        if transformed_test_df is not None:
            print("   📋 Test data preview:")
            transformed_test_df.rdd.setName("transformed_test_features")
            transformed_test_df.show(MAX_TO_SHOW_INTERMEDIATE_RESULTS)


def process_subjects(spark: SparkSession, config_handler: 'UnifiedConfigHandler' = None) -> Dict[str, str]:
    """
    Processes all subjects using PySpark DataFrames, applying transformations and returning status.
    Handles processed_subjects stage and transformation stage.
    Main.py already checked for existing transformed data, so this will always proceed to transformation.

    Args:
        spark: SparkSession instance
        config_handler: UnifiedConfigHandler instance
    """
    # Use UnifiedConfigHandler
    if config_handler is None:
        print("❌ No config provided to process_subjects")
        raise ValueError("Config is required - cannot proceed")

    print("✅ process_subjects: Using UnifiedConfigHandler")
    print(f"   📋 Config project: {config_handler.project_name}")
    use_config_handler = True
    # Get raw config for legacy functions that still need it
    config = config_handler.get_raw_config()

    # No need to validate configuration - it was validated in main.py
    print("🔧 Configuration already validated in main.py")

    # Get output directory and project info using config handler when available
    if use_config_handler:
        output_dir: Path = config_handler.output_dir
        groups: Dict[str, List[str]] = config_handler.groups
    else:
        # Legacy dict access
        project_config: Dict[str, Any] = config.get('project', {})
        project_name: str = project_config.get('name', 'eeg_pipeline')
        base_output_dir: str = project_config.get('output_dir', './data')
        output_dir: Path = Path(base_output_dir) / project_name
        groups: Dict[str, List[str]] = config.get("data_input", {}).get("groups", {})

    print(f"🔄 Processing subjects using DataFrames...")
    print(f"   📁 Output directory: {output_dir}")

    # Extract subjects from the config and create DataFrame with proper schema
    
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
    
    # Get display settings from config using config handler when available
    if use_config_handler:
        show_intermediate_results = config_handler.show_intermediate_results
        show_intermediate_counts = config_handler.show_intermediate_counts
    else:
        # Legacy dict access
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
    if use_config_handler:
        reuse_processed_subjects_flag = config_handler.reuse_processed_subjects
        processed_subjects_keys: List[str] = config_handler.processed_subjects_keys
    else:
        # Legacy dict access
        reuse_processed_subjects_flag = config.get('data_input', {}).get('reuse_processed_subjects', 'No') == 'Yes'
        processed_subjects_keys: List[str] = ["feature_extraction", "preprocessing"]

    processed_subjects_path: Path = output_dir / "processed_subjects"
    reuse_processed_subjects: str = "Yes" if reuse_processed_subjects_flag else "No"
    
    print(f"🔍 Checking for existing processed subjects data...")
    print(f"   Reuse flag: {reuse_processed_subjects}")
    print(f"   Check path: {processed_subjects_path}")
    
    # Track whether we're reusing existing data
    is_reusing_data: bool = False
    
    # Check if we can reuse existing processed subjects data
    can_reuse_data, reason_for_reuse_data = check_stage_reuse_robust(output_dir, "processed_subjects", config_handler, processed_subjects_keys, reuse_processed_subjects)
    
    # Get output format to determine schema
    if use_config_handler:
        output_format = config_handler.output_format
    else:
        # Legacy dict access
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
            processed_subjects_df = load_stage_data(spark, output_dir, "processed_subjects", config_handler)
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
            ProcessSubjectUDTF = make_process_subject_udtf(config_handler, schema, channel_names)
        else:
            ProcessSubjectUDTF = make_process_subject_udtf(config_handler, schema)
        
        # Update the initial schema for the DataFrame
        initial_schema = schema
        
        spark.udtf.register("ProcessSubjectUDTF", ProcessSubjectUDTF)
        
        # Create temp view for subjects (no config column needed)
        subjects_metadata_df.createOrReplaceTempView("subjects_metadata")
        
        sql_query = """
        -- Process subjects using UDTF for EEG feature extraction
        -- Config is passed via wrapper function to UDTF, not as a DataFrame column
        SELECT * FROM ProcessSubjectUDTF(TABLE(subjects_metadata))
        """
        
        # ! Execute the UDTF (ProcessSubjectUDTF) with TABLE pattern
        # when this calls the UDTF it will call the spark workes to complete this task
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
    # STEP 2: ENCODE GROUPS TO LABELS FOR ML (GLOBAL ENCODING)
    # ========================================
    print("🔄 STEP 2: ENCODING GROUPS TO LABELS FOR ML (GLOBAL ENCODING)...")
    
    # If we're reusing data, we need to ensure proper label encoding
    if is_reusing_data:
        print("   🔄 Reusing existing data - checking label encoding...")
        # Check if we have the Group column (needed for re-encoding)
        if "Group" not in processed_subjects_df.columns:
            print("   ⚠️  WARNING: No Group column found in reused data!")
            print("   🔄 Cannot re-encode labels without Group information")
            print("   💡 Consider deleting processed_subjects directory to force fresh processing")
        else:
            print("   ✅ Group column found - will re-encode labels properly")
    
    processed_subjects_df = encode_groups_to_labels(processed_subjects_df, config_handler, show_intermediate_counts)
    
    if show_intermediate_results:
        print(f"   Preview of processed subjects with labels:")
        processed_subjects_df.show(MAX_TO_SHOW_INTERMEDIATE_RESULTS)

    # ========================================
    # STEP 3: REMOVE EXTREME DATAPOINTS (if configured) 
    #  DEPRECATED: need to find a way to do this with spark dense vectors. Old method is at the bottom of the file.
    # ========================================
    # remove_extreme_datapoints: str = config.get('preprocessing', {}).get('remove_extreme_datapoints', 'No')
    

    # ========================================
    # STEP 4: SAVE PROCESSED SUBJECTS (if configured and not reusing)
    # ========================================
    if use_config_handler:
        save_processed_subjects_flag = config_handler.save_processed_subjects
    else:
        # Legacy dict access
        save_processed_subjects_flag = config.get('data_input', {}).get('save_processed_subjects', 'No') == 'Yes'

    save_processed_subjects: str = "Yes" if save_processed_subjects_flag else "No"
    
    if save_processed_subjects == "Yes" and not is_reusing_data:
        print("💾 STEP 4: SAVE CONFIGURED - Saving processed subjects...")
        # Create output directory
        save_processed_subjects_path: Path = output_dir / "processed_subjects"
        save_processed_subjects_path.mkdir(parents=True, exist_ok=True)
        
        print(f"   📁 Saving to directory: {save_processed_subjects_path}")
        if show_intermediate_counts:
            processed_subjects_df.rdd.setName("count_processed_subjects_for_save")
            print(f"   📊 Data shape: {processed_subjects_df.count()} rows")

        # Save the processed subjects
        processed_subjects_df.rdd.setName("save_processed_subjects_parquet")
        safe_parquet_write(processed_subjects_df, str(save_processed_subjects_path), "processed subjects")
        
        # Save config hash for this stage
        print("   🔐 Saving configuration hash for reproducibility...")
        save_stage_hash(output_dir, "processed_subjects", config_handler, processed_subjects_keys)
        
        print("   ✅ Successfully saved processed subjects!")
        
        # Show preview of saved data if configured
        if show_intermediate_results:
            print("   📋 Preview of saved processed subjects:")
            processed_subjects_df.rdd.setName("processed_subjects_combined")
            processed_subjects_df.show(MAX_TO_SHOW_INTERMEDIATE_RESULTS)
    elif save_processed_subjects == "Yes" and is_reusing_data:
        print("💾 STEP 4: SKIPPING SAVE - Using existing processed subjects data")
        print("   Data already exists and is being reused, no need to save again")
    else:
        print("⚠️  STEP 4: SAVE NOT CONFIGURED - Skipping save of processed subjects")
        print(f"   Set 'save_processed_subjects': 'Yes' in config to save data")
    # ========================================
    # STEP 5: FEATURE TRANSFORMATION (always proceed since main.py already checked)
    # ========================================
    if use_config_handler:
        transform_features_flag = config_handler.transform_features_flag
        # Handle both string and list formats
        if isinstance(transform_features_flag, list):
            transform_features_flag = transform_features_flag[0] if transform_features_flag else 'None'
    else:
        # Legacy dict access
        transform_features_flag: str = config.get('feature_transformation', {}).get('transformations', 'None')
    
    if transform_features_flag != 'None':
        print("🔄 STEP 5: APPLYING FEATURE TRANSFORMATIONS...")
        if show_intermediate_counts:
            print(f"   📊 Input DataFrame has {processed_subjects_df.count()} rows")
        
        # Check if LPSO is enabled
        if use_config_handler:
            use_lpso: bool = config_handler.uses_lpso
            lpso_folds: List[List[str]] = config_handler.lpso_folds or []
            lpso_metadata: Dict[str, Any] = config_handler.get_data_leakage_prevention_config().get('lpso_metadata', {})
        else:
            # Legacy dict access
            use_lpso: bool = config.get('data_leakage_prevention', {}).get('use_lpso', False)
            lpso_folds: List[List[str]] = config.get('data_leakage_prevention', {}).get('lpso_folds', [])
            lpso_metadata: Dict[str, Any] = config.get('data_leakage_prevention', {}).get('lpso_metadata', {})

        if use_lpso:
            print("🎯 LPSO (Leave-P-Subjects-Out) processing enabled...")
            
            if not lpso_folds:
                print("❌ ERROR: LPSO folds not found in configuration")
                raise ValueError("LPSO folds not found in configuration")
            
            print(f"   📊 Processing {len(lpso_folds)} LPSO folds...")
            print(f"   📈 Each fold leaves out {lpso_metadata.get('subjects_per_group', 'unknown')} subjects per group")
            
            # Create transformed directory for LPSO
            if use_config_handler:
                save_transformed_flag = config_handler.save_transformed
            else:
                # Legacy dict access
                save_transformed_flag = config.get('data_input', {}).get('save_transformed', 'No') == 'Yes'

            save_transformed: str = "Yes" if save_transformed_flag else "No"
            if save_transformed == "Yes":
                save_transformed_path: Path = output_dir / "transformed"
                save_transformed_path.mkdir(parents=True, exist_ok=True)
            
            # Process each LPSO fold
            all_transformed_dfs = []
            for fold_idx, test_subject_paths in enumerate(lpso_folds):
                print(f"   🔄 Processing LPSO fold {fold_idx + 1}/{len(lpso_folds)}...")
                
                # Extract subject IDs from test paths for directory naming
                test_subject_ids = []
                for test_path in test_subject_paths:
                    subject_id = extract_subject_id(test_path)
                    test_subject_ids.append(subject_id)
                
                print(f"      📁 Test subjects: {test_subject_ids}")
                
                # Create temporary config for this fold
                fold_config = config.copy()
                fold_config['data_leakage_prevention'] = config['data_leakage_prevention'].copy()
                fold_config['data_leakage_prevention']['test_subjects_paths'] = test_subject_paths
                fold_config['data_leakage_prevention']['strategy'] = "1 test/1 train split (inter subject split) with transforms applied to training set only (faster, single split)"
                fold_config['data_leakage_prevention']['single_split_method'] = "Manually select test subjects and provide full paths"
                
                # Create a new UnifiedConfigHandler with the modified config
                from config_handler import UnifiedConfigHandler
                
                # Create a temporary config file with the modified config
                with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
                    yaml.dump(fold_config, temp_file, default_flow_style=False)
                    temp_config_path = temp_file.name
                
                # Create UnifiedConfigHandler from the temporary file
                fold_config_handler = UnifiedConfigHandler(temp_config_path)
                
                # Clean up the temporary file
                os.unlink(temp_config_path)
                
                # Apply transformations for this fold
                try:
                    transformed_train_df, transformed_test_df = transform_features(
                        processed_subjects_df, 
                        fold_config_handler, 
                        fold_idx=fold_idx, 
                        lpso_folds=lpso_folds
                    )
                    
                    # Save this fold using the reusable function
                    fold_info = {
                        'is_lpso_fold': True,
                        'fold_idx': fold_idx + 1,
                        'test_subject_ids': test_subject_ids
                    }
                    save_transformed_data(
                        transformed_train_df, 
                        output_dir, 
                        fold_config_handler, 
                        strategy_type='lpso',
                        transformed_test_df=transformed_test_df,
                        fold_info=fold_info,
                        show_intermediate_results=show_intermediate_results,
                        show_intermediate_counts=show_intermediate_counts
                    )
                    
                    # Clean up fold-specific DataFrames
                    transformed_train_df.unpersist()
                    if transformed_test_df is not None:
                        transformed_test_df.unpersist()
                    
                    # Clean up temp views after each fold to prevent memory buildup
                    try:
                        spark.catalog.dropTempView("subjects_metadata")
                        spark.catalog.dropTempView("processed_subjects_temp")
                    except Exception:
                        pass  # Temp views might not exist
                    
                    print(f"      ✅ Completed fold {fold_idx + 1} with cleanup")
                    
                except Exception as e:
                    print(f"      ❌ Error processing fold {fold_idx + 1}: {e}")
                    raise
            
            # All LPSO folds completed - no need to combine since each fold is saved separately
            print(f"   ✅ Completed all {len(lpso_folds)} LPSO folds")
            print("💾 STEP 6: SAVE CONFIGURED - Individual fold directories saved")
            print("   ✅ Each fold saved in separate directory with train/test splits")
            print("   💡 Use individual fold directories for proper cross-validation")
            
            # Save config hash for this stage
            print("   🔐 Saving configuration hash for reproducibility...")
            transformed_keys: List[str] = ["feature_transformation", "feature_extraction"]
            save_stage_hash(output_dir, "transformed", config_handler, transformed_keys)
            
            # Set final_df to None since we don't have a combined DataFrame
            final_df = None
            if show_intermediate_counts:
                print("   📊 Individual fold directories saved - no combined DataFrame")
            
            # LPSO processing completed successfully - skip non-LPSO processing
            print("✅ LPSO processing completed - skipping non-LPSO processing")
        
        elif not use_lpso:
            # Original non-LPSO processing (only when use_lpso is False)
            print("🔄 Non-LPSO processing enabled...")
            transformed_train_df, transformed_test_df = transform_features(processed_subjects_df, config_handler, fold_idx=None, lpso_folds=None)
        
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
            # STEP 6: SAVE TRANSFORMED FEATURES (always save if configured)
            # ========================================
            # Determine strategy type for save function
            strategy = config_handler.data_leakage_strategy
            
            if '1 test/1 train split' in strategy:
                strategy_type = 'train_test_split'
            elif 'Within-subject' in strategy and 'train/test split' in strategy:
                strategy_type = 'within_subject_split'
            elif 'Transform all data together' in strategy:
                strategy_type = 'all_data_together'
            else:
                strategy_type = 'all_data_together'  # Default fallback
            
            # Save using the reusable function
            save_transformed_data(
                transformed_train_df, 
                output_dir, 
                config_handler, 
                strategy_type=strategy_type,
                transformed_test_df=transformed_test_df,
                fold_info=None,  # Not LPSO, so no fold info
                show_intermediate_results=show_intermediate_results,
                show_intermediate_counts=show_intermediate_counts
            )
                
            final_df = transformed_df
            if show_intermediate_counts:
                final_df.rdd.setName("count_final_transformed_features")
                final_count = final_df.count()
        
        # Clean up cached DataFrames to free memory
        if use_lpso:
            # LPSO cleanup - individual fold DataFrames are already cleaned up in the loop
            # No combined DataFrame to clean up since each fold is saved separately
            print("   🧹 LPSO cleanup: Individual fold DataFrames already cleaned up")
        elif not use_lpso:
            # Non-LPSO cleanup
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
            
    else:
        print("⚠️  STEP 5: TRANSFORMATION SKIPPED - transform_features set to 'None'")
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
    if show_intermediate_counts and final_df is not None:
        print(f"   📊 Total final features: {final_df.count()}")
    elif show_intermediate_counts and final_df is None and use_lpso:
        print(f"   📊 Individual fold directories saved - no combined count")
    print(f"   💾 Processed subjects saved: {'✅ Yes' if save_processed_subjects == 'Yes' else '❌ No'}")
    print(f"   🔄 Transformations applied: {'✅ Yes' if transform_features_flag != 'None' else '❌ No'}")
    
    # Add LPSO information if used
    if transform_features_flag != 'None' and use_lpso:
        lpso_metadata = config_handler.get_data_leakage_prevention_config().get('lpso_metadata', {})
        total_folds = lpso_metadata.get('total_folds', 'unknown')
        subjects_per_group = lpso_metadata.get('subjects_per_group', 'unknown')
        print(f"   🎯 LPSO processing: {total_folds} folds, {subjects_per_group} subjects per group")
        print(f"   🧹 Memory cleanup: Applied after each fold to prevent memory buildup")
    
    print(f"   💾 Transformed features saved: {'✅ Yes' if transform_features_flag != 'None' and config_handler.save_transformed else '❌ No'}")
    print("=" * 50)
    
    return {"status": "completed", "message": f"processed subjects - saved_subjects:{save_processed_subjects}, transformed:{transform_features_flag != 'None'}, saved_transformed:{config_handler.save_transformed}"}



# DEPRECATED - may include in the future a way of removing extreme datapoints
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