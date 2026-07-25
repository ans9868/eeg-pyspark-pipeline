from typing import Any, Dict, List, Optional, Tuple, Union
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
from eeg_spark_etl.core.data_io import check_stage_reuse_robust, save_stage_hash, load_stage_data, safe_parquet_write, save_transformed_data
from eeg_spark_etl.core.schema_definition import get_feature_schema, get_subject_schema
from eeg_spark_etl.utils import extract_subject_id, encode_groups_to_labels
from eeg_spark_etl.utils.raw_loader import load_raw_eeg
from pyspark.ml.feature import StringIndexer

# Import UnifiedConfigHandler for type hints
try:
    from config_handler import UnifiedConfigHandler
except ImportError:
    # Fallback for when config_handler is not available
    UnifiedConfigHandler = None

MAX_TO_SHOW_INTERMEDIATE_RESULTS = 1


def _safe_file_size_mb(file_path: str) -> float:
    """Get file size in MB, returning 0 on errors."""
    try:
        return os.path.getsize(file_path) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _read_memory_info_mb() -> Dict[str, float]:
    """
    Read memory info from /proc/meminfo when available.
    Returns values in MB. Missing keys default to 0.
    """
    mem_info = {"mem_total_mb": 0.0, "mem_available_mb": 0.0, "swap_free_mb": 0.0}
    meminfo_path = "/proc/meminfo"
    if not os.path.exists(meminfo_path):
        return mem_info

    try:
        with open(meminfo_path, "r") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 2:
                    continue
                key = parts[0].rstrip(":")
                value_kb = float(parts[1])
                value_mb = value_kb / 1024.0
                if key == "MemTotal":
                    mem_info["mem_total_mb"] = value_mb
                elif key == "MemAvailable":
                    mem_info["mem_available_mb"] = value_mb
                elif key == "SwapFree":
                    mem_info["swap_free_mb"] = value_mb
    except Exception:
        # Fall back to zeros when meminfo is unavailable/unreadable.
        return mem_info

    return mem_info


def _schedule_subject_batches_ffd(
    subject_data: List[Tuple[str, str, str]],
    target_batch_mb: float,
    max_subjects_per_batch: Optional[int],
) -> Tuple[List[List[Tuple[str, str, str]]], List[float]]:
    """
    Build subject batches using First-Fit Decreasing by file size.
    Returns (batches, batch_totals_mb).
    """
    # Decorate with file sizes and sort large->small.
    subject_with_sizes: List[Tuple[Tuple[str, str, str], float]] = []
    for row in subject_data:
        subject_with_sizes.append((row, _safe_file_size_mb(row[2])))
    subject_with_sizes.sort(key=lambda x: x[1], reverse=True)

    batches: List[List[Tuple[str, str, str]]] = []
    batch_totals_mb: List[float] = []

    for row, size_mb in subject_with_sizes:
        placed = False
        for i, batch in enumerate(batches):
            within_size_budget = (batch_totals_mb[i] + size_mb) <= target_batch_mb
            within_count_budget = (
                True
                if max_subjects_per_batch is None
                else len(batch) < max_subjects_per_batch
            )
            if within_size_budget and within_count_budget:
                batch.append(row)
                batch_totals_mb[i] += size_mb
                placed = True
                break

        if not placed:
            # Create a new batch (singleton when oversized).
            batches.append([row])
            batch_totals_mb.append(size_mb)

    return batches, batch_totals_mb


def _compute_batch_target_mb(config_handler: "UnifiedConfigHandler") -> Tuple[float, Dict[str, float]]:
    """
    Compute target batch size in MB from config and runtime memory.
    """
    pyspark_cfg = config_handler.get_pyspark_config()

    auto_batch_size = config_handler.auto_batch_size
    allow_swap = config_handler.allow_swap_for_budget
    memory_budget_percent = config_handler.memory_budget_percent
    safety_buffer_mb = config_handler.memory_safety_buffer_mb

    # Keep compatibility with older key from blueprint.
    hard_cap_mb = float(pyspark_cfg.get("batch_target_mb", 180.0))

    # Fallback to configured driver memory if /proc/meminfo unavailable.
    driver_memory_gb = float(pyspark_cfg.get("driver_memory", 6))
    driver_memory_mb = driver_memory_gb * 1024.0

    mem_info = _read_memory_info_mb()
    available_ram_mb = mem_info.get("mem_available_mb", 0.0) or driver_memory_mb
    available_swap_mb = mem_info.get("swap_free_mb", 0.0) if allow_swap else 0.0
    available_total_mb = available_ram_mb + available_swap_mb

    if auto_batch_size:
        computed_mb = (available_total_mb * (memory_budget_percent / 100.0)) - safety_buffer_mb
        target_batch_mb = max(256.0, computed_mb)
        if hard_cap_mb > 0:
            target_batch_mb = min(target_batch_mb, hard_cap_mb)
    else:
        target_batch_mb = max(256.0, hard_cap_mb)

    diagnostics = {
        "available_ram_mb": available_ram_mb,
        "available_swap_mb": available_swap_mb,
        "available_total_mb": available_total_mb,
        "memory_budget_percent": memory_budget_percent,
        "memory_safety_buffer_mb": safety_buffer_mb,
        "target_batch_mb": target_batch_mb,
        "batch_target_cap_mb": hard_cap_mb,
    }
    return target_batch_mb, diagnostics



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
    
    # Initialize with a placeholder schema; the UDTF section below replaces it
    # with the exact dynamic schema for ml/raw-waveform output.
    initial_schema = get_feature_schema("analysis")
    
    processed_subjects_df: DataFrame = spark.createDataFrame([], initial_schema)
    processed_subjects_df.rdd.setName("processed_subjects_df")
    
    if can_reuse_data:
        print(f"✅ {reason_for_reuse_data}")
        try:
            processed_subjects_df = load_stage_data(spark, output_dir, "processed_subjects", config_handler)
            # TODO: Future optimization - Consider repartition() here if data is heavily skewed
            # Example: processed_subjects_df = processed_subjects_df.repartition(num_partitions)
            # Useful when: Loaded data has uneven partition sizes or needs redistribution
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
        # Check for cross-experiment reuse if flag is enabled
        if use_config_handler and config_handler.reuse_processed_subjects_across_experiments:
            print("\n🔍 CROSS-EXPERIMENT PROCESSED SUBJECTS REUSE CHECK")
            print("=" * 50)
            
            from eeg_spark_etl.core.data_io import check_and_setup_processed_subjects_reuse
            
            can_reuse_cross, reason_cross = check_and_setup_processed_subjects_reuse(output_dir, config_handler)
            
            if can_reuse_cross:
                print(f"✅ Cross-experiment reuse successful: {reason_cross}")
                try:
                    processed_subjects_df = load_stage_data(spark, output_dir, "processed_subjects", config_handler)
                    if show_intermediate_counts:
                        print(f"   ✅ Loaded {processed_subjects_df.count()} processed subjects")
                    else:
                        print(f"   ✅ Loaded existing processed subjects from cross-experiment reuse")
                    
                    # Skip processing and go directly to transformations
                    print("🔄 STEP 1: SKIPPING - Using cross-experiment processed subjects data")
                    is_reusing_data = True
                except Exception as e:
                    print(f"❌ Error loading cross-experiment data: {e}")
                    print("🔄 STEP 1: PROCEEDING - Processing subjects (feature extraction)...")
            else:
                print(f"⚠️  {reason_cross}")
                print("🔄 STEP 1: PROCEEDING - Processing subjects (feature extraction)...")
        else:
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
            import numpy as np
            
            raw_sample = load_raw_eeg(sample_subject["Path"], preload=False, verbose=False)
            channel_names = raw_sample.info['ch_names']
            
            schema = get_feature_schema("ml", channel_names, config)
            print(f"✅ Generated ML schema with {len(schema.fields)} fields")
        elif output_format == "raw-waveform":
            print("🔄 Using raw-waveform schema for deep learning epochs")
            sample_subject = subjects_metadata_df.first()
            if sample_subject is None:
                raise ValueError("No subjects found in metadata")
            raw_sample = load_raw_eeg(sample_subject["Path"], preload=False, verbose=False)
            channel_names = raw_sample.info['ch_names']
            schema = get_feature_schema("raw-waveform")
            print(f"✅ Generated raw-waveform schema with {len(schema.fields)} fields")
        else:
            # For analysis format, use the standard schema
            schema = get_feature_schema("analysis")
            print(f"✅ Using analysis schema with {len(schema.fields)} fields")
        
        # Create UDTF with the appropriate schema and expected electrodes
        if output_format in {"ml", "raw-waveform"}:
            ProcessSubjectUDTF = make_process_subject_udtf(config_handler, schema, channel_names)
        else:
            ProcessSubjectUDTF = make_process_subject_udtf(config_handler, schema)
        
        # Update the initial schema for the DataFrame
        initial_schema = schema
        
        spark.udtf.register("ProcessSubjectUDTF", ProcessSubjectUDTF)
        
        # Batching knobs (roll out gradually; avoid changing all controls at once):
        # 1) memory_budget_percent (primary control)
        # 2) memory_safety_buffer_mb (headroom)
        # 3) max_subjects_per_batch (guardrail only)
        # 4) allow_swap_for_budget (can be slow, use with caution)
        target_batch_mb, batch_diagnostics = _compute_batch_target_mb(config_handler)
        max_subjects_per_batch = config_handler.max_subjects_per_batch

        # Build smart subject batches using file-size-aware First-Fit Decreasing.
        batches, batch_totals_mb = _schedule_subject_batches_ffd(
            subject_data=subject_data,
            target_batch_mb=target_batch_mb,
            max_subjects_per_batch=max_subjects_per_batch,
        )

        print("📦 Smart batching plan:")
        print(f"   Auto batch size: {'Yes' if config_handler.auto_batch_size else 'No'}")
        print(f"   Allow swap for budget: {'Yes' if config_handler.allow_swap_for_budget else 'No'}")
        print(f"   Memory available (RAM): {batch_diagnostics['available_ram_mb']:.1f} MB")
        if config_handler.allow_swap_for_budget:
            print(f"   Memory available (Swap): {batch_diagnostics['available_swap_mb']:.1f} MB")
        print(f"   Memory budget percent: {batch_diagnostics['memory_budget_percent']:.1f}%")
        print(f"   Memory safety buffer: {batch_diagnostics['memory_safety_buffer_mb']:.1f} MB")
        print(f"   Target batch MB: {batch_diagnostics['target_batch_mb']:.1f}")
        print(f"   Max subjects per batch: {max_subjects_per_batch}")
        print(f"   Planned batches: {len(batches)}")

        oversized_batches = [
            i + 1
            for i, total_mb in enumerate(batch_totals_mb)
            if total_mb > target_batch_mb and len(batches[i]) == 1
        ]
        if oversized_batches:
            print(
                f"   ⚠️  Oversized singleton batches: {oversized_batches} "
                "(subject runs alone because it exceeds target budget)"
            )

        # Configure checkpoint directory once for per-batch lineage breaks.
        checkpoint_dir = str(output_dir / "_checkpoint_temp")
        spark.sparkContext.setCheckpointDir(checkpoint_dir)

        batch_outputs: List[DataFrame] = []
        sql_query = """
        -- Process subjects using UDTF for EEG feature extraction
        -- Config is passed via wrapper function to UDTF, not as a DataFrame column
        SELECT * FROM ProcessSubjectUDTF(TABLE(subjects_metadata))
        """

        for batch_index, batch_subject_rows in enumerate(batches, start=1):
            batch_subjects_df = spark.createDataFrame(batch_subject_rows, get_subject_schema())
            batch_partitions = max(1, min(len(batch_subject_rows), 4))
            batch_subjects_df = batch_subjects_df.coalesce(batch_partitions)
            batch_subjects_df.createOrReplaceTempView("subjects_metadata")

            print(
                f"   🔄 Batch {batch_index}/{len(batches)}: "
                f"{len(batch_subject_rows)} subjects, "
                f"~{batch_totals_mb[batch_index-1]:.1f} MB source size"
            )

            # Execute UDTF for current batch.
            part_df = spark.sql(sql_query)
            part_df.rdd.setName(f"processed_subjects_batch_{batch_index}")

            # Break UDF lineage per batch to reduce downstream pressure.
            part_df = part_df.checkpoint()
            _ = part_df.count()
            batch_outputs.append(part_df)

        if not batch_outputs:
            raise ValueError("No batch outputs were generated during subject processing")

        # Combine all batches into a single DataFrame for downstream steps.
        processed_subjects_df = batch_outputs[0]
        for batch_df in batch_outputs[1:]:
            processed_subjects_df = processed_subjects_df.unionByName(batch_df)

        # Final checkpoint on the combined dataset.
        print("   🔄 Checkpointing merged batch output...")
        processed_subjects_df = processed_subjects_df.checkpoint()
        processed_subjects_df.rdd.setName("checkpointed_processed_subjects")
        _ = processed_subjects_df.count()
        print("   ✅ Checkpointed successfully - UDF lineage completely broken")
        
        # TODO: Future optimization - Consider repartition() here after UDTF processing
        # Example: processed_subjects_df = processed_subjects_df.repartition(spark.sparkContext.defaultParallelism)
        # Useful when: UDTF output has uneven partition sizes or needs better distribution for downstream operations
        
        # Check if this is an ML experiment (needs caching for transformations)
        # Analysis experiments skip transformations, so we can skip caching to avoid UDF serialization issues
        is_ml_for_caching = config_handler.is_ml_experiment() if use_config_handler else "ML" in config.get('project', {}).get('experiment_type', '')
        
        if is_ml_for_caching:
            # Cache the processed DataFrame to prevent reprocessing during transformations
            processed_subjects_df = processed_subjects_df.cache()
            if show_intermediate_counts:
                processed_subjects_df.rdd.setName("count_processed_subjects_features")
                print(f"   🔒 Cached processed DataFrame with {processed_subjects_df.count()} rows")
        else:
            # For Analysis experiments: Don't cache to avoid UDF serialization issues
            # Since transformations are skipped, we don't need to prevent reprocessing
            if show_intermediate_counts:
                processed_subjects_df.rdd.setName("count_processed_subjects_features")
                print(f"   📊 Processed DataFrame with {processed_subjects_df.count()} rows (not cached - Analysis mode)")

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
    # Skip group encoding for Analysis (No Ray ML) experiments
    is_ml = config_handler.is_ml_experiment() if use_config_handler else "ML" in config.get('project', {}).get('experiment_type', '')
    
    if not is_ml:
        print("🔄 STEP 2: SKIPPING - Group encoding not needed for Analysis (No Ray ML) experiments")
    else:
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
        # TODO: Future optimization - Consider repartition() here after group encoding
        # Example: processed_subjects_df = processed_subjects_df.repartition(num_partitions)
        # Useful when: Group encoding changes data distribution or creates skewed partitions
    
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

        # TODO: Future optimization - Consider repartition() here before saving to optimize write performance
        # Example: processed_subjects_df = processed_subjects_df.repartition(num_partitions_for_write)
        # Useful when: Data has many small partitions (write overhead) or very large partitions (memory pressure)
        # Note: Current write-then-read workaround handles this, but repartition could optimize further

        # Workaround for Spark serialization issue with DataFrames containing Python UDFs
        # Only needed for Analysis (No ML) experiments without transformations
        # When transformations are enabled, transform_features() creates new DataFrames that avoid this issue
        # Since we skip caching for Analysis experiments, the DataFrame still has UDF references in lineage
        # We need to break the lineage before writing to avoid serialization errors
        if not is_ml and transform_features_flag == 'None':
            print("   🔄 Analysis experiment without transformations - applying Spark serialization workaround...")
            
            # Use write-then-read approach to completely break Python UDF lineage
            # This forces complete materialization and creates a fresh DataFrame with no UDF references
            temp_write_path = str(output_dir / "_temp_break_lineage")
            print("   🔄 Writing to temp location to break Python UDF lineage...")
            try:
                # Write to temp parquet - this materializes the DataFrame (executes UDFs) and writes results
                # Use coalesce(1) to force a simpler write path that's less likely to trigger caching
                processed_subjects_df.coalesce(1).write.mode("overwrite").parquet(temp_write_path)
                print("   🔄 Reading back from temp location (fresh DataFrame, no UDF references)...")
                # Read back - creates a completely new DataFrame with zero UDF references in lineage
                df_to_save = spark.read.parquet(temp_write_path)
                df_to_save.rdd.setName("fresh_df_no_udf_references")
                print("   ✅ Created fresh DataFrame - Python UDF references completely removed")
                
                # Clean up temp directory
                import shutil
                shutil.rmtree(temp_write_path, ignore_errors=True)
                print("   🧹 Cleaned up temp directory")
            except Exception as e:
                print(f"   ⚠️  Temp write failed: {e}")
                print("   🔄 Falling back to direct write (may fail with UDF serialization error)...")
                # Fallback: try direct write (might still fail, but worth trying)
                df_to_save = processed_subjects_df
        else:
            # Normal path: use the DataFrame directly (transformations will handle serialization)
            df_to_save = processed_subjects_df

        # Save the DataFrame
        df_to_save.rdd.setName("save_processed_subjects_parquet")
        safe_parquet_write(df_to_save, str(save_processed_subjects_path), "processed subjects")
        
        # Save config hash for this stage
        print("   🔐 Saving configuration hash for reproducibility...")
        save_stage_hash(output_dir, "processed_subjects", config_handler)
        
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

    if output_format == "raw-waveform":
        print("🎯 Raw-waveform output selected - processed_subjects is the deep-learning handoff stage.")
        print("   Skipping feature transformations by design.")
        return {
            "status": "completed",
            "message": "raw-waveform processed subjects saved; transformations skipped",
        }

    # ========================================
    # STEP 5: FEATURE TRANSFORMATION (always proceed since main.py already checked)
    # ========================================
    # Get transform_features_flag first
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
            lpso_metadata: Dict[str, Any] = config_handler.get_data_transformation_strategy_config().get('lpso_metadata', {})
        else:
            # Legacy dict access
            use_lpso: bool = config.get('data_transformation_strategy', {}).get('use_lpso', False)
            lpso_folds: List[List[str]] = config.get('data_transformation_strategy', {}).get('lpso_folds', [])
            lpso_metadata: Dict[str, Any] = config.get('data_transformation_strategy', {}).get('lpso_metadata', {})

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
                fold_config['data_transformation_strategy'] = config['data_transformation_strategy'].copy()
                fold_config['data_transformation_strategy']['test_subjects_paths'] = test_subject_paths
                fold_config['data_transformation_strategy']['strategy'] = "1 test/1 train split (inter subject split) with transforms applied to training set only (faster, single split)"
                fold_config['data_transformation_strategy']['single_split_method'] = "Manually select test subjects and provide full paths"
                
                # Pass through leaky_lpso flag if it exists
                if 'leaky_lpso' in config.get('data_transformation_strategy', {}):
                    fold_config['data_transformation_strategy']['leaky_lpso'] = config['data_transformation_strategy']['leaky_lpso']
                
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
                    
                    # TODO: Future optimization - Consider repartition() here for each LPSO fold
                    # Example: transformed_train_df = transformed_train_df.repartition(num_partitions)
                    # Useful when: Fold-specific transformations create skewed partitions or need optimization before saving
                    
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
            save_stage_hash(output_dir, "transformed", config_handler)
            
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
            
            # TODO: Future optimization - Consider repartition() here after union of train/test DataFrames
            # Example: transformed_df = transformed_df.repartition(spark.sparkContext.defaultParallelism)
            # Useful when: Union creates uneven partitions or needs redistribution for better balance
            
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
            
            # TODO: Future optimization - Consider repartition() here before saving transformed data
            # Example: transformed_df = transformed_df.repartition(num_partitions_for_write)
            # Useful when: Final transformed data needs optimization for write performance or downstream operations
            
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
        # processed_subjects_df.unpersist() # let spark handle this since may need it for other steps
        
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
        lpso_metadata = config_handler.get_data_transformation_strategy_config().get('lpso_metadata', {})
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
