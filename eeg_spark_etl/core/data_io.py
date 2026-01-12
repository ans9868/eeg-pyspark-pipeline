"""
Clean Data I/O System for EEG Pipeline

This module provides a clean, organized system for data reuse, validation, and loading
across the EEG processing pipeline stages.

"""

from typing import Any, Dict, List, Tuple, Union, Optional
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, rand
import os
import hashlib
import json
import shutil
from pathlib import Path
from pyspark.ml.functions import vector_to_array
# Import UnifiedConfigHandler for type hints
try:
    from config_handler import UnifiedConfigHandler
except ImportError:
    # Fallback for when config_handler is not available
    UnifiedConfigHandler = None
# ========================================
# CORE HASH SYSTEM
# ========================================

MAX_TO_SHOW_INTERMEDIATE_RESULTS = 1 

# TODO: MOve these flags to project metadata to remove this function
def _filter_reuse_flags_from_data_input(data_input_config: Dict) -> Dict:
    """
    Remove reuse/save flags from data_input config for hash calculation.
    
    These flags are metadata about caching behavior, not about the actual
    data being processed, so they shouldn't affect the hash. Thinking about adding this to project metadata.
    """
    reuse_flags_to_exclude = {
        'reuse_processed_subjects',
        'save_processed_subjects',
        'reuse_transformed',
        'save_transformed',
        'reuse_transformed_across_experiments',
        'reuse_processed_subjects_across_experiments',
    }
    
    return {k: v for k, v in data_input_config.items() if k not in reuse_flags_to_exclude}


def generate_stage_hash(config: 'UnifiedConfigHandler', stage: str) -> str:
    """
    Generate hash using proper config handler methods.
    
    Args:
        config: UnifiedConfigHandler instance
        stage: Stage name ('processed_subjects' or 'transformed')
        
    Returns:
        SHA256 hash string
    """
    # Get data_input config and filter out reuse flags (they're metadata, not data-affecting)
    data_input_filtered = _filter_reuse_flags_from_data_input(config.get_data_input_config())
    
    if stage == "processed_subjects":
        # Use: data_input + preprocessing + feature_extraction
        configs = [
            data_input_filtered,
            config.get_preprocessing_config(), 
            config.get_feature_extraction_config()
        ]
    elif stage == "transformed":
        # Use: data_input + preprocessing + feature_extraction + feature_transformation + data_transformation_strategy
        configs = [
            data_input_filtered,
            config.get_preprocessing_config(),
            config.get_feature_extraction_config(),
            config.get_feature_transformation_config(),
            config.get_data_transformation_strategy_config()
        ]
    else:
        raise ValueError(f"Unknown stage: {stage}")
    
    # Serialize and hash
    serialized = json.dumps(configs, sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()


def save_stage_hash(output_dir: Path, stage: str, config: 'UnifiedConfigHandler') -> None:
    """
    Save hash of relevant config sections for a stage.
    
    Args:
        output_dir: Base output directory
        stage: Stage name
        config: UnifiedConfigHandler instance
    """
    hash_val = generate_stage_hash(config, stage)
    stage_dir = output_dir / stage
    stage_dir.mkdir(exist_ok=True)
    
    # Remove old config hash file if it exists
    hash_file = stage_dir / ".config_hash.txt"
    if hash_file.exists():
        hash_file.unlink()
    
    # Write new config hash
    hash_file.write_text(hash_val)
    print(f"💾 Saved config hash for {stage}: {hash_val[:8]}...")


def validate_stage_hash(output_dir: Path, stage: str, config: 'UnifiedConfigHandler') -> bool:
    """
    Validate that saved hash matches current config.
    
    Args:
        output_dir: Base output directory
        stage: Stage name
        config: UnifiedConfigHandler instance
        
    Returns:
        True if hash matches, False otherwise
    """
    hash_file = output_dir / stage / ".config_hash.txt"
    if not hash_file.exists():
        print(f"✗ No config hash file found in {stage} directory")
        return False
    
    try:
        saved_hash = hash_file.read_text().strip()
        current_hash = generate_stage_hash(config, stage)
        
        if saved_hash == current_hash:
            print(f"✅ Config hash matches for {stage}")
            return True
        else:
            print(f"❌ Config hash mismatch for {stage} - saved: {saved_hash[:8]}..., current: {current_hash[:8]}...")
            return False
    except Exception as e:
        print(f"❌ Error reading config hash for {stage}: {e}")
        return False


# ========================================
# STAGE VALIDATION SYSTEM
# ========================================

def check_stage_reuse(output_dir: Path, stage: str, config: 'UnifiedConfigHandler', reuse_flag: str) -> Tuple[bool, str]:
    """
    Clean main entry point for stage reuse checking.
    
    Args:
        output_dir: Base output directory
        stage: Stage name
        config: UnifiedConfigHandler instance
        reuse_flag: "Yes" or "No"
        
    Returns:
        Tuple of (can_reuse, reason)
    """
    # Check if reuse is enabled
    if reuse_flag != "Yes":
        return False, f"Reuse not enabled for {stage} (flag: {reuse_flag})"
    
    # Route to appropriate validation
    if stage == "processed_subjects":
        return _validate_processed_subjects(output_dir, config)
    elif stage == "transformed":
        return _validate_transformed_stage(output_dir, config)
    else:
        return False, f"Unknown stage: {stage}"


def _validate_processed_subjects(output_dir: Path, config: 'UnifiedConfigHandler') -> Tuple[bool, str]:
    """
    Validate processed subjects stage.
    
    Args:
        output_dir: Base output directory
        config: UnifiedConfigHandler instance
        
    Returns:
        Tuple of (can_reuse, reason)
    """
    stage_dir = output_dir / "processed_subjects"
    
    # Check if stage directory exists
    if not stage_dir.exists():
        return False, "Processed subjects directory does not exist"
    
    # Check for _SUCCESS flag
    success_flag = stage_dir / "_SUCCESS"
    if not success_flag.exists():
        return False, "No _SUCCESS flag found in processed subjects directory"
    
    # Check for config hash match
    if not validate_stage_hash(output_dir, "processed_subjects", config):
        return False, "Config hash mismatch for processed subjects"
    
    # Check for parquet files
    parquet_files = list(stage_dir.glob("*.parquet"))
    if not parquet_files:
        return False, "No parquet files found in processed subjects directory"
    
    return True, f"Processed subjects stage is complete ({len(parquet_files)} parquet files)"


def _validate_transformed_stage(output_dir: Path, config: 'UnifiedConfigHandler') -> Tuple[bool, str]:
    """
    Validate transformed stage (handles all strategies).
    
    Args:
        output_dir: Base output directory
        config: UnifiedConfigHandler instance
        
    Returns:
        Tuple of (can_reuse, reason)
    """
    transformed_dir = output_dir / "transformed"
    
    # Check if transformed directory exists
    if not transformed_dir.exists():
        return False, "Transformed directory does not exist"
    
    # Check for top-level _SUCCESS flag
    success_flag = transformed_dir / "_SUCCESS"
    if not success_flag.exists():
        return False, "No _SUCCESS flag found in transformed directory"
    
    # Check for config hash match
    if not validate_stage_hash(output_dir, "transformed", config):
        return False, "Config hash mismatch for transformed stage"
    
    # Route to strategy-specific validation
    strategy = config.data_leakage_strategy
    use_lpso = config.uses_lpso
    
    if use_lpso and "LPSO" in strategy:
        return _validate_lpso_transformed(transformed_dir, config)
    else:
        # standard stransform is 1 test/1 train split , within subject split, or transform all data together
        return _validate_standard_transformed(transformed_dir, config, strategy)


def _validate_lpso_transformed(transformed_dir: Path, config: 'UnifiedConfigHandler') -> Tuple[bool, str]:
    """
    Validate LPSO transformed stage.
    
    Args:
        transformed_dir: Transformed directory path
        config: UnifiedConfigHandler instance
        
    Returns:
        Tuple of (can_reuse, reason)
    """
    lpso_folds = config.lpso_folds or []
    if not lpso_folds:
        return False, "No LPSO folds found in configuration"
    
    missing_folds = []
    total_parquet_files = 0
    
    for fold_idx, test_subject_paths in enumerate(lpso_folds):
        # Extract subject IDs for directory naming
        from eeg_spark_etl.utils import extract_subject_id
        test_subject_ids = []
        for test_path in test_subject_paths:
            subject_id = extract_subject_id(test_path)
            test_subject_ids.append(subject_id)
        
        # Create fold directory name
        fold_dir_name = "_".join(f"sub-{sid}" for sid in sorted(test_subject_ids))
        fold_dir = transformed_dir / fold_dir_name
        
        if not fold_dir.exists():
            missing_folds.append(fold_dir_name)
        else:
            # Check for train_data and test_data subdirectories
            train_data_dir = fold_dir / "train_data"
            test_data_dir = fold_dir / "test_data"
            
            if not train_data_dir.exists():
                missing_folds.append(f"{fold_dir_name} (no train_data directory)")
            elif not test_data_dir.exists():
                missing_folds.append(f"{fold_dir_name} (no test_data directory)")
            else:
                # Check for _SUCCESS flags
                train_success_flag = train_data_dir / "_SUCCESS"
                
                if not train_success_flag.exists():
                    missing_folds.append(f"{fold_dir_name} (no _SUCCESS flag in train_data)")
                else:
                    # Count train parquet files
                    train_parquet_files = list(train_data_dir.glob("*.parquet"))
                    
                    if not train_parquet_files:
                        missing_folds.append(f"{fold_dir_name} (no train parquet files)")
                    else:
                        total_parquet_files += len(train_parquet_files)
                        
                        # Check test data based on mode
                        if config.train_tune_test_mode:
                            # Train-tune-test mode: check for section directories
                            section_dirs = [d for d in test_data_dir.iterdir() if d.is_dir() and d.name.startswith('sub-')]
                            
                            if len(section_dirs) < 2:
                                missing_folds.append(f"{fold_dir_name} (train-tune-test mode: need at least 2 section directories)")
                            else:
                                # Check each section directory
                                for section_dir in section_dirs:
                                    section_success_flag = section_dir / "_SUCCESS"
                                    section_parquet_files = list(section_dir.glob("*.parquet"))
                                    
                                    if not section_success_flag.exists():
                                        missing_folds.append(f"{fold_dir_name} (no _SUCCESS flag in {section_dir.name})")
                                    elif not section_parquet_files:
                                        missing_folds.append(f"{fold_dir_name} (no parquet files in {section_dir.name})")
                                    else:
                                        total_parquet_files += len(section_parquet_files)
                        else:
                            # Standard LPSO mode: check for test_data directory
                            test_success_flag = test_data_dir / "_SUCCESS"
                            test_parquet_files = list(test_data_dir.glob("*.parquet"))
                            
                            if not test_success_flag.exists():
                                missing_folds.append(f"{fold_dir_name} (no _SUCCESS flag in test_data)")
                            elif not test_parquet_files:
                                missing_folds.append(f"{fold_dir_name} (no test parquet files)")
                            else:
                                total_parquet_files += len(test_parquet_files)
    
    if missing_folds:
        return False, f"Missing LPSO fold directories or incomplete data: {', '.join(missing_folds)}"
    
    if total_parquet_files == 0:
        return False, "No parquet files found in any LPSO fold directories"
    
    return True, f"LPSO transformed stage is complete ({len(lpso_folds)} folds, {total_parquet_files} parquet files)"


def _validate_standard_transformed(transformed_dir: Path, config: 'UnifiedConfigHandler', strategy: str) -> Tuple[bool, str]:
    """
    Validate standard (non-LPSO) transformed stage.
    
    Args:
        transformed_dir: Transformed directory path
        config: UnifiedConfigHandler instance
        strategy: Data leakage prevention strategy
        
    Returns:
        Tuple of (can_reuse, reason)
    """
    # Determine expected directory based on strategy
    if '1 test/1 train split' in strategy:
        expected_dir = transformed_dir / "train_test_split"
    elif 'Within-subject' in strategy and 'train/test split' in strategy:
        expected_dir = transformed_dir / "within_subject_split"
    elif 'Transform all data together' in strategy:
        expected_dir = transformed_dir / "all_data_together"
    else:
        expected_dir = transformed_dir
    
    if not expected_dir.exists():
        return False, f"Expected transformed directory does not exist: {expected_dir}"
    
    # Check for train_data and test_data subdirectories
    train_data_dir = expected_dir / "train_data"
    test_data_dir = expected_dir / "test_data"
    
    if not train_data_dir.exists():
        return False, f"Train data directory not found: {train_data_dir}"
    if not test_data_dir.exists():
        return False, f"Test data directory not found: {test_data_dir}"
    
    # Check for _SUCCESS flags
    train_success_flag = train_data_dir / "_SUCCESS"
    if not train_success_flag.exists():
        return False, f"No _SUCCESS flag found in train_data directory: {train_data_dir}"
    
    # For all_data_together strategy, test_data might be empty
    if 'Transform all data together' not in strategy:
        test_success_flag = test_data_dir / "_SUCCESS"
        if not test_success_flag.exists():
            return False, f"No _SUCCESS flag found in test_data directory: {test_data_dir}"
    
    # Check for parquet files
    train_parquet_files = list(train_data_dir.glob("*.parquet"))
    if not train_parquet_files:
        return False, f"No train parquet files found in {train_data_dir}"
    
    test_parquet_files = list(test_data_dir.glob("*.parquet"))
    total_files = len(train_parquet_files) + len(test_parquet_files)
    
    strategy_name = expected_dir.name if expected_dir != transformed_dir else "transformed"
    return True, f"Standard transformed stage is complete ({total_files} parquet files in {strategy_name} - {len(train_parquet_files)} train, {len(test_parquet_files)} test)"


# ========================================
# DATA LOADING SYSTEM
# ========================================

def load_stage_data(spark: SparkSession, output_dir: Path, stage: str, config: 'UnifiedConfigHandler') -> DataFrame:
    """
    Clean main entry point for data loading.
    
    Args:
        spark: SparkSession instance
        output_dir: Base output directory
        stage: Stage name
        config: UnifiedConfigHandler instance
        
    Returns:
        DataFrame loaded from the stage
    """
    if stage == "processed_subjects":
        return _load_processed_subjects(spark, output_dir)
    elif stage == "transformed":
        return _load_transformed_data(spark, output_dir, config)
    else:
        raise ValueError(f"Unknown stage: {stage}")


def _load_processed_subjects(spark: SparkSession, output_dir: Path) -> DataFrame:
    """
    Load processed subjects data.
    
    Args:
        spark: SparkSession instance
        output_dir: Base output directory
        
    Returns:
        DataFrame with processed subjects data
    """
    stage_dir = output_dir / "processed_subjects"
    parquet_files = list(stage_dir.glob("*.parquet"))
    
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in processed subjects directory: {stage_dir}")
    
    print(f"📥 Loading processed subjects data: {len(parquet_files)} parquet files from {stage_dir}")
    return spark.read.parquet(str(stage_dir))


def _load_transformed_data(spark: SparkSession, output_dir: Path, config: 'UnifiedConfigHandler') -> DataFrame:
    """
    Load transformed data (handles all strategies).
    
    Args:
        spark: SparkSession instance
        output_dir: Base output directory
        config: UnifiedConfigHandler instance
        
    Returns:
        DataFrame with transformed data
    """
    transformed_dir = output_dir / "transformed"
    strategy = config.data_leakage_strategy
    use_lpso = config.uses_lpso
    
    if use_lpso and "LPSO" in strategy:
        yield from _load_lpso_transformed_data(spark, transformed_dir, config)
    else:
        return _load_standard_transformed_data(spark, transformed_dir, config, strategy)


def _load_lpso_transformed_data(spark: SparkSession, transformed_dir: Path, config: 'UnifiedConfigHandler') -> DataFrame:
    """
    Load LPSO transformed data by combining all fold directories.
    
    Args:
        spark: SparkSession instance
        transformed_dir: Transformed directory path
        config: UnifiedConfigHandler instance
        
    Returns:
        Combined DataFrame from all LPSO folds
    """
    print(f"‼️‼️ loading lpso transformed data THISI IS AN EXPERIMENTAL FEATURE ‼️‼️")
    lpso_folds = config.lpso_folds or []
    if not lpso_folds:
        raise ValueError("No LPSO folds found in configuration")
    
    all_dfs = []
    
    for fold_idx, test_subject_paths in enumerate(lpso_folds):
        # Extract subject IDs for directory naming
        from eeg_spark_etl.utils import extract_subject_id
        test_subject_ids = []
        for test_path in test_subject_paths:
            subject_id = extract_subject_id(test_path)
            test_subject_ids.append(subject_id)
        
        # Create fold directory name
        fold_dir_name = "_".join(f"sub-{sid}" for sid in sorted(test_subject_ids))
        fold_dir = transformed_dir / fold_dir_name
        
        if not fold_dir.exists():
            raise FileNotFoundError(f"LPSO fold directory not found: {fold_dir}")
        
        # Load train and test data from separate subdirectories
        train_data_dir = fold_dir / "train_data"
        test_data_dir = fold_dir / "test_data"
        
        if not train_data_dir.exists():
            raise FileNotFoundError(f"Train data directory not found: {train_data_dir}")
        if not test_data_dir.exists():
            raise FileNotFoundError(f"Test data directory not found: {test_data_dir}")
        
        # Load train and test DataFrames
        print(f"📥 Loading LPSO fold {fold_idx + 1} train data from: {train_data_dir}")
        print(f"📥 Loading LPSO fold {fold_idx + 1} test data from: {test_data_dir}")
        
        train_df = spark.read.parquet(str(train_data_dir))
        test_df = spark.read.parquet(str(test_data_dir))

        yield train_df, test_df, fold_idx        

        # Combine train and test for this fold
        # fold_df = train_df.union(test_df)
        # all_dfs.append(fold_df)
    
    # # Combine all fold DataFrames
    # if len(all_dfs) == 1:
    #     return all_dfs[0]
    # else:
    #     print(f"🔄 Combining {len(all_dfs)} LPSO fold DataFrames...")
    #     combined_df = all_dfs[0]
    #     for fold_df in all_dfs[1:]:
    #         combined_df = combined_df.union(fold_df)
        
    #     print(f"✅ Combined {len(all_dfs)} LPSO folds into single DataFrame")
    #     return combined_df


def _load_standard_transformed_data(spark: SparkSession, transformed_dir: Path, config: 'UnifiedConfigHandler', strategy: str) -> DataFrame:
    """
    Load standard (non-LPSO) transformed data.
    
    Args:
        spark: SparkSession instance
        transformed_dir: Transformed directory path
        config: UnifiedConfigHandler instance
        strategy: Data leakage prevention strategy
        
    Returns:
        DataFrame with transformed data
    """
    # Determine expected directory based on strategy
    if '1 test/1 train split' in strategy:
        expected_dir = transformed_dir / "train_test_split"
    elif 'Within-subject' in strategy and 'train/test split' in strategy:
        expected_dir = transformed_dir / "within_subject_split"
    elif 'Transform all data together' in strategy:
        expected_dir = transformed_dir / "all_data_together"
    else:
        expected_dir = transformed_dir
    
    if not expected_dir.exists():
        raise FileNotFoundError(f"Expected transformed directory does not exist: {expected_dir}")
    
    # Load train and test data from separate subdirectories
    train_data_dir = expected_dir / "train_data"
    test_data_dir = expected_dir / "test_data"
    
    if not train_data_dir.exists():
        raise FileNotFoundError(f"Train data directory not found: {train_data_dir}")
    if not test_data_dir.exists():
        raise FileNotFoundError(f"Test data directory not found: {test_data_dir}")
    
    # Load train DataFrame
    train_parquet_files = list(train_data_dir.glob("*.parquet"))
    if not train_parquet_files:
        raise FileNotFoundError(f"No train parquet files found in: {train_data_dir}")
    
    print(f"📥 Loading train data: {len(train_parquet_files)} files from {train_data_dir}")
    train_df = spark.read.parquet(str(train_data_dir))
    
    # Load test DataFrame if it exists
    test_parquet_files = list(test_data_dir.glob("*.parquet"))
    if test_parquet_files:
        print(f"📥 Loading test data: {len(test_parquet_files)} files from {test_data_dir}")
        test_df = spark.read.parquet(str(test_data_dir))
        # Combine train and test
        return train_df.union(test_df)
    else:
        print(f"📥 No test data found in: {test_data_dir}")
        # Return only train data (for all_data_together strategy)
        return train_df


# ========================================
# UTILITY FUNCTIONS
# ========================================

def check_mounted_data(config: 'UnifiedConfigHandler', verbose: bool = True) -> bool:
    """
    Check that all data paths specified in the config are accessible.
    
    Args:
        config: UnifiedConfigHandler instance
        verbose: Whether to print detailed output
        
    Returns:
        True if all paths are accessible, False otherwise
    """
    if verbose:
        print("🔍 Checking mounted data accessibility...")
    
    groups = config.groups
    if not groups:
        if verbose:
            print("✗ No groups found in config")
        return False
    
    all_paths = []
    
    # Collect all file paths from all groups
    for group_name, file_paths in groups.items():
        if isinstance(file_paths, list):
            all_paths.extend(file_paths)
        else:
            if verbose:
                print(f"✗ Group {group_name} does not contain a list of file paths")
            return False
    
    if not all_paths:
        if verbose:
            print("✗ No file paths found in any groups")
        return False
    
    if verbose:
        print(f"📁 Found {len(all_paths)} file paths to check")
    
    # Check each file path
    accessible_count = 0
    inaccessible_paths = []
    
    for file_path in all_paths:
        try:
            # Resolve the real path (follows symlinks)
            real_path = os.path.realpath(file_path)
            
            # Check if file exists and is accessible
            if os.path.isfile(real_path) and os.access(real_path, os.R_OK):
                accessible_count += 1
                if verbose:
                    print(f"✓ {file_path} -> {real_path}")
            else:
                inaccessible_paths.append(file_path)
                if verbose:
                    print(f"✗ {file_path} -> {real_path} (not accessible)")
                
        except (OSError, ValueError) as e:
            inaccessible_paths.append(file_path)
            if verbose:
                print(f"✗ {file_path} (error: {e})")
    
    # Summary
    if verbose:
        print(f"\n📊 Data accessibility summary:")
        print(f"   Total paths: {len(all_paths)}")
        print(f"   Accessible: {accessible_count}")
        print(f"   Inaccessible: {len(inaccessible_paths)}")
        
        if inaccessible_paths:
            print(f"\n❌ Inaccessible paths:")
            for path in inaccessible_paths:
                print(f"   - {path}")
            return False
        
        print("✅ All data paths are accessible!")
        print("")
    
    return len(inaccessible_paths) == 0


def discover_available_stages(output_dir: Path, config: 'UnifiedConfigHandler') -> Dict[str, Dict[str, Any]]:
    """
    Discover all available stages and their data structures.
    
    Args:
        output_dir: Base output directory
        config: UnifiedConfigHandler instance
        
    Returns:
        Dictionary mapping stage names to their discovery information
    """
    available_stages = {}
    
    # Check processed_subjects stage
    processed_subjects_dir = output_dir / "processed_subjects"
    if processed_subjects_dir.exists():
        success_flag = processed_subjects_dir / "_SUCCESS"
        hash_file = processed_subjects_dir / ".config_hash.txt"
        parquet_files = list(processed_subjects_dir.glob("*.parquet"))
        
        if success_flag.exists() and hash_file.exists() and parquet_files:
            available_stages["processed_subjects"] = {
                "stage": "processed_subjects",
                "directory": str(processed_subjects_dir),
                "parquet_files": len(parquet_files),
                "has_success_flag": True,
                "has_config_hash": True,
                "split_type": "single_dataset",
                "train_data_paths": [str(processed_subjects_dir)],
                "test_data_paths": [str(processed_subjects_dir)]
            }
    
    # Check transformed stage
    transformed_dir = output_dir / "transformed"
    if transformed_dir.exists():
        strategy = config.data_leakage_strategy
        use_lpso = config.uses_lpso
        
        if use_lpso and "LPSO" in strategy:
            # LPSO strategy - check for individual fold directories
            lpso_folds = []
            for item in transformed_dir.iterdir():
                if item.is_dir() and '_sub-' in item.name and item.name.startswith('sub-'):
                    train_data_dir = item / "train_data"
                    test_data_dir = item / "test_data"
                    
                    if (train_data_dir.exists() and test_data_dir.exists() and
                        (train_data_dir / "_SUCCESS").exists() and (test_data_dir / "_SUCCESS").exists()):
                        
                        train_parquet_files = list(train_data_dir.glob("*.parquet"))
                        test_parquet_files = list(test_data_dir.glob("*.parquet"))
                        
                        if train_parquet_files and test_parquet_files:
                            lpso_folds.append({
                                "fold_name": item.name,
                                "train_data_paths": [str(train_data_dir)],
                                "test_data_paths": [str(test_data_dir)],
                                "train_parquet_files": len(train_parquet_files),
                                "test_parquet_files": len(test_parquet_files)
                            })
            
            if lpso_folds:
                available_stages["transformed"] = {
                    "stage": "transformed",
                    "directory": str(transformed_dir),
                    "split_type": "lpso",
                    "folds": lpso_folds,
                    "total_folds": len(lpso_folds)
                }
        
        else:
            # Standard strategies
            if '1 test/1 train split' in strategy:
                expected_dir = transformed_dir / "train_test_split"
            elif 'Within-subject' in strategy and 'train/test split' in strategy:
                expected_dir = transformed_dir / "within_subject_split"
            elif 'Transform all data together' in strategy:
                expected_dir = transformed_dir / "all_data_together"
            else:
                expected_dir = transformed_dir
            
            if expected_dir.exists():
                train_data_dir = expected_dir / "train_data"
                test_data_dir = expected_dir / "test_data"
                
                # Special handling for "all data together" strategy
                if 'Transform all data together' in strategy:
                    if (train_data_dir.exists() and (train_data_dir / "_SUCCESS").exists()):
                        train_parquet_files = list(train_data_dir.glob("*.parquet"))
                        test_parquet_files = list(test_data_dir.glob("*.parquet")) if test_data_dir.exists() else []
                        
                        if train_parquet_files:
                            actual_test_data_dir = test_data_dir if test_parquet_files else train_data_dir
                            
                            available_stages["transformed"] = {
                                "stage": "transformed",
                                "directory": str(transformed_dir),
                                "split_type": "all_data_together",
                                "strategy": strategy,
                                "train_data_paths": [str(train_data_dir)],
                                "test_data_paths": [str(actual_test_data_dir)],
                                "train_parquet_files": len(train_parquet_files),
                                "test_parquet_files": len(test_parquet_files)
                            }
                else:
                    # For other strategies, check both train and test _SUCCESS flags
                    if (train_data_dir.exists() and (train_data_dir / "_SUCCESS").exists() and
                        test_data_dir.exists() and (test_data_dir / "_SUCCESS").exists()):
                        
                        train_parquet_files = list(train_data_dir.glob("*.parquet"))
                        test_parquet_files = list(test_data_dir.glob("*.parquet"))
                        
                        if train_parquet_files and test_parquet_files:
                            available_stages["transformed"] = {
                                "stage": "transformed",
                                "directory": str(transformed_dir),
                                "split_type": "standard",
                                "strategy": strategy,
                                "train_data_paths": [str(train_data_dir)],
                                "test_data_paths": [str(test_data_dir)],
                                "train_parquet_files": len(train_parquet_files),
                                "test_parquet_files": len(test_parquet_files)
                            }
    
    return available_stages


def get_preferred_stage(available_stages: Dict[str, Dict[str, Any]], prefer_transformed: bool = True) -> Optional[str]:
    """
    Get the preferred stage for data loading.
    
    Args:
        available_stages: Dictionary from discover_available_stages()
        prefer_transformed: Whether to prefer transformed stage over processed_subjects
        
    Returns:
        Stage name to use, or None if no suitable stage found
    """
    if prefer_transformed and "transformed" in available_stages:
        return "transformed"
    elif "processed_subjects" in available_stages:
        return "processed_subjects"
    else:
        return None


# ========================================
# safe_parquet_write and save_transformed_data called from process_subjects.py  
# ========================================

def safe_parquet_write(df: DataFrame, output_path: str, description: str = "DataFrame", shuffle_data: bool = False, random_seed: Optional[int] = None):
    """
    Safely write DataFrame to Parquet with complete directory cleanup.
    
    This fixes the Ray loading issue where Spark's overwrite mode doesn't
    always clean directories completely, leaving empty/corrupted files.
    
    Args:
        df: DataFrame to save
        output_path: Path to save the parquet files
        description: Description for logging
        shuffle_data: Whether to shuffle the data before saving
        random_seed: Optional seed for deterministic shuffling (default: None)
                     If None and shuffle_data=True, shuffling will be non-deterministic
    """
    output_path_obj = Path(output_path)
    
    # Apply shuffling if enabled
    if shuffle_data:
        print(f"   🔀 Shuffling {description} data...")
        # ✅ FIX: Use seed for deterministic shuffling
        if random_seed is not None:
            df = df.orderBy(rand(seed=random_seed))
            print(f"   ✅ Data shuffled successfully (seed={random_seed} for reproducibility)")
        else:
            # Fallback to non-deterministic if seed not provided (backward compatibility)
            print(f"   ⚠️  Warning: Shuffling without seed - results will be non-deterministic!")
            df = df.orderBy(rand())
            print(f"   ✅ Data shuffled successfully")
    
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
    
    # Get random_seed from config for deterministic shuffling (if shuffle enabled)
    if hasattr(config, 'global_random_seed'):
        # UnifiedConfigHandler
        random_seed = config.global_random_seed
    elif hasattr(config, 'raw_config'):
        # UnifiedConfigHandler via raw_config
        random_seed = config.raw_config.get("project", {}).get("random_seed", 42)
    elif isinstance(config, dict):
        # Legacy dict format
        random_seed = config.get("project", {}).get("random_seed", 42)
    else:
        random_seed = 42  # Fallback
    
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
    # ! I don't think this is needed anymore, but keeping it here for now
    def convert_for_ray_compatibility(df: DataFrame) -> DataFrame:
        if df is None:
            return None
        has_features_vector = any(field.name == "features" for field in df.schema.fields)
        if has_features_vector:
            print("   🔄 Converting DenseVector to array for Ray compatibility...")
            df = df.withColumn(
                "features_array", vector_to_array(col("features"))
            ).select("SubjectID", "EpochID", "Group", "label", "features_array")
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
            fold_dir_name = "_".join(f"sub-{sid}" for sid in sorted(test_subject_ids))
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
                safe_parquet_write(transformed_train_df, str(train_data_path), f"LPSO fold {fold_info.get('fold_idx', 'unknown')} train data", config.shuffle_transformed_data, random_seed=random_seed)
            
            # Save test data
            if transformed_test_df is not None:
                if config.train_tune_test_mode:
                    # Train-tune-test mode: split test data into sections
                    _save_train_tune_test_sections(transformed_test_df, test_data_path, test_subject_ids, fold_info, config)
                else:
                    # Standard LPSO mode (existing logic)
                    transformed_test_df.rdd.setName(f"save_lpso_fold_{fold_info.get('fold_idx', 'unknown')}_test_parquet")
                    safe_parquet_write(transformed_test_df, str(test_data_path), f"LPSO fold {fold_info.get('fold_idx', 'unknown')} test data", config.shuffle_transformed_data, random_seed=random_seed)
            
        elif fold_info and fold_info.get('is_lpso_combined'):
            # LPSO combined: Skip saving combined directory to prevent data leakage
            print("   ⚠️  Skipping combined LPSO directory to prevent data leakage")
            print("   💡 Use individual fold directories for proper cross-validation")
            
            # Save config hash for this stage (but not the data)
            print("   🔐 Saving configuration hash for reproducibility...")
            transformed_keys: List[str] = ["feature_transformation", "feature_extraction"]
            save_stage_hash(output_dir, "transformed", config)
            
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
            safe_parquet_write(transformed_train_df, str(train_data_path), "train/test split train features", config.shuffle_transformed_data, random_seed=random_seed)
        
        # Save test data
        if transformed_test_df is not None:
            transformed_test_df.rdd.setName("save_train_test_split_test_features_parquet")
            safe_parquet_write(transformed_test_df, str(test_data_path), "train/test split test features", config.shuffle_transformed_data, random_seed=random_seed)
        
        # Save config hash for this stage
        print("   🔐 Saving configuration hash for reproducibility...")
        transformed_keys: List[str] = ["feature_transformation", "feature_extraction"]
        save_stage_hash(output_dir, "transformed", config)
        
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
            safe_parquet_write(transformed_train_df, str(train_data_path), "within-subject split train features", config.shuffle_transformed_data, random_seed=random_seed)
        
        # Save test data
        if transformed_test_df is not None:
            transformed_test_df.rdd.setName("save_within_subject_split_test_features_parquet")
            safe_parquet_write(transformed_test_df, str(test_data_path), "within-subject split test features", config.shuffle_transformed_data, random_seed=random_seed)
        
        # Save config hash for this stage
        print("   🔐 Saving configuration hash for reproducibility...")
        transformed_keys: List[str] = ["feature_transformation", "feature_extraction", "data_transformation_strategy"]
        save_stage_hash(output_dir, "transformed", config)
        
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
        
        # Check if intra_test_train_split was performed (test_df exists and has data)
        has_intra_split = transformed_test_df is not None and transformed_test_df.count() > 0
        
        print(f"   📁 Saving all data together to: {all_data_save_path}")
        print(f"      📁 Train data: {train_data_path}")
        
        if has_intra_split:
            print(f"      📁 Test data: {test_data_path} (split after transformation)")
            print("   ✅ Intra-test-train split detected - saving separate train and test data")
        else:
            print(f"      📁 Test data: {test_data_path} (empty - no split configured)")
        
        # Save train data
        if transformed_train_df is not None:
            transformed_train_df.rdd.setName("save_all_data_together_train_features_parquet")
            safe_parquet_write(transformed_train_df, str(train_data_path), "all data together train features", config.shuffle_transformed_data, random_seed=random_seed)
        
        # Save test data if intra-split was performed
        if has_intra_split:
            transformed_test_df.rdd.setName("save_all_data_together_test_features_parquet")
            safe_parquet_write(transformed_test_df, str(test_data_path), "all data together test features", config.shuffle_transformed_data, random_seed=random_seed)
            print("   ✅ Successfully saved split test data")
        else:
            print("   ℹ️  Test data directory left empty (no intra-split configured)")
        
        # Save config hash for this stage
        print("   🔐 Saving configuration hash for reproducibility...")
        transformed_keys: List[str] = ["feature_transformation", "feature_extraction"]
        save_stage_hash(output_dir, "transformed", config)
        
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
    
    # Create top-level _SUCCESS flag for transformed stage
    transformed_success_flag = output_dir / "transformed" / "_SUCCESS"
    transformed_success_flag.touch()
    print("   📋 _SUCCESS flag created for transformed stage")




# ========================================
# BACKWARD COMPATIBILITY
# ========================================

def check_stage_reuse_robust(output_dir: Path, stage: str, config: 'UnifiedConfigHandler', keys: List[str], reuse_flag: str) -> Tuple[bool, str]:
    """
    Backward compatibility wrapper for check_stage_reuse.
    
    Args:
        output_dir: Base output directory
        stage: Stage name
        config: UnifiedConfigHandler instance
        keys: Config keys (ignored - now using proper config handler methods)
        reuse_flag: "Yes" or "No"
        
    Returns:
        Tuple of (can_reuse, reason)
    """
    return check_stage_reuse(output_dir, stage, config, reuse_flag)


def check_stage_complete(output_dir: Path, stage: str, config: 'UnifiedConfigHandler', keys: List[str]) -> Tuple[bool, str]:
    """
    Backward compatibility wrapper for stage validation.
    
    Args:
        output_dir: Base output directory
        stage: Stage name
        config: UnifiedConfigHandler instance
        keys: Config keys (ignored - now using proper config handler methods)
        
    Returns:
        Tuple of (is_complete, reason)
    """
    return check_stage_reuse(output_dir, stage, config, "Yes")


def config_matches(output_dir: Path, stage: str, config: 'UnifiedConfigHandler', keys: List[str]) -> bool:
    """
    Backward compatibility wrapper for hash validation.
    
    Args:
        output_dir: Base output directory
        stage: Stage name
        config: UnifiedConfigHandler instance
        keys: Config keys (ignored - now using proper config handler methods)
        
    Returns:
        True if hash matches, False otherwise
    """
    return validate_stage_hash(output_dir, stage, config)


# ========================================
# CROSS-EXPERIMENT DATA REUSE WITH HARD LINKS
# ========================================

def check_and_setup_transformed_data_reuse(
    output_dir: Path, 
    config: 'UnifiedConfigHandler'
) -> Tuple[bool, str]:
    """
    Check for transformed data reuse across experiments using hard links.
    
    This function:
    1. Checks if current experiment already has valid transformed data
    2. If not, looks for matching experiments with compatible data
    3. Creates hard links to reuse data across experiments
    
    Args:
        output_dir: Current experiment output directory
        config: Current experiment configuration
        
    Returns:
        Tuple of (can_reuse, reason)
    """
    
    # Step 1: Check if current experiment already has valid transformed data
    can_reuse_current, reason_current = check_stage_reuse(
        output_dir, "transformed", config, "Yes"
    )
    
    if can_reuse_current:
        print(f"✅ Current experiment has valid data: {reason_current}")
        return True, reason_current
    
    print("❌ Current experiment has no valid transformed data")
    print("🔍 Looking for cross-experiment reuse...")
    
    # Step 2: Look for matching experiments
    base_data_dir = output_dir.parent
    matching_experiments = _find_matching_experiments_for_reuse(base_data_dir, config)
    
    if not matching_experiments:
        return False, "No matching experiments found with compatible transformed data"
    
    # Step 3: Use the most recent matching experiment
    source_experiment = max(matching_experiments, key=lambda p: p.stat().st_mtime)
    
    print(f"✅ Found matching experiment: {source_experiment.name}")
    print(f"   📁 Source: {source_experiment}")
    print(f"   📁 Target: {output_dir}")
    
    # Step 4: Create hard links
    success, message = _create_hard_link_reuse(
        source_experiment, 
        output_dir, 
        "transformed"
    )
    
    if success:
        return True, f"Hard linked from {source_experiment.name}: {message}"
    else:
        return False, f"Failed to create hard links: {message}"


def _find_matching_experiments_for_reuse(base_data_dir: Path, config: 'UnifiedConfigHandler') -> List[Path]:
    """Find experiments with matching transformed data that can be hard linked"""
    
    matching_experiments = []
    current_hash = generate_stage_hash(config, "transformed")
    
    print(f"🔍 Looking for experiments with hash: {current_hash[:8]}...")
    
    for experiment_dir in base_data_dir.iterdir():
        if experiment_dir.is_dir() and experiment_dir.name != config.project_name:
            transformed_dir = experiment_dir / "transformed"
            hash_file = transformed_dir / ".config_hash.txt"
            
            if hash_file.exists():
                saved_hash = hash_file.read_text().strip()
                
                if saved_hash == current_hash:
                    # Check if data is complete and valid
                    if _validate_transformed_stage(transformed_dir, config):
                        matching_experiments.append(experiment_dir)
                        print(f"   ✅ Found match: {experiment_dir.name}")
    
    return matching_experiments


def check_and_setup_processed_subjects_reuse(
    output_dir: Path, 
    config: 'UnifiedConfigHandler'
) -> Tuple[bool, str]:
    """
    Check for processed subjects data reuse across experiments using hard links.
    
    This function:
    1. Checks if current experiment already has valid processed subjects data
    2. If not, looks for matching experiments with compatible data
    3. Creates hard links to reuse data across experiments
    
    Args:
        output_dir: Current experiment output directory
        config: Current experiment configuration
        
    Returns:
        Tuple of (can_reuse, reason)
    """
    
    # Step 1: Check if current experiment already has valid processed subjects data
    can_reuse_current, reason_current = check_stage_reuse(
        output_dir, "processed_subjects", config, "Yes"
    )
    
    if can_reuse_current:
        print(f"✅ Current experiment has valid data: {reason_current}")
        return True, reason_current
    
    print("❌ Current experiment has no valid processed subjects data")
    print("🔍 Looking for cross-experiment reuse...")
    
    # Step 2: Look for matching experiments
    base_data_dir = output_dir.parent
    matching_experiments = _find_matching_experiments_for_processed_subjects_reuse(base_data_dir, config)
    
    if not matching_experiments:
        return False, "No matching experiments found with compatible processed subjects data"
    
    # Step 3: Use the most recent matching experiment
    source_experiment = max(matching_experiments, key=lambda p: p.stat().st_mtime)
    
    print(f"✅ Found matching experiment: {source_experiment.name}")
    print(f"   📁 Source: {source_experiment}")
    print(f"   📁 Target: {output_dir}")
    
    # Step 4: Create hard links
    success, message = _create_hard_link_reuse(
        source_experiment, 
        output_dir, 
        "processed_subjects"
    )
    
    if success:
        return True, f"Hard linked from {source_experiment.name}: {message}"
    else:
        return False, f"Failed to create hard links: {message}"


def _find_matching_experiments_for_processed_subjects_reuse(base_data_dir: Path, config: 'UnifiedConfigHandler') -> List[Path]:
    """Find experiments with matching processed subjects data that can be hard linked"""
    
    matching_experiments = []
    current_hash = generate_stage_hash(config, "processed_subjects")
    
    print(f"🔍 Looking for experiments with hash: {current_hash[:8]}...")
    
    for experiment_dir in base_data_dir.iterdir():
        if experiment_dir.is_dir() and experiment_dir.name != config.project_name:
            processed_subjects_dir = experiment_dir / "processed_subjects"
            hash_file = processed_subjects_dir / ".config_hash.txt"
            
            if hash_file.exists():
                saved_hash = hash_file.read_text().strip()
                
                if saved_hash == current_hash:
                    # Check if data is complete and valid (_SUCCESS flag exists, parquet files exist)
                    success_file = processed_subjects_dir / "_SUCCESS"
                    parquet_files = list(processed_subjects_dir.glob("*.parquet"))
                    
                    if success_file.exists() and len(parquet_files) > 0:
                        matching_experiments.append(experiment_dir)
                        print(f"   ✅ Found match: {experiment_dir.name}")
    
    return matching_experiments


def _create_hard_link_reuse(
    source_experiment_dir: Path, 
    target_experiment_dir: Path, 
    stage: str
) -> Tuple[bool, str]:
    """Create hard links for true data sharing (same inode) - handles complex directory structures"""
    
    source_dir = source_experiment_dir / stage
    target_dir = target_experiment_dir / stage
    
    if not source_dir.exists():
        return False, f"Source directory does not exist: {source_dir}"
    
    # Create target directory structure
    target_dir.mkdir(parents=True, exist_ok=True)
    
    linked_files = 0
    total_size = 0
    
    print(f"🔗 Creating hard links from {source_dir} to {target_dir}")
    print(f"   📁 Recursively linking all files and directories...")
    
    # Recursively create hard links for all files (not just parquet)
    for source_file in source_dir.rglob("*"):
        if source_file.is_file():
            relative_path = source_file.relative_to(source_dir)
            target_file = target_dir / relative_path
            
            # Create parent directories
            target_file.parent.mkdir(parents=True, exist_ok=True)
            
            # Create hard link (same inode!)
            target_file.hardlink_to(source_file)
            linked_files += 1
            total_size += source_file.stat().st_size
            
            print(f"   🔗 {relative_path}")
    
    # Copy metadata files (not hard linked) - these are usually hidden files
    for meta_file in source_dir.rglob(".*"):
        if meta_file.is_file():
            relative_path = meta_file.relative_to(source_dir)
            target_meta_file = target_dir / relative_path
            
            # Check if target file already exists (from hard linking)
            if not target_meta_file.exists():
                target_meta_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(meta_file, target_meta_file)
                print(f"   📋 {relative_path}")
            else:
                print(f"   🔗 {relative_path} (already hard linked)")
    
    # Create _SUCCESS flag if it doesn't exist
    success_flag = target_dir / "_SUCCESS"
    if not success_flag.exists():
        success_flag.touch()
        print(f"   📋 _SUCCESS")
    
    return True, f"Created {linked_files} hard links ({total_size/1e9:.2f}GB shared)"


def _save_train_tune_test_sections(test_df: DataFrame, test_data_path: Path, test_subject_ids: List[int], fold_info: Dict, config: 'UnifiedConfigHandler') -> None:
    """Save test data split into train-tune-test sections."""
    from pyspark.sql.functions import col
    
    print(f"   🎯 Train-tune-test mode: Creating group-balanced sections")
    
    # Get group information from config
    groups = config.raw_config.get("data_input", {}).get("groups", {})
    
    # Create subject to group mapping
    subject_to_group = {}
    for group_name, group_paths in groups.items():
        for path in group_paths:
            from eeg_spark_etl.utils import extract_subject_id
            subject_id = extract_subject_id(path)
            if subject_id in test_subject_ids:
                subject_to_group[subject_id] = group_name
    
    # Create balanced sections
    section_1_subjects, section_2_subjects = _create_balanced_sections(test_subject_ids, subject_to_group, config)
    
    # Create section directories
    section_1_name = "_".join(f"sub-{sid}" for sid in sorted(section_1_subjects))
    section_2_name = "_".join(f"sub-{sid}" for sid in sorted(section_2_subjects))
    
    section_1_path = test_data_path / section_1_name
    section_2_path = test_data_path / section_2_name
    section_1_path.mkdir(parents=True, exist_ok=True)
    section_2_path.mkdir(parents=True, exist_ok=True)
    
    # ✅ FIX: Get random_seed from config for deterministic shuffling (if shuffle enabled)
    if hasattr(config, 'global_random_seed'):
        # UnifiedConfigHandler
        random_seed = config.global_random_seed
    elif hasattr(config, 'raw_config'):
        # UnifiedConfigHandler via raw_config
        random_seed = config.raw_config.get("project", {}).get("random_seed", 42)
    elif isinstance(config, dict):
        # Legacy dict format
        random_seed = config.get("project", {}).get("random_seed", 42)
    else:
        random_seed = 42  # Fallback
    
    # Save section data
    section_1_df = test_df.filter(col("SubjectID").isin(section_1_subjects))
    section_1_df.rdd.setName(f"save_lpso_fold_{fold_info.get('fold_idx', 'unknown')}_section_1_parquet")
    safe_parquet_write(section_1_df, str(section_1_path), f"LPSO fold {fold_info.get('fold_idx', 'unknown')} section 1 data", config.shuffle_transformed_data, random_seed=random_seed)
    
    section_2_df = test_df.filter(col("SubjectID").isin(section_2_subjects))
    section_2_df.rdd.setName(f"save_lpso_fold_{fold_info.get('fold_idx', 'unknown')}_section_2_parquet")
    safe_parquet_write(section_2_df, str(section_2_path), f"LPSO fold {fold_info.get('fold_idx', 'unknown')} section 2 data", config.shuffle_transformed_data, random_seed=random_seed)
    
    # Create _SUCCESS flags
    (section_1_path / "_SUCCESS").touch()
    (section_2_path / "_SUCCESS").touch()
    
    print(f"      🎯 Section 1: {section_1_name} (subjects: {section_1_subjects})")
    print(f"      📊 Section 2: {section_2_name} (subjects: {section_2_subjects})")


def _create_balanced_sections(test_subject_ids: List[int], subject_to_group: Dict[int, str], config: 'UnifiedConfigHandler') -> Tuple[List[int], List[int]]:
    """Create group-balanced sections for train-tune-test mode."""
    import random
    
    # Group subjects by their group
    groups = {}
    for subject_id in test_subject_ids:
        group_name = subject_to_group.get(subject_id, 'unknown')
        if group_name not in groups:
            groups[group_name] = []
        groups[group_name].append(subject_id)
    
    # Create balanced sections
    section_1_subjects = []
    section_2_subjects = []
    
    # Use config random seed for reproducibility
    random_seed = config.raw_config.get("data_input", {}).get("random_seed", 42)
    random.seed(random_seed)
    
    for group_name, subjects in groups.items():
        # Shuffle subjects within each group
        shuffled_subjects = subjects.copy()
        random.shuffle(shuffled_subjects)
        
        # Split subjects from this group between sections
        mid_point = len(shuffled_subjects) // 2
        section_1_subjects.extend(shuffled_subjects[:mid_point])
        section_2_subjects.extend(shuffled_subjects[mid_point:])
    
    return section_1_subjects, section_2_subjects