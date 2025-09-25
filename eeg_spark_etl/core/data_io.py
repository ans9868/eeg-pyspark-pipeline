from typing import Any, Dict, List, Tuple, Union
from pyspark.sql import DataFrame, SparkSession
import os
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union, Optional

# Import UnifiedConfigHandler for type hints
try:
    from config_handler import UnifiedConfigHandler
except ImportError:
    # Fallback for when config_handler is not available
    UnifiedConfigHandler = None


def check_mounted_data(config: 'UnifiedConfigHandler', verbose: bool = True) -> bool:
    """Check that all data paths specified in the config are accessible."""
    if verbose:
        print("🔍 Checking mounted data accessibility...")
    
    # Use UnifiedConfigHandler
    groups = config.groups
    if not groups:
        if verbose:
            print("✗ No groups found in config")
        return False
    all_paths: List[str] = []
    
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
    accessible_count: int = 0
    inaccessible_paths: List[str] = []
    
    for file_path in all_paths:
        try:
            # Resolve the real path (follows symlinks)
            real_path: str = os.path.realpath(file_path)
            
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



# ! Check if this is diong it correctly as I think we are saving and checking different parts of the config ... 
# also we need to allow it to recieve parts of the raw config 
# processed_subjects/.config_hash.txt = hash(config.subjects.get_json() + config.features_extracted.get_json())
# transformed/.config_hash.txt = hash(config.subjects.get_json() + config.features_extracted.get_json() + config.feature_transformation.get_json())
def hash_stage_config(config: 'UnifiedConfigHandler', keys: List[str]) -> str:
    """Create a consistent hash of selected config keys."""
    raw_config = config.get_raw_config()
    relevant: Dict[str, Any] = {key: raw_config.get(key) for key in keys}
    serialized: str = json.dumps(relevant, sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()


def config_matches(output_dir: Path, stage: str, config: 'UnifiedConfigHandler', keys: List[str]) -> bool:
    """Check if saved hash for a stage matches current config."""
    hash_file: Path = output_dir / stage / ".config_hash.txt"
    print(f"🔍 Checking if config hash matches for {stage}...")
    print(f"🔍 Hash file: {hash_file}")
    if not hash_file.exists():
        print(f"✗ No config hash file found in {stage} directory")
        return False
    saved_hash: str = hash_file.read_text().strip()
    current_hash: str = hash_stage_config(config, keys)
    print(f"🔍 Saved hash: {saved_hash}")
    print(f"🔍 Current hash: {current_hash}")
    return saved_hash == current_hash


def save_stage_hash(output_dir: Path, stage: str, config: 'UnifiedConfigHandler', keys: List[str]) -> None:
    """Save hash of relevant config keys for a stage."""
    hash_val: str = hash_stage_config(config, keys)
    stage_dir: Path = output_dir / stage
    stage_dir.mkdir(exist_ok=True)
    
    # Remove old config hash file if it exists
    hash_file: Path = stage_dir / ".config_hash.txt"
    print(f"🔍 Hash file to save: {hash_file}")
    if hash_file.exists():
        print(f"🔍 Removing old hash file: {hash_file}")
        hash_file.unlink()
    
    # Write new config hash
    hash_file.write_text(hash_val)
    print(f"🔍 Writing new hash file: {hash_file}")
    print(f"💾 Saved config hash for {stage}: {hash_val[:8]}...")


def check_stage_complete(output_dir: Path, stage: str, config: 'UnifiedConfigHandler', keys: List[str]) -> Tuple[bool, str]:
    """
    Robust check for stage completion including _SUCCESS flag, config hash, and data files.
    
    This function now properly handles the actual data structures created by Spark,
    including the snappy.parquet files with UUIDs.
    
    Args:
        output_dir: Base output directory
        stage: Stage name (e.g., "processed_subjects", "transformed")
        config: UnifiedConfigHandler
        keys: Config keys to check for hash matching
        
    Returns:
        Tuple of (is_complete, reason)
        - is_complete: True if stage is complete and can be reused
        - reason: Human-readable reason for the result
    """
    stage_dir: Path = output_dir / stage
    print(f"🔍 check_stage_complete {stage} Stage directory: {stage_dir}")
    
    # Check if stage directory exists
    if not stage_dir.exists():
        print(f"🔍 Stage directory {stage} does not exist")
        return False, f"Stage directory {stage} does not exist"
    
    # Check for _SUCCESS flag
    success_flag: Path = stage_dir / "_SUCCESS"
    print(f"🔍 check_stage_complete {stage} checking Success flag: {success_flag}")
    if not success_flag.exists():
        print(f"🔍 check_stage_complete {stage} No _SUCCESS flag found in {stage} directory")
        return False, f"No _SUCCESS flag found in {stage} directory"
    
    # Check for config hash match
    hash_file: Path = stage_dir / ".config_hash.txt"
    if not hash_file.exists():
        print(f"🔍 check_stage_complete {stage} No config hash file found in {stage} directory")
        return False, f"No config hash file found in {stage} directory"
    
    # Validate config hash
    try:
        saved_hash: str = hash_file.read_text().strip()
        print(f"🔍 check_stage_complete {stage} Saved hash: {saved_hash}")
        # Use UnifiedConfigHandler for hash calculation
        current_hash: str = hash_stage_config(config, keys)
        print(f"🔍 check_stage_complete {stage} Current hash: {current_hash}")
        if saved_hash != current_hash:
            print(f"🔍 check_stage_complete {stage} Config hash mismatch - saved: {saved_hash[:8]}..., current: {current_hash[:8]}...")
            return False, f"Config hash mismatch in {stage} - saved: {saved_hash[:8]}..., current: {current_hash[:8]}..."
    except Exception as e:
        print(f"🔍 check_stage_complete {stage} Error reading config hash: {e}")
        return False, f"Error reading config hash for {stage}: {e}"
    
    # Check for parquet files (including snappy.parquet files with UUIDs)
    parquet_files: List[Path] = list(stage_dir.glob("*.parquet"))
    if not parquet_files:
        print(f"🔍 check_stage_complete {stage} No parquet files found in {stage} directory")
        return False, f"No parquet files found in {stage} directory"
    
    # All checks passed
    return True, f"Stage {stage} is complete and can be reused ({len(parquet_files)} parquet files)"


def load_stage_data(spark: SparkSession, output_dir: Path, stage: str, config: 'UnifiedConfigHandler' = None) -> DataFrame:
    """
    Load data from a completed stage directory.
    Handles LPSO-specific directory structures for transformed stage.
    
    This function now properly handles the actual data structures created by Spark,
    including loading all parquet files in a directory (not just the first one).
    
    Args:
        spark: SparkSession
        output_dir: Base output directory
        stage: Stage name
        config: UnifiedConfigHandler (required for transformed stage)
        
    Returns:
        DataFrame loaded from the stage directory
    """
    stage_dir: Path = output_dir / stage
    print(f"🔍 load_stage_data {stage} Stage directory: {stage_dir}")
    
    # Special handling for transformed stage with LPSO
    if stage == "transformed" and config is not None:
        print(f"🔍 load_stage_data {stage} Loading transformed stage data")
        return _load_transformed_stage_data(spark, stage_dir, config)
    
    # Standard loading for other stages (e.g., processed_subjects)
    parquet_files: List[Path] = list(stage_dir.glob("*.parquet"))
    print(f"🔍 load_stage_data {stage} Parquet files: {parquet_files}")
    if not parquet_files:
        print(f"🔍 load_stage_data {stage} No parquet files found in {stage} directory")
        raise FileNotFoundError(f"No parquet files found in {stage} directory")
    
    # Load all parquet files in the directory (Spark handles this efficiently)
    print(f"📥 Loading data from {stage}: {len(parquet_files)} parquet files")
    print(f"   Directory: {stage_dir}")
    
    # Use the directory path directly - Spark will read all parquet files
    return spark.read.parquet(str(stage_dir))


def _load_transformed_stage_data(spark: SparkSession, transformed_dir: Path, config: 'UnifiedConfigHandler') -> DataFrame:
    """
    Load data from transformed stage, handling LPSO-specific directory structures.
    
    Args:
        spark: SparkSession
        transformed_dir: Transformed directory path
        config: UnifiedConfigHandler
        
    Returns:
        DataFrame loaded from the transformed stage
    """
    # Use UnifiedConfigHandler
    strategy = config.data_leakage_strategy
    use_lpso = config.uses_lpso
    
    if use_lpso and "LPSO (Leave-P-Subjects-Out)" in strategy:
        # LPSO strategy - load from individual fold directories
        return _load_lpso_transformed_data(spark, transformed_dir, config)
    else:
        # Non-LPSO strategy - load from standard directories
        return _load_standard_transformed_data(spark, transformed_dir, config)


def _load_lpso_transformed_data(spark: SparkSession, transformed_dir: Path, config: 'UnifiedConfigHandler') -> DataFrame:
    """
    Load data from LPSO transformed stage by combining all fold directories.
    
    Args:
        spark: SparkSession
        transformed_dir: Transformed directory path
        config: UnifiedConfigHandler
        
    Returns:
        Combined DataFrame from all LPSO folds
    """
    # Use UnifiedConfigHandler
    lpso_folds = config.lpso_folds or []
    
    if not lpso_folds:
        raise ValueError("No LPSO folds found in configuration")
    
    # Load data from each fold directory
    all_dfs = []
    
    for fold_idx, test_subject_paths in enumerate(lpso_folds):
        # Extract subject IDs for directory naming
        from eeg_spark_etl.utils import extract_subject_id
        test_subject_ids = []
        for test_path in test_subject_paths:
            subject_id = extract_subject_id(test_path)
            test_subject_ids.append(subject_id)
        
        # Create fold directory name
        fold_dir_name = "_".join(sorted(test_subject_ids))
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
        
        # Check for train data
        train_parquet_files = list(train_data_dir.glob("*.parquet"))
        if not train_parquet_files:
            raise FileNotFoundError(f"No train parquet files found in: {train_data_dir}")
        
        # Check for test data
        test_parquet_files = list(test_data_dir.glob("*.parquet"))
        if not test_parquet_files:
            raise FileNotFoundError(f"No test parquet files found in: {test_data_dir}")
        
        # Load train and test DataFrames (load all parquet files in each directory)
        print(f"📥 Loading LPSO fold {fold_idx + 1} train data: {len(train_parquet_files)} files from {train_data_dir}")
        print(f"📥 Loading LPSO fold {fold_idx + 1} test data: {len(test_parquet_files)} files from {test_data_dir}")
        
        train_df = spark.read.parquet(str(train_data_dir))
        test_df = spark.read.parquet(str(test_data_dir))
        
        # Combine train and test for this fold
        fold_df = train_df.union(test_df)
        all_dfs.append(fold_df)
    
    # Combine all fold DataFrames
    if len(all_dfs) == 1:
        return all_dfs[0]
    else:
        print(f"🔄 Combining {len(all_dfs)} LPSO fold DataFrames...")
        combined_df = all_dfs[0]
        for fold_df in all_dfs[1:]:
            combined_df = combined_df.union(fold_df)
        
        print(f"✅ Combined {len(all_dfs)} LPSO folds into single DataFrame")
        return combined_df


def _load_standard_transformed_data(spark: SparkSession, transformed_dir: Path, config: 'UnifiedConfigHandler') -> DataFrame:
    """
    Load data from standard (non-LPSO) transformed stage.
    
    Args:
        spark: SparkSession
        transformed_dir: Transformed directory path
        config: UnifiedConfigHandler
        
    Returns:
        DataFrame loaded from the transformed stage
    """
    # Use UnifiedConfigHandler
    strategy = config.data_leakage_strategy
    
    if '1 test/1 train split' in strategy:
        expected_dir = transformed_dir / "train_test_split"
    elif 'Within-subject' in strategy and 'train/test split' in strategy:
        expected_dir = transformed_dir / "within_subject_split"
    elif 'Transform all data together' in strategy:
        expected_dir = transformed_dir / "all_data_together"
    else:
        # Fallback to checking transformed directory directly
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
    
    # Check for train data
    train_parquet_files = list(train_data_dir.glob("*.parquet"))
    if not train_parquet_files:
        raise FileNotFoundError(f"No train parquet files found in: {train_data_dir}")
    
    # Check for test data (may be empty for all_data_together strategy)
    test_parquet_files = list(test_data_dir.glob("*.parquet"))
    
    # Load train DataFrame (all parquet files)
    print(f"📥 Loading train data: {len(train_parquet_files)} files from {train_data_dir}")
    train_df = spark.read.parquet(str(train_data_dir))
    
    # Load test DataFrame if it exists (all parquet files)
    if test_parquet_files:
        print(f"📥 Loading test data: {len(test_parquet_files)} files from {test_data_dir}")
        test_df = spark.read.parquet(str(test_data_dir))
        # Combine train and test
        return train_df.union(test_df)
    else:
        print(f"📥 No test data found in: {test_data_dir}")
        # Return only train data (for all_data_together strategy)
        return train_df


def check_stage_reuse_robust(output_dir: Path, stage: str, config: 'UnifiedConfigHandler', keys: List[str], reuse_flag: str) -> Tuple[bool, str]:
    """
    Robust check for stage reuse including _SUCCESS flag, config hash, and data files.
    Handles LPSO-specific directory structures for transformed stage.
    
    Args:
        output_dir: Base output directory
        stage: Stage name
        config: UnifiedConfigHandler
        keys: Config keys to check for hash matching
        reuse_flag: Reuse flag from config ("Yes"/"No")
        
    Returns:
        Tuple of (can_reuse, reason)
        - can_reuse: True if stage can be safely reused
        - reason: Human-readable reason for the result
    """
    # Check if reuse is enabled
    if reuse_flag != "Yes":
        return False, f"Reuse not enabled for {stage} (flag: {reuse_flag})"
    
    # Special handling for transformed stage with LPSO
    if stage == "transformed":
        return _check_transformed_stage_reuse(output_dir, config, keys)
    
    # Check if stage is complete (standard handling for other stages)
    is_complete, reason = check_stage_complete(output_dir, stage, config, keys)
    
    if is_complete:
        return True, reason
    else:
        return False, reason


def _check_transformed_stage_reuse(output_dir: Path, config: 'UnifiedConfigHandler', keys: List[str]) -> Tuple[bool, str]:
    """
    Check if transformed stage can be reused, handling LPSO-specific directory structures.
    
    Args:
        output_dir: Base output directory
        config: UnifiedConfigHandler or UnifiedConfigHandler
        keys: Config keys to check for hash matching
        
    Returns:
        Tuple of (can_reuse, reason)
    """
    transformed_dir: Path = output_dir / "transformed"
    
    # Check if transformed directory exists
    if not transformed_dir.exists():
        return False, "Transformed directory does not exist"
    
    # Use UnifiedConfigHandler
    strategy = config.data_leakage_strategy
    use_lpso = config.uses_lpso
    
    if use_lpso and "LPSO (Leave-P-Subjects-Out)" in strategy:
        # LPSO strategy - check for individual fold directories
        return _check_lpso_transformed_reuse(transformed_dir, config, keys)
    else:
        # Non-LPSO strategy - check for standard directories
        return _check_standard_transformed_reuse(transformed_dir, config, keys)


def _check_lpso_transformed_reuse(transformed_dir: Path, config: 'UnifiedConfigHandler', keys: List[str]) -> Tuple[bool, str]:
    """
    Check if LPSO transformed stage can be reused.
    
    Args:
        transformed_dir: Transformed directory path
        config: UnifiedConfigHandler or UnifiedConfigHandler
        keys: Config keys to check for hash matching
        
    Returns:
        Tuple of (can_reuse, reason)
    """
    # Use UnifiedConfigHandler
    lpso_folds = config.lpso_folds or []
    individual_lpso = config.individual_lpso
    
    if not lpso_folds:
        return False, "No LPSO folds found in configuration"
    
    # Check for config hash file
    hash_file: Path = transformed_dir / ".config_hash.txt"
    if not hash_file.exists():
        return False, "No config hash file found in transformed directory"
    
    # Validate config hash
    try:
        saved_hash: str = hash_file.read_text().strip()
        current_hash: str = hash_stage_config(config, keys)
        if saved_hash != current_hash:
            return False, f"Config hash mismatch - saved: {saved_hash[:8]}..., current: {current_hash[:8]}..."
    except Exception as e:
        return False, f"Error reading config hash: {e}"
    
    # Check for individual fold directories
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
        fold_dir_name = "_".join(sorted(test_subject_ids))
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
                # Check for _SUCCESS flags in train_data and test_data subdirectories
                train_success_flag = train_data_dir / "_SUCCESS"
                test_success_flag = test_data_dir / "_SUCCESS"
                
                if not train_success_flag.exists():
                    missing_folds.append(f"{fold_dir_name} (no _SUCCESS flag in train_data)")
                elif not test_success_flag.exists():
                    missing_folds.append(f"{fold_dir_name} (no _SUCCESS flag in test_data)")
                else:
                    # Count parquet files in train and test subdirectories
                    train_parquet_files = list(train_data_dir.glob("*.parquet"))
                    test_parquet_files = list(test_data_dir.glob("*.parquet"))
                    
                    if not train_parquet_files:
                        missing_folds.append(f"{fold_dir_name} (no train parquet files)")
                    elif not test_parquet_files:
                        missing_folds.append(f"{fold_dir_name} (no test parquet files)")
                    else:
                        total_parquet_files += len(train_parquet_files) + len(test_parquet_files)
    
    if missing_folds:
        return False, f"Missing LPSO fold directories or incomplete data: {', '.join(missing_folds)}"
    
    if total_parquet_files == 0:
        return False, "No parquet files found in any LPSO fold directories"
    
    # All checks passed
    fold_type = "individual" if individual_lpso else "group-based"
    return True, f"LPSO transformed stage is complete ({len(lpso_folds)} {fold_type} folds, {total_parquet_files} parquet files)"


def _check_standard_transformed_reuse(transformed_dir: Path, config: 'UnifiedConfigHandler', keys: List[str]) -> Tuple[bool, str]:
    """
    Check if standard (non-LPSO) transformed stage can be reused.
    
    Args:
        transformed_dir: Transformed directory path
        config: UnifiedConfigHandler or UnifiedConfigHandler
        keys: Config keys to check for hash matching
        
    Returns:
        Tuple of (can_reuse, reason)
    """
    # Check for config hash file
    hash_file: Path = transformed_dir / ".config_hash.txt"
    if not hash_file.exists():
        return False, "No config hash file found in transformed directory"
    
    # Validate config hash
    try:
        saved_hash: str = hash_file.read_text().strip()
        # Use UnifiedConfigHandler for hash calculation
        current_hash: str = hash_stage_config(config, keys)
        if saved_hash != current_hash:
            return False, f"Config hash mismatch - saved: {saved_hash[:8]}..., current: {current_hash[:8]}..."
    except Exception as e:
        return False, f"Error reading config hash: {e}"
    
    # Use UnifiedConfigHandler
    strategy = config.data_leakage_strategy
    
    if '1 test/1 train split' in strategy:
        expected_dir = transformed_dir / "train_test_split"
    elif 'Within-subject' in strategy and 'train/test split' in strategy:
        expected_dir = transformed_dir / "within_subject_split"
    elif 'Transform all data together' in strategy:
        expected_dir = transformed_dir / "all_data_together"
    else:
        # Fallback to checking transformed directory directly
        expected_dir = transformed_dir
    
    if not expected_dir.exists():
        return False, f"Expected directory does not exist: {expected_dir}"
    
    # Check for train_data and test_data subdirectories
    train_data_dir = expected_dir / "train_data"
    test_data_dir = expected_dir / "test_data"
    
    if not train_data_dir.exists():
        return False, f"Train data directory not found: {train_data_dir}"
    if not test_data_dir.exists():
        return False, f"Test data directory not found: {test_data_dir}"
    
    # Check for _SUCCESS flags in train_data and test_data subdirectories
    train_success_flag = train_data_dir / "_SUCCESS"
    test_success_flag = test_data_dir / "_SUCCESS"
    
    if not train_success_flag.exists():
        return False, f"No _SUCCESS flag found in train_data directory: {train_data_dir}"
    
    # For all_data_together strategy, test_data might be empty, so don't require _SUCCESS flag
    if 'Transform all data together' not in strategy:
        if not test_success_flag.exists():
            return False, f"No _SUCCESS flag found in test_data directory: {test_data_dir}"
    
    # Check for parquet files in train_data directory
    train_parquet_files = list(train_data_dir.glob("*.parquet"))
    if not train_parquet_files:
        return False, f"No train parquet files found in {train_data_dir}"
    
    # Check for parquet files in test_data directory (may be empty for all_data_together)
    test_parquet_files = list(test_data_dir.glob("*.parquet"))
    
    # All checks passed
    total_files = len(train_parquet_files) + len(test_parquet_files)
    strategy_name = expected_dir.name if expected_dir != transformed_dir else "transformed"
    return True, f"Standard transformed stage is complete ({total_files} parquet files in {strategy_name} - {len(train_parquet_files)} train, {len(test_parquet_files)} test)"


def discover_available_stages(output_dir: Path, config: 'UnifiedConfigHandler') -> Dict[str, Dict[str, Any]]:
    """
    Discover all available stages and their data structures.
    
    This function provides a unified way for both PySpark and Ray to discover
    what data is available and in what format.
    
    Args:
        output_dir: Base output directory
        config: UnifiedConfigHandler
        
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
                "test_data_paths": [str(processed_subjects_dir)]  # Same as train for processed_subjects
            }
    
    # Check transformed stage
    transformed_dir = output_dir / "transformed"
    if transformed_dir.exists():
        # Check for different transformed strategies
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
                    # For all data together, only check train_data _SUCCESS flag
                    # test_data directory may be empty and doesn't need _SUCCESS flag
                    if (train_data_dir.exists() and (train_data_dir / "_SUCCESS").exists()):
                        train_parquet_files = list(train_data_dir.glob("*.parquet"))
                        test_parquet_files = list(test_data_dir.glob("*.parquet")) if test_data_dir.exists() else []
                        
                        if train_parquet_files:
                            # For all data together, use train_data for both train and test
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


"""
Developer notes: 
one function for split_eeg_recording and one for load_stage_data_separate
"""

# # This function splits an EEG recording into a number of splits based on the number of splits provided.
# # Docs: https://mne.tools/stable/generated/mne.Epochs.html#mne.Epochs.save 
# save(fname, split_size='2GB', fmt='single', overwrite=False, split_naming='neuromag', verbose=None)
# could also make the original recording one big epoch then give specific split size the 1 large epoch
# def split_eeg_recording(recording_path: str, output_path: str, number_of_splits: int) -> Bool:
#     raw = mne.io.read_raw_eeglab(recording_path)
#     splits = [point in raw.times for point in raw.times if point % (1/number_of_splits) == 0]
#     epochs = raw.epochs(splits)
#     try:    
#         for epoch in epochs:
#             epoch.save(output_path + f"/epoch_{i}.fif")
#     except Exception as e:
#         print(f"Error splitting recording: {e}")
#         return False
#     finally:
#         del raw
#         del epochs
#         gc.collect()
#    
#     return True

"""
This is an AI proof of concept that may be useful for loading data from a completed stage directory.
At some point it may be used but may be useful in the future when we do spark machine learning if the data is very large.
"""

# def load_stage_data_separate(spark: SparkSession, output_dir: Path, stage: str, config: Dict[str, Any] = None) -> Tuple[DataFrame, DataFrame]:
#     """
#     Load train and test data separately from a completed stage directory.
#     Handles LPSO-specific directory structures for transformed stage.
    
#     Args:
#         spark: SparkSession
#         output_dir: Base output directory
#         stage: Stage name
#         config: UnifiedConfigHandler (required for transformed stage)
        
#     Returns:
#         Tuple of (train_df, test_df) - test_df may be None for all_data_together strategy
#     """
#     stage_dir: Path = output_dir / stage
    
#     # Special handling for transformed stage with LPSO
#     if stage == "transformed" and config is not None:
#         return _load_transformed_stage_data_separate(spark, stage_dir, config)
    
#     # For other stages, return None for test_df since they don't have train/test splits
#     train_df = load_stage_data(spark, output_dir, stage, config)
#     return train_df, None


# def _load_transformed_stage_data_separate(spark: SparkSession, transformed_dir: Path, config: Dict[str, Any]) -> Tuple[DataFrame, DataFrame]:
#     """
#     Load train and test data separately from transformed stage, handling LPSO-specific directory structures.
    
#     Args:
#         spark: SparkSession
#         transformed_dir: Transformed directory path
#         config: UnifiedConfigHandler
        
#     Returns:
#         Tuple of (train_df, test_df) - test_df may be None for all_data_together strategy
#     """
#     # Check data leakage prevention strategy
#     strategy = config.data_leakage_strategy
#     use_lpso = config.uses_lpso
    
#     if use_lpso and "LPSO (Leave-P-Subjects-Out)" in strategy:
#         # LPSO strategy - load from individual fold directories
#         return _load_lpso_transformed_data_separate(spark, transformed_dir, config)
#     else:
#         # Non-LPSO strategy - load from standard directories
#         return _load_standard_transformed_data_separate(spark, transformed_dir, config)


# def _load_lpso_transformed_data_separate(spark: SparkSession, transformed_dir: Path, config: Dict[str, Any]) -> Tuple[DataFrame, DataFrame]:
#     """
#     Load train and test data separately from LPSO transformed stage by combining all fold directories.
    
#     Args:
#         spark: SparkSession
#         transformed_dir: Transformed directory path
#         config: UnifiedConfigHandler
        
#     Returns:
#         Tuple of (combined_train_df, combined_test_df)
#     """
#     # Get LPSO configuration
#     lpso_folds = config.lpso_folds or []
    
#     if not lpso_folds:
#         raise ValueError("No LPSO folds found in configuration")
    
#     # Load data from each fold directory
#     all_train_dfs = []
#     all_test_dfs = []
    
#     for fold_idx, test_subject_paths in enumerate(lpso_folds):
#         # Extract subject IDs for directory naming
#         from eeg_spark_etl.utils import extract_subject_id
#         test_subject_ids = []
#         for test_path in test_subject_paths:
#             subject_id = extract_subject_id(test_path)
#             test_subject_ids.append(subject_id)
        
#         # Create fold directory name
#         fold_dir_name = "_".join(sorted(test_subject_ids))
#         fold_dir = transformed_dir / fold_dir_name
        
#         if not fold_dir.exists():
#             raise FileNotFoundError(f"LPSO fold directory not found: {fold_dir}")
        
#         # Load train and test data from separate subdirectories
#         train_data_dir = fold_dir / "train_data"
#         test_data_dir = fold_dir / "test_data"
        
#         if not train_data_dir.exists():
#             raise FileNotFoundError(f"Train data directory not found: {train_data_dir}")
#         if not test_data_dir.exists():
#             raise FileNotFoundError(f"Test data directory not found: {test_data_dir}")
        
#         # Load train data
#         train_parquet_files = list(train_data_dir.glob("*.parquet"))
#         if not train_parquet_files:
#             raise FileNotFoundError(f"No train parquet files found in: {train_data_dir}")
        
#         # Load test data
#         test_parquet_files = list(test_data_dir.glob("*.parquet"))
#         if not test_parquet_files:
#             raise FileNotFoundError(f"No test parquet files found in: {test_data_dir}")
        
#         # Load train and test DataFrames
#         train_parquet_file = train_parquet_files[0]
#         test_parquet_file = test_parquet_files[0]
        
#         print(f"📥 Loading LPSO fold {fold_idx + 1} train data from: {train_parquet_file}")
#         print(f"📥 Loading LPSO fold {fold_idx + 1} test data from: {test_parquet_file}")
        
#         train_df = spark.read.parquet(str(train_parquet_file))
#         test_df = spark.read.parquet(str(test_parquet_file))
        
#         all_train_dfs.append(train_df)
#         all_test_dfs.append(test_df)
    
#     # Combine all train DataFrames
#     if len(all_train_dfs) == 1:
#         combined_train_df = all_train_dfs[0]
#     else:
#         print(f"🔄 Combining {len(all_train_dfs)} LPSO fold train DataFrames...")
#         combined_train_df = all_train_dfs[0]
#         for train_df in all_train_dfs[1:]:
#             combined_train_df = combined_train_df.union(train_df)
    
#     # Combine all test DataFrames
#     if len(all_test_dfs) == 1:
#         combined_test_df = all_test_dfs[0]
#     else:
#         print(f"🔄 Combining {len(all_test_dfs)} LPSO fold test DataFrames...")
#         combined_test_df = all_test_dfs[0]
#         for test_df in all_test_dfs[1:]:
#             combined_test_df = combined_test_df.union(test_df)
    
#     print(f"✅ Combined {len(lpso_folds)} LPSO folds into separate train and test DataFrames")
#     return combined_train_df, combined_test_df


# def _load_standard_transformed_data_separate(spark: SparkSession, transformed_dir: Path, config: Dict[str, Any]) -> Tuple[DataFrame, DataFrame]:
#     """
#     Load train and test data separately from standard (non-LPSO) transformed stage.
    
#     Args:
#         spark: SparkSession
#         transformed_dir: Transformed directory path
#         config: UnifiedConfigHandler
        
#     Returns:
#         Tuple of (train_df, test_df) - test_df may be None for all_data_together strategy
#     """
#     # Determine expected directory based on strategy
#     strategy = config.data_leakage_strategy
    
#     if '1 test/1 train split' in strategy:
#         expected_dir = transformed_dir / "train_test_split"
#     elif 'Transform all data together' in strategy:
#         expected_dir = transformed_dir / "all_data_together"
#     else:
#         # Fallback to checking transformed directory directly
#         expected_dir = transformed_dir
    
#     if not expected_dir.exists():
#         raise FileNotFoundError(f"Expected transformed directory does not exist: {expected_dir}")
    
#     # Load train and test data from separate subdirectories
#     train_data_dir = expected_dir / "train_data"
#     test_data_dir = expected_dir / "test_data"
    
#     if not train_data_dir.exists():
#         raise FileNotFoundError(f"Train data directory not found: {train_data_dir}")
#     if not test_data_dir.exists():
#         raise FileNotFoundError(f"Test data directory not found: {test_data_dir}")
    
#     # Load train data
#     train_parquet_files = list(train_data_dir.glob("*.parquet"))
#     if not train_parquet_files:
#         raise FileNotFoundError(f"No train parquet files found in: {train_data_dir}")
    
#     # Load test data (may be empty for all_data_together strategy)
#     test_parquet_files = list(test_data_dir.glob("*.parquet"))
    
#     # Load train DataFrame
#     train_parquet_file = train_parquet_files[0]
#     print(f"📥 Loading train data from: {train_parquet_file}")
#     train_df = spark.read.parquet(str(train_parquet_file))
    
#     # Load test DataFrame if it exists
#     if test_parquet_files:
#         test_parquet_file = test_parquet_files[0]
#         print(f"📥 Loading test data from: {test_parquet_file}")
#         test_df = spark.read.parquet(str(test_parquet_file))
#         return train_df, test_df
#     else:
#         print(f"📥 No test data found in: {test_data_dir}")
#         # Return only train data (for all_data_together strategy)
#         return train_df, None
