from typing import Any, Dict, List, Tuple, Union
from pyspark.sql import DataFrame, SparkSession
import os
import hashlib
import json
from pathlib import Path

# Import UnifiedConfigHandler for type hints
try:
    from config_handler import UnifiedConfigHandler
except ImportError:
    # Fallback for when config_handler is not available
    UnifiedConfigHandler = None


def check_mounted_data(config: Union['UnifiedConfigHandler', Dict[str, Any]], verbose: bool = True) -> bool:
    """Check that all data paths specified in the config are accessible."""
    if verbose:
        print("🔍 Checking mounted data accessibility...")
    
    # Handle both UnifiedConfigHandler and legacy dict
    if hasattr(config, 'groups'):
        # It's a UnifiedConfigHandler
        groups = config.groups
        if not groups:
            if verbose:
                print("✗ No groups found in config")
            return False
    else:
        # It's a legacy dict
        if "data_input" not in config or "groups" not in config["data_input"]:
            if verbose:
                print("✗ No data_input.groups found in config")
            return False
        groups: Dict[str, Any] = config["data_input"]["groups"]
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


def check_raw_data(config: Dict[str, Any], verbose: bool = True) -> bool:
    print("DEPRECATED: check_raw_data is deprecated and will be removed in a future version")
    reuse_expanded: str = config["data_input"]["reuse_expanded"]
    save_expanded: str = config["data_input"]["save_expanded"]
    output_dir: str = config["project"]["output_dir"]
    
    if verbose:
        print("🔍 Checking raw data availability...")
        print(f"   Reuse Expanded: {reuse_expanded}")
        print(f"   Save Expanded: {save_expanded}")
        print(f"   Output Directory: {output_dir}")
        print("")
    
    return False


def check_feature_extracted_data(config: Dict[str, Any], verbose: bool = True) -> bool:
    output_dir: str = config["project"]["output_dir"]
    
    if verbose:
        print("🔍 Checking feature extracted data availability...")
        print(f"   Output Directory: {output_dir}")
        print("   ⚠️  Feature extracted data check not implemented yet")
        print("")
    
    return False


def load_raw_data(config: Dict[str, Any], spark: SparkSession, verbose: bool = True) -> DataFrame:
    if verbose:
        print("📥 Loading raw data...")
        print(f"   Data Input Groups: {len(config['data_input']['groups'])} groups")
        
        for group_name, files in config['data_input']['groups'].items():
            if isinstance(files, list):
                print(f"     - {group_name}: {len(files)} files")
                for i, file_path in enumerate(files, 1):
                    print(f"       {i}. {file_path}")
            else:
                print(f"     - {group_name}: {files}")
        
        print("   ⚠️  Raw data loading not implemented yet - creating empty DataFrame")
        print("")
    
    # Placeholder implementation - would load actual EEG data
    return spark.createDataFrame([], "string")


def save_features(df: DataFrame, config: Dict[str, Any], verbose: bool = True) -> None:
    output_dir: str = config["project"]["output_dir"]
    
    if verbose:
        print("💾 Saving features...")
        print(f"   Output Directory: {output_dir}")
        print(f"   DataFrame Schema: {df.schema}")
        print(f"   DataFrame Count: {df.count()}")
        print("   ⚠️  Feature saving not implemented yet")
        print("")
    
    # Placeholder implementation - would save actual data


def hash_stage_config(config: Dict[str, Any], keys: List[str]) -> str:
    """Create a consistent hash of selected config keys."""
    relevant: Dict[str, Any] = {key: config.get(key) for key in keys}
    serialized: str = json.dumps(relevant, sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()


def config_matches(output_dir: Path, stage: str, config: Dict[str, Any], keys: List[str]) -> bool:
    """Check if saved hash for a stage matches current config."""
    hash_file: Path = output_dir / stage / ".config_hash.txt"
    if not hash_file.exists():
        return False
    saved_hash: str = hash_file.read_text().strip()
    current_hash: str = hash_stage_config(config, keys)
    return saved_hash == current_hash


def save_stage_hash(output_dir: Path, stage: str, config: Dict[str, Any], keys: List[str]) -> None:
    """Save hash of relevant config keys for a stage."""
    hash_val: str = hash_stage_config(config, keys)
    stage_dir: Path = output_dir / stage
    stage_dir.mkdir(exist_ok=True)
    
    # Remove old config hash file if it exists
    hash_file: Path = stage_dir / ".config_hash.txt"
    if hash_file.exists():
        hash_file.unlink()
    
    # Write new config hash
    hash_file.write_text(hash_val)
    print(f"💾 Saved config hash for {stage}: {hash_val[:8]}...")


def check_stage_complete(output_dir: Path, stage: str, config: Dict[str, Any], keys: List[str]) -> Tuple[bool, str]:
    """
    Robust check for stage completion including _SUCCESS flag, config hash, and data files.
    
    Args:
        output_dir: Base output directory
        stage: Stage name (e.g., "processed_subjects", "transformed")
        config: Configuration dictionary
        keys: Config keys to check for hash matching
        
    Returns:
        Tuple of (is_complete, reason)
        - is_complete: True if stage is complete and can be reused
        - reason: Human-readable reason for the result
    """
    stage_dir: Path = output_dir / stage
    
    # Check if stage directory exists
    if not stage_dir.exists():
        return False, f"Stage directory {stage} does not exist"
    
    # Check for _SUCCESS flag
    success_flag: Path = stage_dir / "_SUCCESS"
    if not success_flag.exists():
        return False, f"No _SUCCESS flag found in {stage} directory"
    
    # Check for config hash match
    hash_file: Path = stage_dir / ".config_hash.txt"
    if not hash_file.exists():
        return False, f"No config hash file found in {stage} directory"
    
    # Validate config hash
    try:
        saved_hash: str = hash_file.read_text().strip()
        current_hash: str = hash_stage_config(config, keys)
        if saved_hash != current_hash:
            return False, f"Config hash mismatch in {stage} - saved: {saved_hash[:8]}..., current: {current_hash[:8]}..."
    except Exception as e:
        return False, f"Error reading config hash for {stage}: {e}"
    
    # Check for parquet files
    parquet_files: List[Path] = list(stage_dir.glob("*.parquet"))
    if not parquet_files:
        return False, f"No parquet files found in {stage} directory"
    
    # All checks passed
    return True, f"Stage {stage} is complete and can be reused ({len(parquet_files)} parquet files)"


def load_stage_data(spark: SparkSession, output_dir: Path, stage: str, config: Dict[str, Any] = None) -> DataFrame:
    """
    Load data from a completed stage directory.
    Handles LOSO-specific directory structures for transformed stage.
    
    Args:
        spark: SparkSession
        output_dir: Base output directory
        stage: Stage name
        config: Configuration dictionary (required for transformed stage)
        
    Returns:
        DataFrame loaded from the stage directory
    """
    stage_dir: Path = output_dir / stage
    
    # Special handling for transformed stage with LOSO
    if stage == "transformed" and config is not None:
        return _load_transformed_stage_data(spark, stage_dir, config)
    
    # Standard loading for other stages
    parquet_files: List[Path] = list(stage_dir.glob("*.parquet"))
    
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {stage} directory")
    
    # Load the first parquet file found
    parquet_file: Path = parquet_files[0]
    print(f"📥 Loading data from {stage}: {parquet_file}")
    
    return spark.read.parquet(str(parquet_file))


def _load_transformed_stage_data(spark: SparkSession, transformed_dir: Path, config: Union['UnifiedConfigHandler', Dict[str, Any]]) -> DataFrame:
    """
    Load data from transformed stage, handling LOSO-specific directory structures.
    
    Args:
        spark: SparkSession
        transformed_dir: Transformed directory path
        config: Configuration dictionary
        
    Returns:
        DataFrame loaded from the transformed stage
    """
    # Handle both UnifiedConfigHandler and legacy dict
    if hasattr(config, 'data_leakage_strategy'):
        # It's a UnifiedConfigHandler
        strategy = config.data_leakage_strategy
        use_loso = config.uses_loso
    else:
        # It's a legacy dict
        data_leakage_config = config.get('data_leakage_prevention', {})
        strategy = data_leakage_config.get('strategy', 'Transform all data together')
        use_loso = data_leakage_config.get('use_loso', False)
    
    if use_loso and "LOSO (Leave-One-Subject-Out)" in strategy:
        # LOSO strategy - load from individual fold directories
        return _load_loso_transformed_data(spark, transformed_dir, config)
    else:
        # Non-LOSO strategy - load from standard directories
        return _load_standard_transformed_data(spark, transformed_dir, config)


def _load_loso_transformed_data(spark: SparkSession, transformed_dir: Path, config: Union['UnifiedConfigHandler', Dict[str, Any]]) -> DataFrame:
    """
    Load data from LOSO transformed stage by combining all fold directories.
    
    Args:
        spark: SparkSession
        transformed_dir: Transformed directory path
        config: Configuration dictionary
        
    Returns:
        Combined DataFrame from all LOSO folds
    """
    # Handle both UnifiedConfigHandler and legacy dict
    if hasattr(config, 'loso_folds'):
        # It's a UnifiedConfigHandler
        loso_folds = config.loso_folds or []
    else:
        # It's a legacy dict
        data_leakage_config = config.get('data_leakage_prevention', {})
        loso_folds = data_leakage_config.get('loso_folds', [])
    
    if not loso_folds:
        raise ValueError("No LOSO folds found in configuration")
    
    # Load data from each fold directory
    all_dfs = []
    
    for fold_idx, test_subject_paths in enumerate(loso_folds):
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
            raise FileNotFoundError(f"LOSO fold directory not found: {fold_dir}")
        
        # Load train and test data from separate subdirectories
        train_data_dir = fold_dir / "train_data"
        test_data_dir = fold_dir / "test_data"
        
        if not train_data_dir.exists():
            raise FileNotFoundError(f"Train data directory not found: {train_data_dir}")
        if not test_data_dir.exists():
            raise FileNotFoundError(f"Test data directory not found: {test_data_dir}")
        
        # Load train data
        train_parquet_files = list(train_data_dir.glob("*.parquet"))
        if not train_parquet_files:
            raise FileNotFoundError(f"No train parquet files found in: {train_data_dir}")
        
        # Load test data
        test_parquet_files = list(test_data_dir.glob("*.parquet"))
        if not test_parquet_files:
            raise FileNotFoundError(f"No test parquet files found in: {test_data_dir}")
        
        # Load train and test DataFrames
        train_parquet_file = train_parquet_files[0]
        test_parquet_file = test_parquet_files[0]
        
        print(f"📥 Loading LOSO fold {fold_idx + 1} train data from: {train_parquet_file}")
        print(f"📥 Loading LOSO fold {fold_idx + 1} test data from: {test_parquet_file}")
        
        train_df = spark.read.parquet(str(train_parquet_file))
        test_df = spark.read.parquet(str(test_parquet_file))
        
        # Combine train and test for this fold
        fold_df = train_df.union(test_df)
        all_dfs.append(fold_df)
    
    # Combine all fold DataFrames
    if len(all_dfs) == 1:
        return all_dfs[0]
    else:
        print(f"🔄 Combining {len(all_dfs)} LOSO fold DataFrames...")
        combined_df = all_dfs[0]
        for fold_df in all_dfs[1:]:
            combined_df = combined_df.union(fold_df)
        
        print(f"✅ Combined {len(all_dfs)} LOSO folds into single DataFrame")
        return combined_df


def _load_standard_transformed_data(spark: SparkSession, transformed_dir: Path, config: Union['UnifiedConfigHandler', Dict[str, Any]]) -> DataFrame:
    """
    Load data from standard (non-LOSO) transformed stage.
    
    Args:
        spark: SparkSession
        transformed_dir: Transformed directory path
        config: Configuration dictionary
        
    Returns:
        DataFrame loaded from the transformed stage
    """
    # Handle both UnifiedConfigHandler and legacy dict
    if hasattr(config, 'data_leakage_strategy'):
        # It's a UnifiedConfigHandler
        strategy = config.data_leakage_strategy
    else:
        # It's a legacy dict
        data_leakage_config = config.get('data_leakage_prevention', {})
        strategy = data_leakage_config.get('strategy', 'Transform all data together')
    
    if '1 test/1 train split' in strategy:
        expected_dir = transformed_dir / "train_test_split"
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
    
    # Load train data
    train_parquet_files = list(train_data_dir.glob("*.parquet"))
    if not train_parquet_files:
        raise FileNotFoundError(f"No train parquet files found in: {train_data_dir}")
    
    # Load test data (may be empty for all_data_together strategy)
    test_parquet_files = list(test_data_dir.glob("*.parquet"))
    
    # Load train DataFrame
    train_parquet_file = train_parquet_files[0]
    print(f"📥 Loading train data from: {train_parquet_file}")
    train_df = spark.read.parquet(str(train_parquet_file))
    
    # Load test DataFrame if it exists
    if test_parquet_files:
        test_parquet_file = test_parquet_files[0]
        print(f"📥 Loading test data from: {test_parquet_file}")
        test_df = spark.read.parquet(str(test_parquet_file))
        # Combine train and test
        return train_df.union(test_df)
    else:
        print(f"📥 No test data found in: {test_data_dir}")
        # Return only train data (for all_data_together strategy)
        return train_df


def check_stage_reuse_robust(output_dir: Path, stage: str, config: Union['UnifiedConfigHandler', Dict[str, Any]], keys: List[str], reuse_flag: str) -> Tuple[bool, str]:
    """
    Robust check for stage reuse including _SUCCESS flag, config hash, and data files.
    Handles LOSO-specific directory structures for transformed stage.
    
    Args:
        output_dir: Base output directory
        stage: Stage name
        config: Configuration dictionary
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
    
    # Special handling for transformed stage with LOSO
    if stage == "transformed":
        return _check_transformed_stage_reuse(output_dir, config, keys)
    
    # Check if stage is complete (standard handling for other stages)
    is_complete, reason = check_stage_complete(output_dir, stage, config, keys)
    
    if is_complete:
        return True, reason
    else:
        return False, reason


def _check_transformed_stage_reuse(output_dir: Path, config: Dict[str, Any], keys: List[str]) -> Tuple[bool, str]:
    """
    Check if transformed stage can be reused, handling LOSO-specific directory structures.
    
    Args:
        output_dir: Base output directory
        config: Configuration dictionary
        keys: Config keys to check for hash matching
        
    Returns:
        Tuple of (can_reuse, reason)
    """
    transformed_dir: Path = output_dir / "transformed"
    
    # Check if transformed directory exists
    if not transformed_dir.exists():
        return False, "Transformed directory does not exist"
    
    # Check data leakage prevention strategy
    data_leakage_config = config.get('data_leakage_prevention', {})
    strategy = data_leakage_config.get('strategy', 'Transform all data together')
    use_loso = data_leakage_config.get('use_loso', False)
    
    if use_loso and "LOSO (Leave-One-Subject-Out)" in strategy:
        # LOSO strategy - check for individual fold directories
        return _check_loso_transformed_reuse(transformed_dir, config, keys)
    else:
        # Non-LOSO strategy - check for standard directories
        return _check_standard_transformed_reuse(transformed_dir, config, keys)


def _check_loso_transformed_reuse(transformed_dir: Path, config: Dict[str, Any], keys: List[str]) -> Tuple[bool, str]:
    """
    Check if LOSO transformed stage can be reused.
    
    Args:
        transformed_dir: Transformed directory path
        config: Configuration dictionary
        keys: Config keys to check for hash matching
        
    Returns:
        Tuple of (can_reuse, reason)
    """
    # Get LOSO configuration
    data_leakage_config = config.get('data_leakage_prevention', {})
    loso_folds = data_leakage_config.get('loso_folds', [])
    individual_loso = data_leakage_config.get('individual_loso', False)
    
    if not loso_folds:
        return False, "No LOSO folds found in configuration"
    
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
    
    for fold_idx, test_subject_paths in enumerate(loso_folds):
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
        return False, f"Missing LOSO fold directories or incomplete data: {', '.join(missing_folds)}"
    
    if total_parquet_files == 0:
        return False, "No parquet files found in any LOSO fold directories"
    
    # All checks passed
    fold_type = "individual" if individual_loso else "group-based"
    return True, f"LOSO transformed stage is complete ({len(loso_folds)} {fold_type} folds, {total_parquet_files} parquet files)"


def _check_standard_transformed_reuse(transformed_dir: Path, config: Dict[str, Any], keys: List[str]) -> Tuple[bool, str]:
    """
    Check if standard (non-LOSO) transformed stage can be reused.
    
    Args:
        transformed_dir: Transformed directory path
        config: Configuration dictionary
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
        current_hash: str = hash_stage_config(config, keys)
        if saved_hash != current_hash:
            return False, f"Config hash mismatch - saved: {saved_hash[:8]}..., current: {current_hash[:8]}..."
    except Exception as e:
        return False, f"Error reading config hash: {e}"
    
    # Determine expected directory based on strategy
    data_leakage_config = config.get('data_leakage_prevention', {})
    strategy = data_leakage_config.get('strategy', 'Transform all data together')
    
    if '1 test/1 train split' in strategy:
        expected_dir = transformed_dir / "train_test_split"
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


"""
Developer notes: 
This is an AI proof of concept that may be useful for loading data from a completed stage directory.
At some point it may be used but may be useful in the future when we do spark machine learning if the data is very large.
"""

# def load_stage_data_separate(spark: SparkSession, output_dir: Path, stage: str, config: Dict[str, Any] = None) -> Tuple[DataFrame, DataFrame]:
#     """
#     Load train and test data separately from a completed stage directory.
#     Handles LOSO-specific directory structures for transformed stage.
    
#     Args:
#         spark: SparkSession
#         output_dir: Base output directory
#         stage: Stage name
#         config: Configuration dictionary (required for transformed stage)
        
#     Returns:
#         Tuple of (train_df, test_df) - test_df may be None for all_data_together strategy
#     """
#     stage_dir: Path = output_dir / stage
    
#     # Special handling for transformed stage with LOSO
#     if stage == "transformed" and config is not None:
#         return _load_transformed_stage_data_separate(spark, stage_dir, config)
    
#     # For other stages, return None for test_df since they don't have train/test splits
#     train_df = load_stage_data(spark, output_dir, stage, config)
#     return train_df, None


# def _load_transformed_stage_data_separate(spark: SparkSession, transformed_dir: Path, config: Dict[str, Any]) -> Tuple[DataFrame, DataFrame]:
#     """
#     Load train and test data separately from transformed stage, handling LOSO-specific directory structures.
    
#     Args:
#         spark: SparkSession
#         transformed_dir: Transformed directory path
#         config: Configuration dictionary
        
#     Returns:
#         Tuple of (train_df, test_df) - test_df may be None for all_data_together strategy
#     """
#     # Check data leakage prevention strategy
#     data_leakage_config = config.get('data_leakage_prevention', {})
#     strategy = data_leakage_config.get('strategy', 'Transform all data together')
#     use_loso = data_leakage_config.get('use_loso', False)
    
#     if use_loso and "LOSO (Leave-One-Subject-Out)" in strategy:
#         # LOSO strategy - load from individual fold directories
#         return _load_loso_transformed_data_separate(spark, transformed_dir, config)
#     else:
#         # Non-LOSO strategy - load from standard directories
#         return _load_standard_transformed_data_separate(spark, transformed_dir, config)


# def _load_loso_transformed_data_separate(spark: SparkSession, transformed_dir: Path, config: Dict[str, Any]) -> Tuple[DataFrame, DataFrame]:
#     """
#     Load train and test data separately from LOSO transformed stage by combining all fold directories.
    
#     Args:
#         spark: SparkSession
#         transformed_dir: Transformed directory path
#         config: Configuration dictionary
        
#     Returns:
#         Tuple of (combined_train_df, combined_test_df)
#     """
#     # Get LOSO configuration
#     data_leakage_config = config.get('data_leakage_prevention', {})
#     loso_folds = data_leakage_config.get('loso_folds', [])
    
#     if not loso_folds:
#         raise ValueError("No LOSO folds found in configuration")
    
#     # Load data from each fold directory
#     all_train_dfs = []
#     all_test_dfs = []
    
#     for fold_idx, test_subject_paths in enumerate(loso_folds):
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
#             raise FileNotFoundError(f"LOSO fold directory not found: {fold_dir}")
        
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
        
#         print(f"📥 Loading LOSO fold {fold_idx + 1} train data from: {train_parquet_file}")
#         print(f"📥 Loading LOSO fold {fold_idx + 1} test data from: {test_parquet_file}")
        
#         train_df = spark.read.parquet(str(train_parquet_file))
#         test_df = spark.read.parquet(str(test_parquet_file))
        
#         all_train_dfs.append(train_df)
#         all_test_dfs.append(test_df)
    
#     # Combine all train DataFrames
#     if len(all_train_dfs) == 1:
#         combined_train_df = all_train_dfs[0]
#     else:
#         print(f"🔄 Combining {len(all_train_dfs)} LOSO fold train DataFrames...")
#         combined_train_df = all_train_dfs[0]
#         for train_df in all_train_dfs[1:]:
#             combined_train_df = combined_train_df.union(train_df)
    
#     # Combine all test DataFrames
#     if len(all_test_dfs) == 1:
#         combined_test_df = all_test_dfs[0]
#     else:
#         print(f"🔄 Combining {len(all_test_dfs)} LOSO fold test DataFrames...")
#         combined_test_df = all_test_dfs[0]
#         for test_df in all_test_dfs[1:]:
#             combined_test_df = combined_test_df.union(test_df)
    
#     print(f"✅ Combined {len(loso_folds)} LOSO folds into separate train and test DataFrames")
#     return combined_train_df, combined_test_df


# def _load_standard_transformed_data_separate(spark: SparkSession, transformed_dir: Path, config: Dict[str, Any]) -> Tuple[DataFrame, DataFrame]:
#     """
#     Load train and test data separately from standard (non-LOSO) transformed stage.
    
#     Args:
#         spark: SparkSession
#         transformed_dir: Transformed directory path
#         config: Configuration dictionary
        
#     Returns:
#         Tuple of (train_df, test_df) - test_df may be None for all_data_together strategy
#     """
#     # Determine expected directory based on strategy
#     data_leakage_config = config.get('data_leakage_prevention', {})
#     strategy = data_leakage_config.get('strategy', 'Transform all data together')
    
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
