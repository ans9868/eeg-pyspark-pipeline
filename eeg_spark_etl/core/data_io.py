from typing import Any, Dict, List
from pyspark.sql import DataFrame, SparkSession
import os
import hashlib
import json
from pathlib import Path


def check_mounted_data(config: Dict[str, Any], verbose: bool = True) -> bool:
    """Check that all data paths specified in the config are accessible."""
    if verbose:
        print("🔍 Checking mounted data accessibility...")
    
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
    reuse_expanded: str = config["data_input"]["reuse_expanded"]
    save_expanded: str = config["data_input"]["save_expanded"]
    output_dir: str = config["project"]["output_dir"]
    
    if verbose:
        print("🔍 Checking raw data availability...")
        print(f"   Reuse Expanded: {reuse_expanded}")
        print(f"   Save Expanded: {save_expanded}")
        print(f"   Output Directory: {output_dir}")
        print("   ⚠️  Raw data check not implemented yet")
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
    (stage_dir / ".config_hash.txt").write_text(hash_val)
    print(f"💾 Saved config hash for {stage}: {hash_val[:8]}...")


def check_stage_reuse(output_dir: Path, stage: str, config: Dict[str, Any], keys: List[str], reuse_flag: str) -> bool:
    """
    Check if we can reuse existing output for a stage.
    Returns True if reuse is safe, False if we need to regenerate.
    """
    if reuse_flag != "Yes":
        return False
    
    if not config_matches(output_dir, stage, config, keys):
        print(f"⚠️  Config mismatch detected in {stage}. Re-generating...")
        print(f"   Relevant keys: {keys}")
        return False
    
    print(f"✅ Config matches for {stage}, reusing existing output")
    return True
