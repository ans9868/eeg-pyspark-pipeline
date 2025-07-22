from typing import Any, Dict, List
from pyspark.sql import DataFrame, SparkSession
import os


def check_mounted_data(config: Dict[str, Any]) -> bool:
    """Check that all data paths specified in the config are accessible."""
    print("Checking mounted data accessibility...")
    
    if "data_input" not in config or "groups" not in config["data_input"]:
        print("✗ No data_input.groups found in config")
        return False
    
    groups = config["data_input"]["groups"]
    all_paths: List[str] = []
    
    # Collect all file paths from all groups
    for group_name, file_paths in groups.items():
        if isinstance(file_paths, list):
            all_paths.extend(file_paths)
        else:
            print(f"✗ Group {group_name} does not contain a list of file paths")
            return False
    
    if not all_paths:
        print("✗ No file paths found in any groups")
        return False
    
    print(f"Found {len(all_paths)} file paths to check")
    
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
                print(f"✓ {file_path} -> {real_path}")
            else:
                inaccessible_paths.append(file_path)
                print(f"✗ {file_path} -> {real_path} (not accessible)")
                
        except (OSError, ValueError) as e:
            inaccessible_paths.append(file_path)
            print(f"✗ {file_path} (error: {e})")
    
    # Summary
    print(f"\nData accessibility summary:")
    print(f"  Total paths: {len(all_paths)}")
    print(f"  Accessible: {accessible_count}")
    print(f"  Inaccessible: {len(inaccessible_paths)}")
    
    if inaccessible_paths:
        print(f"\nInaccessible paths:")
        for path in inaccessible_paths:
            print(f"  - {path}")
        return False
    
    print("✓ All data paths are accessible!")
    return True


def check_raw_data(config: Dict[str, Any]) -> bool:
    reuse_expanded = config["data_input"]["reuse_expanded"]
    save_expanded = config["data_input"]["save_expanded"]
    output_dir = config["project"]["output_dir"]
    print(
        f"check_raw_data: reuse_expanded {reuse_expanded}, save_expanded {save_expanded}, output_dir {output_dir}"
    )
    return False


def check_feature_extracted_data(config: Dict[str, Any]) -> bool:
    output_dir = config["project"]["output_dir"]
    print(f"check_feature_extracted_data: output_dir {output_dir}")
    return False


def load_raw_data(config: Dict[str, Any], spark: SparkSession) -> DataFrame:
    print("Loading raw data...")
    # Placeholder implementation - would load actual EEG data
    return spark.createDataFrame([], "string")


def save_features(df: DataFrame, config: Dict[str, Any]) -> None:
    output_dir = config["project"]["output_dir"]
    print(f"Saving features to {output_dir}")
    # Placeholder implementation - would save actual data
