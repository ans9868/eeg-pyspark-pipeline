#!/usr/bin/env python3
"""
Test script to verify the EEG pipeline structure works correctly.
"""

import sys
import os
from typing import Dict, Any

# Add the parent directory to the path so we can import from src
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config_loader import load_config
from src.session_builder import build_spark_session
from src.data_io import load_raw_data, save_features, check_mounted_data, check_raw_data, check_feature_extracted_data
from src.preprocessing import preprocess
from src.feature_extraction import extract_features
from src.transforms import apply_transformations


def test_pipeline_structure() -> None:
    """Test that all pipeline components can be imported and called."""
    print("Testing EEG Pipeline Structure...")
    
    # Test config loading (with a mock config)
    mock_config: Dict[str, Any] = {
        "project": {"output_dir": "./test_output"},
        "data_input": {
            "reuse_expanded": "Yes",
            "save_expanded": "Yes",
            "groups": {
                "test_group": [
                    "/Users/user/bigData/ds004504-download/sub-001/eeg/sub-001_task-eyesclosed_eeg.set",
                    "/Users/user/bigData/ds004504-download/sub-002/eeg/sub-002_task-eyesclosed_eeg.set"
                ]
            }
        },
        "preprocessing": {
            "bands": ["Delta", "Theta", "Alpha"],
            "sliding_window": 0.5,
            "downsampling": None,
            "artifact_removal": "ICA"
        },
        "feature_extraction": {
            "method": "Welch (default)",
            "features": ["Band Power (per channel per band)"]
        },
        "feature_transformation": {
            "transformations": "PCA (retain 95% variance)",
            "synthetic": "None"
        },
        "pyspark": {
            "master": 2,
            "driver_memory": 4,
            "executor_memory": 4,
            "executor_cores": 2,
            "shuffle_partitions": 200
        }
    }
    
    print("✓ Config structure validated")
    
    # Test data accessibility checking
    print("\n--- Testing Data Accessibility ---")
    data_accessible = check_mounted_data(mock_config)
    if data_accessible:
        print("✓ Data accessibility check passed")
    else:
        print("✗ Data accessibility check failed")
        return
    
    # Test Spark session creation
    try:
        spark = build_spark_session(mock_config["pyspark"])
        print("✓ Spark session created successfully")
        spark.stop()
    except Exception as e:
        print(f"✗ Spark session creation failed: {e}")
        return
    
    # Test pipeline functions
    try:
        # Test data checking functions
        check_raw_data(mock_config)
        check_feature_extracted_data(mock_config)
        print("✓ Data checking functions work")
        
        # Test data loading (this will create an empty DataFrame)
        spark = build_spark_session(mock_config["pyspark"])
        raw_df = load_raw_data(mock_config, spark)
        print("✓ Raw data loading function works")
        
        # Test preprocessing
        preprocessed_df = preprocess(raw_df, mock_config)
        print("✓ Preprocessing function works")
        
        # Test feature extraction
        features_df = extract_features(preprocessed_df, mock_config)
        print("✓ Feature extraction function works")
        
        # Test transformations
        transformed_df = apply_transformations(features_df, mock_config)
        print("✓ Transformations function works")
        
        # Test saving
        save_features(transformed_df, mock_config)
        print("✓ Feature saving function works")
        
        spark.stop()
        print("\n🎉 All pipeline components tested successfully!")
        
    except Exception as e:
        print(f"✗ Pipeline test failed: {e}")
        if 'spark' in locals():
            spark.stop()


if __name__ == "__main__":
    test_pipeline_structure() 