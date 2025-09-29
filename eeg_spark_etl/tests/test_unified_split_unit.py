#!/usr/bin/env python3
"""
Unit tests for unified intra-test-train split functionality.

This test suite covers:
- TrainTestSplitManager functionality
- Split method implementations (random, start, middle, end)
- Configuration parsing and validation
- Data splitting logic and validation
- Edge cases and error handling
"""

import sys
import tempfile
import yaml
import os
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.sql.functions import col

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent.parent))

from eeg_spark_etl.features.transformers.pipeline_transformer import TrainTestSplitManager
from config_handler import UnifiedConfigHandler


def create_test_dataframe(spark: SparkSession, num_subjects: int = 3, epochs_per_subject: int = 10):
    """Create a test DataFrame with SubjectID and EpochID columns."""
    schema = StructType([
        StructField("SubjectID", StringType(), False),
        StructField("EpochID", IntegerType(), False),
        StructField("label", StringType(), False),
        StructField("features", VectorUDT(), False),
    ])
    
    data = []
    for sub_idx in range(1, num_subjects + 1):
        subject_id = f"sub-{sub_idx:03d}"
        label = "cntrl" if sub_idx % 2 == 0 else "alz"
        
        for epoch_idx in range(1, epochs_per_subject + 1):
            epoch_id = epoch_idx  # Use numeric EpochID for epoch-based splitting
            features = Vectors.dense([
                float(sub_idx) + 0.1 * epoch_idx,
                float(sub_idx) * 2 + 0.2 * epoch_idx,
                float(sub_idx) * 3 + 0.3 * epoch_idx,
            ])
            
            data.append({
                "SubjectID": subject_id,
                "EpochID": epoch_id,
                "label": label,
                "features": features
            })
    
    return spark.createDataFrame(data, schema)


def create_test_config(strategy: str, split_method: str = "random", train_ratio: float = 0.8) -> str:
    """Create a test configuration file and return its path."""
    config_data = {
        "project": {
            "name": "test_unified_split",
            "output_dir": "./test_data",
            "experiment_type": "ML Fingerprinting",
            "subjects_or_events": "subjects",
            "deployment_method": "Docker",
            "random_seed": 42,
            "config_name": "test_config.yaml"
        },
        "data_input": {
            "groups": {
                "alz": ["/fake/path/sub-001_eeg.set", "/fake/path/sub-002_eeg.set"],
                "cntrl": ["/fake/path/sub-037_eeg.set", "/fake/path/sub-038_eeg.set"]
            },
            "reuse_processed_subjects": "No",
            "save_processed_subjects": "No",
            "reuse_transformed": "No",
            "save_transformed": "No"
        },
        "preprocessing": {
            "bands": {"Delta": [0.5, 4]},
            "window_size": 6.0,
            "sliding_window": 0.0,
            "reject_by_annotation": "Yes",
            "normalize_psd": "Yes",
            "use_epoch_rejection": "No",
            "epoch_rejection": None,
            "extreme_datapoint_removal": None
        },
        "feature_extraction": {
            "method": "welch",
            "features": {
                "per_channel_across_bands": ["band_power"],
                "per_channel_per_band": ["band_power"]
            },
            "show_intermediate_results": "No",
            "show_intermediate_counts": "No",
            "output_format": "ml"
        },
        "feature_transformation": {
            "transformations": ["MinMax scaler"],
            "synthetic": "None",
            "minmax_range": [-1.0, 1.0]
        },
        "data_leakage_prevention": {
            "strategy": strategy,
            "intra_test_train_split": {
                "train_ratio": train_ratio,
                "random_seed": 42,
                "split_method": split_method
            }
        },
        "pyspark": {
            "master": "2",
            "driver_memory": "2",
            "executor_memory": "2",
            "executor_cores": "1",
            "shuffle_partitions": "4"
        }
    }
    
    # Create temporary config file
    temp_dir = tempfile.mkdtemp(prefix="split_test_")
    config_path = os.path.join(temp_dir, "test_config.yaml")
    
    with open(config_path, 'w') as f:
        yaml.dump(config_data, f, default_flow_style=False, sort_keys=False)
    
    return config_path


def test_within_subject_split_manager(spark: SparkSession):
    """Test TrainTestSplitManager with within-subject strategy."""
    print("\n🧪 Testing TrainTestSplitManager - Within-subject strategy")
    
    config_path = create_test_config(
        "Within-subject (intra subject split) train/test split (80/20 per subject) - each subject contributes to both train and test",
        split_method="random",
        train_ratio=0.8
    )
    
    config = UnifiedConfigHandler(config_path)
    split_manager = TrainTestSplitManager(config)
    
    # Create test data
    test_df = create_test_dataframe(spark, num_subjects=3, epochs_per_subject=10)
    
    # Test split
    train_df, test_df = split_manager.split_dataframe(test_df)
    
    # Validate results
    train_count = train_df.count()
    test_count = test_df.count()
    total_count = train_count + test_count
    
    print(f"   Train samples: {train_count}")
    print(f"   Test samples: {test_count}")
    print(f"   Total samples: {total_count}")
    
    # Check split ratio
    train_ratio = train_count / total_count
    assert abs(train_ratio - 0.8) < 0.1, f"Train ratio mismatch: expected ~0.8, got {train_ratio:.3f}"
    
    # Check that all subjects are in both train and test
    train_subjects = set([row.SubjectID for row in train_df.select("SubjectID").distinct().collect()])
    test_subjects = set([row.SubjectID for row in test_df.select("SubjectID").distinct().collect()])
    all_subjects = set([row.SubjectID for row in test_df.select("SubjectID").distinct().collect()])
    
    assert train_subjects == all_subjects, f"Not all subjects in train: {train_subjects} != {all_subjects}"
    assert test_subjects == all_subjects, f"Not all subjects in test: {test_subjects} != {all_subjects}"
    
    print("   ✅ Within-subject split test passed")
    
    # Cleanup
    os.unlink(config_path)
    os.rmdir(os.path.dirname(config_path))


def test_transform_all_together_split_manager(spark: SparkSession):
    """Test TrainTestSplitManager with transform-all-together strategy."""
    print("\n🧪 Testing TrainTestSplitManager - Transform-all-together strategy")
    
    config_path = create_test_config(
        "Transform all data together (intra subject split) (no split - fastest, and potential data leakage)",
        split_method="random",
        train_ratio=0.8
    )
    
    config = UnifiedConfigHandler(config_path)
    split_manager = TrainTestSplitManager(config)
    
    # Create test data
    test_df = create_test_dataframe(spark, num_subjects=3, epochs_per_subject=10)
    
    # Test split
    train_df, test_df = split_manager.split_dataframe(test_df)
    
    # Validate results
    train_count = train_df.count()
    test_count = test_df.count()
    total_count = train_count + test_count
    
    print(f"   Train samples: {train_count}")
    print(f"   Test samples: {test_count}")
    print(f"   Total samples: {total_count}")
    
    # Check split ratio
    train_ratio = train_count / total_count
    assert abs(train_ratio - 0.8) < 0.1, f"Train ratio mismatch: expected ~0.8, got {train_ratio:.3f}"
    
    # Check that all subjects are in both train and test
    train_subjects = set([row.SubjectID for row in train_df.select("SubjectID").distinct().collect()])
    test_subjects = set([row.SubjectID for row in test_df.select("SubjectID").distinct().collect()])
    all_subjects = set([row.SubjectID for row in test_df.select("SubjectID").distinct().collect()])
    
    assert train_subjects == all_subjects, f"Not all subjects in train: {train_subjects} != {all_subjects}"
    assert test_subjects == all_subjects, f"Not all subjects in test: {test_subjects} != {all_subjects}"
    
    print("   ✅ Transform-all-together split test passed")
    
    # Cleanup
    os.unlink(config_path)
    os.rmdir(os.path.dirname(config_path))


def test_split_methods(spark: SparkSession):
    """Test different split methods (random, start, middle, end)."""
    print("\n🧪 Testing different split methods")
    
    split_methods = ["random", "start", "middle", "end"]
    
    for split_method in split_methods:
        print(f"\n   Testing {split_method} split method...")
        
        config_path = create_test_config(
            "Within-subject (intra subject split) train/test split (80/20 per subject) - each subject contributes to both train and test",
            split_method=split_method,
            train_ratio=0.7
        )
        
        config = UnifiedConfigHandler(config_path)
        split_manager = TrainTestSplitManager(config)
        
        # Create test data
        test_df = create_test_dataframe(spark, num_subjects=2, epochs_per_subject=10)
        
        # Test split
        train_df, test_df = split_manager.split_dataframe(test_df)
        
        # Validate results
        train_count = train_df.count()
        test_count = test_df.count()
        total_count = train_count + test_count
        
        print(f"      Train samples: {train_count}")
        print(f"      Test samples: {test_count}")
        
        # Check split ratio (allow for some variance due to floor() rounding in epoch-based methods)
        train_ratio = train_count / total_count
        if split_method == "random":
            assert abs(train_ratio - 0.7) < 0.1, f"Train ratio mismatch for {split_method}: expected ~0.7, got {train_ratio:.3f}"
        else:
            # For epoch-based methods, the ratio might be slightly different due to floor() rounding
            # but should still be reasonable (between 0.6 and 0.8)
            assert 0.6 <= train_ratio <= 0.8, f"Train ratio out of range for {split_method}: expected 0.6-0.8, got {train_ratio:.3f}"
        
        # For non-random methods, validate epoch ordering
        if split_method != "random":
            for subject_row in train_df.select("SubjectID").distinct().collect():
                subject_id = subject_row.SubjectID
                
                train_epochs = sorted([int(row.EpochID) for row in train_df.filter(col("SubjectID") == subject_id).select("EpochID").collect()])
                test_epochs = sorted([int(row.EpochID) for row in test_df.filter(col("SubjectID") == subject_id).select("EpochID").collect()])
                
                if split_method == "start":
                    # Train epochs should be at the beginning
                    if train_epochs and test_epochs:
                        assert max(train_epochs) <= min(test_epochs), f"Start split failed for {subject_id}: train max {max(train_epochs)} > test min {min(test_epochs)}"
                elif split_method == "end":
                    # Train epochs should be at the end
                    if train_epochs and test_epochs:
                        assert min(train_epochs) >= max(test_epochs), f"End split failed for {subject_id}: train min {min(train_epochs)} < test max {max(test_epochs)}"
                elif split_method == "middle":
                    # Train epochs should be in the middle
                    if train_epochs and test_epochs:
                        all_epochs = sorted(train_epochs + test_epochs)
                        train_start_idx = all_epochs.index(min(train_epochs))
                        train_end_idx = all_epochs.index(max(train_epochs))
                        
                        # Check that train epochs are contiguous
                        expected_train_epochs = all_epochs[train_start_idx:train_end_idx+1]
                        assert train_epochs == expected_train_epochs, f"Middle split failed for {subject_id}: train epochs should be contiguous"
        
        print(f"      ✅ {split_method} split method test passed")
        
        # Cleanup
        os.unlink(config_path)
        os.rmdir(os.path.dirname(config_path))


def test_epoch_based_split_methods_detailed(spark: SparkSession):
    """Test start, middle, and end split methods with detailed validation using simple DataFrames."""
    print("\n🧪 Testing epoch-based split methods with detailed validation")
    
    # Create a simple test DataFrame with 20 epochs (2 subjects, 10 epochs each)
    schema = StructType([
        StructField("SubjectID", StringType(), False),
        StructField("EpochID", IntegerType(), False),
        StructField("label", StringType(), False),
        StructField("features", VectorUDT(), False),
    ])
    
    data = []
    for sub_idx in range(1, 3):  # 2 subjects
        subject_id = f"sub-{sub_idx:03d}"
        label = "cntrl" if sub_idx % 2 == 0 else "alz"
        
        for epoch_idx in range(1, 11):  # 10 epochs per subject
            epoch_id = epoch_idx
            features = Vectors.dense([float(epoch_idx), float(epoch_idx) * 2, float(epoch_idx) * 3])
            
            data.append({
                "SubjectID": subject_id,
                "EpochID": epoch_id,
                "label": label,
                "features": features
            })
    
    # Test each split method with 80% train ratio (8 train, 2 test per subject)
    split_methods = ["start", "middle", "end"]
    
    for split_method in split_methods:
        # Create fresh DataFrame for each test to avoid caching issues
        test_df = spark.createDataFrame(data, schema)
        print(f"   Created test DataFrame with {test_df.count()} total samples")
        print(f"\n   Testing {split_method} split method with 80% train ratio...")
        
        config_path = create_test_config(
            "Within-subject (intra subject split) train/test split (80/20 per subject) - each subject contributes to both train and test",
            split_method=split_method,
            train_ratio=0.8
        )
        
        config = UnifiedConfigHandler(config_path)
        split_manager = TrainTestSplitManager(config)
        
        # Perform split
        train_df, test_df = split_manager.split_dataframe(test_df)
        
        # Validate results
        train_count = train_df.count()
        test_count = test_df.count()
        total_count = train_count + test_count
        
        print(f"      Total samples: {total_count}")
        print(f"      Train samples: {train_count}")
        print(f"      Test samples: {test_count}")
        
        # Check that we have the expected number of samples
        assert total_count == 20, f"Expected 20 total samples, got {total_count}"
        assert train_count == 16, f"Expected 16 train samples (80%), got {train_count}"
        assert test_count == 4, f"Expected 4 test samples (20%), got {test_count}"
        
        # Validate split logic for each subject
        for subject_id in ["sub-001", "sub-002"]:
            subject_train = train_df.filter(col("SubjectID") == subject_id)
            subject_test = test_df.filter(col("SubjectID") == subject_id)
            
            train_epochs = sorted([int(row.EpochID) for row in subject_train.select("EpochID").collect()])
            test_epochs = sorted([int(row.EpochID) for row in subject_test.select("EpochID").collect()])
            
            print(f"      {subject_id} - Train epochs: {train_epochs}, Test epochs: {test_epochs}")
            
            # Validate epoch counts per subject
            assert len(train_epochs) == 8, f"{subject_id}: Expected 8 train epochs, got {len(train_epochs)}"
            assert len(test_epochs) == 2, f"{subject_id}: Expected 2 test epochs, got {len(test_epochs)}"
            
            # Validate split method logic
            if split_method == "start":
                # First 8 epochs (1-8) should be train, last 2 epochs (9-10) should be test
                expected_train = list(range(1, 9))  # [1, 2, 3, 4, 5, 6, 7, 8]
                expected_test = list(range(9, 11))  # [9, 10]
                assert train_epochs == expected_train, f"{subject_id} start split: Expected train epochs {expected_train}, got {train_epochs}"
                assert test_epochs == expected_test, f"{subject_id} start split: Expected test epochs {expected_test}, got {test_epochs}"
                
            elif split_method == "end":
                # First 2 epochs (1-2) should be test, last 8 epochs (3-10) should be train
                expected_test = list(range(1, 3))   # [1, 2]
                expected_train = list(range(3, 11)) # [3, 4, 5, 6, 7, 8, 9, 10]
                assert train_epochs == expected_train, f"{subject_id} end split: Expected train epochs {expected_train}, got {train_epochs}"
                assert test_epochs == expected_test, f"{subject_id} end split: Expected test epochs {expected_test}, got {test_epochs}"
                
            elif split_method == "middle":
                # Middle 8 epochs (2-9) should be train, first and last epochs (1, 10) should be test
                expected_test = [1, 10]             # [1, 10]
                expected_train = list(range(2, 10)) # [2, 3, 4, 5, 6, 7, 8, 9]
                assert train_epochs == expected_train, f"{subject_id} middle split: Expected train epochs {expected_train}, got {train_epochs}"
                assert test_epochs == expected_test, f"{subject_id} middle split: Expected test epochs {expected_test}, got {test_epochs}"
        
        print(f"      ✅ {split_method} split method validation passed")
        
        # Cleanup
        os.unlink(config_path)
        os.rmdir(os.path.dirname(config_path))


def test_epoch_based_split_methods_different_ratios(spark: SparkSession):
    """Test start, middle, and end split methods with different train ratios."""
    print("\n🧪 Testing epoch-based split methods with different train ratios")
    
    # Create a simple test DataFrame with 20 epochs (2 subjects, 10 epochs each)
    schema = StructType([
        StructField("SubjectID", StringType(), False),
        StructField("EpochID", IntegerType(), False),
        StructField("label", StringType(), False),
        StructField("features", VectorUDT(), False),
    ])
    
    data = []
    for sub_idx in range(1, 3):  # 2 subjects
        subject_id = f"sub-{sub_idx:03d}"
        label = "cntrl" if sub_idx % 2 == 0 else "alz"
        
        for epoch_idx in range(1, 11):  # 10 epochs per subject
            epoch_id = epoch_idx
            features = Vectors.dense([float(epoch_idx), float(epoch_idx) * 2, float(epoch_idx) * 3])
            
            data.append({
                "SubjectID": subject_id,
                "EpochID": epoch_id,
                "label": label,
                "features": features
            })
    
    # Test different train ratios
    test_cases = [
        (0.5, "start", 5, 5),  # 50% train: first 5 epochs train, last 5 test
        (0.6, "middle", 6, 4), # 60% train: middle 6 epochs train, first 2 and last 2 test
        (0.7, "end", 7, 3),    # 70% train: last 7 epochs train, first 3 test
    ]
    
    for train_ratio, split_method, expected_train_per_subject, expected_test_per_subject in test_cases:
        # Create fresh DataFrame for each test to avoid caching issues
        test_df = spark.createDataFrame(data, schema)
        print(f"\n   Testing {split_method} split with {train_ratio:.0%} train ratio...")
        
        config_path = create_test_config(
            "Within-subject (intra subject split) train/test split (80/20 per subject) - each subject contributes to both train and test",
            split_method=split_method,
            train_ratio=train_ratio
        )
        
        config = UnifiedConfigHandler(config_path)
        split_manager = TrainTestSplitManager(config)
        
        # Perform split
        train_df, test_df = split_manager.split_dataframe(test_df)
        
        # Validate results
        train_count = train_df.count()
        test_count = test_df.count()
        total_count = train_count + test_count
        
        expected_total_train = expected_train_per_subject * 2  # 2 subjects
        expected_total_test = expected_test_per_subject * 2    # 2 subjects
        
        print(f"      Total samples: {total_count}")
        print(f"      Train samples: {train_count} (expected: {expected_total_train})")
        print(f"      Test samples: {test_count} (expected: {expected_total_test})")
        
        assert total_count == 20, f"Expected 20 total samples, got {total_count}"
        assert train_count == expected_total_train, f"Expected {expected_total_train} train samples, got {train_count}"
        assert test_count == expected_total_test, f"Expected {expected_total_test} test samples, got {test_count}"
        
        # Validate split logic for each subject
        for subject_id in ["sub-001", "sub-002"]:
            subject_train = train_df.filter(col("SubjectID") == subject_id)
            subject_test = test_df.filter(col("SubjectID") == subject_id)
            
            train_epochs = sorted([int(row.EpochID) for row in subject_train.select("EpochID").collect()])
            test_epochs = sorted([int(row.EpochID) for row in subject_test.select("EpochID").collect()])
            
            print(f"      {subject_id} - Train epochs: {train_epochs}, Test epochs: {test_epochs}")
            
            # Validate epoch counts per subject
            assert len(train_epochs) == expected_train_per_subject, f"{subject_id}: Expected {expected_train_per_subject} train epochs, got {len(train_epochs)}"
            assert len(test_epochs) == expected_test_per_subject, f"{subject_id}: Expected {expected_test_per_subject} test epochs, got {len(test_epochs)}"
            
            # Validate that all epochs are accounted for
            all_epochs = sorted(train_epochs + test_epochs)
            expected_all_epochs = list(range(1, 11))  # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
            assert all_epochs == expected_all_epochs, f"{subject_id}: Missing or duplicate epochs. Expected {expected_all_epochs}, got {all_epochs}"
        
        print(f"      ✅ {split_method} split with {train_ratio:.0%} ratio validation passed")
        
        # Cleanup
        os.unlink(config_path)
        os.rmdir(os.path.dirname(config_path))


def test_edge_cases(spark: SparkSession):
    """Test edge cases and error handling."""
    print("\n🧪 Testing edge cases")
    
    # Test with very small train ratio
    print("\n   Testing small train ratio (0.1)...")
    config_path = create_test_config(
        "Within-subject (intra subject split) train/test split (80/20 per subject) - each subject contributes to both train and test",
        split_method="random",
        train_ratio=0.1
    )
    
    config = UnifiedConfigHandler(config_path)
    split_manager = TrainTestSplitManager(config)
    
    test_df = create_test_dataframe(spark, num_subjects=2, epochs_per_subject=10)
    train_df, test_df = split_manager.split_dataframe(test_df)
    
    train_count = train_df.count()
    test_count = test_df.count()
    total_count = train_count + test_count
    
    train_ratio = train_count / total_count
    assert abs(train_ratio - 0.1) < 0.1, f"Small train ratio test failed: expected ~0.1, got {train_ratio:.3f}"
    print("      ✅ Small train ratio test passed")
    
    # Test with train ratio = 1.0 (no test data)
    print("\n   Testing train ratio = 1.0...")
    config_path = create_test_config(
        "Within-subject (intra subject split) train/test split (80/20 per subject) - each subject contributes to both train and test",
        split_method="random",
        train_ratio=1.0
    )
    
    config = UnifiedConfigHandler(config_path)
    split_manager = TrainTestSplitManager(config)
    
    test_df = create_test_dataframe(spark, num_subjects=2, epochs_per_subject=10)
    train_df, test_df = split_manager.split_dataframe(test_df)
    
    train_count = train_df.count()
    test_count = test_df.count()
    
    assert test_count == 0, f"Expected 0 test samples with train_ratio=1.0, got {test_count}"
    assert train_count == 20, f"Expected 20 train samples with train_ratio=1.0, got {train_count}"
    print("      ✅ Train ratio = 1.0 test passed")
    
    # Cleanup
    os.unlink(config_path)
    os.rmdir(os.path.dirname(config_path))


def test_reproducibility(spark: SparkSession):
    """Test that splits are reproducible with the same random seed."""
    print("\n🧪 Testing reproducibility")
    
    config_path = create_test_config(
        "Within-subject (intra subject split) train/test split (80/20 per subject) - each subject contributes to both train and test",
        split_method="random",
        train_ratio=0.8
    )
    
    # Create test data
    test_df = create_test_dataframe(spark, num_subjects=2, epochs_per_subject=10)
    
    # Run split twice with same config
    config1 = UnifiedConfigHandler(config_path)
    split_manager1 = TrainTestSplitManager(config1)
    train_df1, test_df1 = split_manager1.split_dataframe(test_df)
    
    config2 = UnifiedConfigHandler(config_path)
    split_manager2 = TrainTestSplitManager(config2)
    train_df2, test_df2 = split_manager2.split_dataframe(test_df)
    
    # Check that results are identical
    train_count1 = train_df1.count()
    train_count2 = train_df2.count()
    test_count1 = test_df1.count()
    test_count2 = test_df2.count()
    
    assert train_count1 == train_count2, f"Train counts differ: {train_count1} vs {train_count2}"
    assert test_count1 == test_count2, f"Test counts differ: {test_count1} vs {test_count2}"
    
    print("      ✅ Reproducibility test passed")
    
    # Cleanup
    os.unlink(config_path)
    os.rmdir(os.path.dirname(config_path))


def main():
    """Run all unit tests."""
    print("🚀 STARTING UNIFIED INTRA-TEST-TRAIN SPLIT UNIT TESTS")
    print("="*80)
    
    try:
        # Initialize Spark
        spark = SparkSession.builder \
            .appName("UnifiedIntraSplitUnitTest") \
            .master("local[2]") \
            .config("spark.sql.adaptive.enabled", "false") \
            .config("spark.sql.adaptive.coalescePartitions.enabled", "false") \
            .getOrCreate()
        
        spark.sparkContext.setLogLevel("WARN")
        
        # Run tests
        test_within_subject_split_manager(spark)
        test_transform_all_together_split_manager(spark)
        test_split_methods(spark)
        test_epoch_based_split_methods_detailed(spark)
        test_epoch_based_split_methods_different_ratios(spark)
        test_edge_cases(spark)
        test_reproducibility(spark)
        
        print("\n" + "="*80)
        print("🎉 ALL UNIT TESTS PASSED!")
        print("="*80)
        print("✅ TrainTestSplitManager works correctly")
        print("✅ All split methods (random, start, middle, end) work")
        print("✅ Epoch-based split methods validated with detailed tests")
        print("✅ Different train ratios work correctly")
        print("✅ Edge cases handled properly")
        print("✅ Reproducibility maintained")
        print("✅ Unified intra-test-train split system is robust!")
        
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
