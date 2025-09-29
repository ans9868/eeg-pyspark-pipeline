#!/usr/bin/env python3
"""
Test script to verify DummyTransformer split functionality.
Tests both "transform all data together" and "train/test split" scenarios.
"""

import sys
import tempfile
import yaml
import os
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType
from pyspark.ml.linalg import Vectors, VectorUDT

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent.parent))

from eeg_spark_etl.features.transformers.pipeline_transformer import FeaturePipeline, TrainTestSplitManager
from eeg_spark_etl.features.transformers.dummy_transformer import DummyTransformer
from config_handler import UnifiedConfigHandler


def create_test_data(spark: SparkSession):
    """Create test DataFrame with sample EEG features."""
    # Create schema with DenseVector features
    schema = StructType([
        StructField("SubjectID", StringType(), False),
        StructField("EpochID", IntegerType(), False),
        StructField("label", StringType(), False),
        StructField("features", VectorUDT(), False),
    ])
    
    # Create test data with 4 subjects (2 train, 2 test)
    data = [
        # Train subjects (will get +1 applied)
        ("sub-001", "epoch-1", "control", Vectors.dense([1.0, 2.0, 3.0])),
        ("sub-001", "epoch-2", "control", Vectors.dense([1.1, 2.1, 3.1])),
        ("sub-002", "epoch-1", "control", Vectors.dense([2.0, 3.0, 4.0])),
        ("sub-002", "epoch-2", "control", Vectors.dense([2.1, 3.1, 4.1])),
        
        # Test subjects (should remain unchanged)
        ("sub-003", "epoch-1", "patient", Vectors.dense([3.0, 4.0, 5.0])),
        ("sub-003", "epoch-2", "patient", Vectors.dense([3.1, 4.1, 5.1])),
        ("sub-004", "epoch-1", "patient", Vectors.dense([4.0, 5.0, 6.0])),
        ("sub-004", "epoch-2", "patient", Vectors.dense([4.1, 5.1, 6.1])),
    ]
    
    return spark.createDataFrame(data, schema)


def test_transform_all_data_together():
    """Test DummyTransformer when all data is transformed together (no split)."""
    print("🧪 Testing DummyTransformer - Transform all data together...")
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("DummySplitTest") \
        .master("local[2]") \
        .getOrCreate()
    
    try:
        # Create test data
        df = create_test_data(spark)
        print(f"📊 Test data: {df.count()} rows, {len(df.columns)} columns")
        
        # Config for "transform all data together"
        config = {
            "test": True,
            "data_input": {
                "groups": {
                    "control": [
                        "/path/to/sub-001/eeg/data.set",
                        "/path/to/sub-002/eeg/data.set"
                    ],
                    "patient": [
                        "/path/to/sub-003/eeg/data.set",
                        "/path/to/sub-004/eeg/data.set"
                    ]
                }
            },
            "feature_extraction": {
                "output_format": "ml"
            },
            "data_leakage_prevention": {
                "strategy": "Transform all data together (intra subject split) (no split - fastest, and potential data leakage)"
            },
            "feature_transformation": {
                "transformations": "Dummy (+1)",
                "synthetic": "None"
            }
        }
        
        # Create temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            yaml.dump(config, temp_file, default_flow_style=False)
            temp_config_path = temp_file.name
        
        config_handler = UnifiedConfigHandler(temp_config_path)
        
        # Create pipeline
        pipeline = FeaturePipeline(config_handler)
        
        # Test fit_transform
        train_df, test_df = pipeline.fit_transform(df)
        
        print(f"📊 Train data: {train_df.count()} rows")
        print(f"📊 Test data: {test_df.count()} rows")
        
        # When "transform all data together", all subjects should be in train
        # and all should have +1 applied
        assert train_df.count() == df.count(), "All data should be in train set"
        assert test_df.count() == df.count(), "Test set should be same as train set (no split)"
        
        # Verify that ALL subjects have +1 applied
        print("🔍 Verifying all subjects have +1 applied...")
        
        # Check each subject
        subjects_to_check = ["sub-001", "sub-002", "sub-003", "sub-004"]
        original_values = {
            "sub-001": [1.0, 2.0, 3.0],
            "sub-002": [2.0, 3.0, 4.0],
            "sub-003": [3.0, 4.0, 5.0],
            "sub-004": [4.0, 5.0, 6.0]
        }
        
        for subject_id in subjects_to_check:
            # Get first epoch for this subject
            subject_data = train_df.filter(f"SubjectID = '{subject_id}'").first()
            if subject_data:
                actual_values = subject_data.features.toArray()
                expected_values = [v + 1.0 for v in original_values[subject_id]]
                
                print(f"📊 Subject {subject_id}: expected {expected_values}, got {actual_values}")
                
                # Verify all features have +1
                for i, (expected, actual) in enumerate(zip(expected_values, actual_values)):
                    assert abs(expected - actual) < 0.001, \
                        f"Subject {subject_id} feature {i+1}: expected {expected}, got {actual}"
        
        print("✅ All subjects correctly have +1 applied when transforming all data together")
        
        # Clean up temporary file
        os.unlink(temp_config_path)
        
    finally:
        spark.stop()


def test_train_test_split():
    """Test DummyTransformer with proper train/test split."""
    print("\n🧪 Testing DummyTransformer - Train/test split...")
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("DummySplitTest") \
        .master("local[2]") \
        .getOrCreate()
    
    try:
        # Create test data
        df = create_test_data(spark)
        print(f"📊 Test data: {df.count()} rows, {len(df.columns)} columns")
        
        # Config for train/test split
        config = {
            "test": True,
            "data_input": {
                "groups": {
                    "control": [
                        "/path/to/sub-001/eeg/data.set",
                        "/path/to/sub-002/eeg/data.set"
                    ],
                    "patient": [
                        "/path/to/sub-003/eeg/data.set",
                        "/path/to/sub-004/eeg/data.set"
                    ]
                }
            },
            "feature_extraction": {
                "output_format": "ml"
            },
            "data_leakage_prevention": {
                "strategy": "1 test/1 train split (inter subject split) with transforms applied to training set only (faster, single split)",
                "single_split_method": "Automatically split subjects (e.g., 5 test subjects)",
                "test_subjects_count": 2
            },
            "feature_transformation": {
                "transformations": "Dummy (+1)",
                "synthetic": "None"
            }
        }
        
        # Create temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            yaml.dump(config, temp_file, default_flow_style=False)
            temp_config_path = temp_file.name
        
        config_handler = UnifiedConfigHandler(temp_config_path)
        
        # Create pipeline
        pipeline = FeaturePipeline(config_handler)
        
        # Test fit_transform
        train_df, test_df = pipeline.fit_transform(df)
        
        print(f"📊 Train data: {train_df.count()} rows")
        print(f"📊 Test data: {test_df.count()} rows")
        
        # Verify that train and test are different (but may have same count if equal subjects)
        assert train_df.count() + test_df.count() == df.count(), "Train + test should equal total"
        
        # Get train and test subjects
        train_subjects = set(train_df.select("SubjectID").distinct().rdd.flatMap(lambda x: x).collect())
        test_subjects = set(test_df.select("SubjectID").distinct().rdd.flatMap(lambda x: x).collect())
        
        # Verify that train and test subjects are different
        assert len(train_subjects.intersection(test_subjects)) == 0, "Train and test subjects should not overlap"
        
        print(f"📊 Train subjects: {sorted(train_subjects)}")
        print(f"📊 Test subjects: {sorted(test_subjects)}")
        
        # Verify no overlap between train and test
        assert len(train_subjects.intersection(test_subjects)) == 0, "Train and test subjects should not overlap"
        
        # Original values for comparison
        original_values = {
            "sub-001": [1.0, 2.0, 3.0],
            "sub-002": [2.0, 3.0, 4.0],
            "sub-003": [3.0, 4.0, 5.0],
            "sub-004": [4.0, 5.0, 6.0]
        }
        
        # Verify train subjects have +1 applied
        print("🔍 Verifying train subjects have +1 applied...")
        for subject_id in train_subjects:
            subject_data = train_df.filter(f"SubjectID = '{subject_id}'").first()
            if subject_data:
                actual_values = subject_data.features.toArray()
                expected_values = [v + 1.0 for v in original_values[subject_id]]
                
                print(f"📊 Train subject {subject_id}: expected {expected_values}, got {actual_values}")
                
                for i, (expected, actual) in enumerate(zip(expected_values, actual_values)):
                    assert abs(expected - actual) < 0.001, \
                        f"Train subject {subject_id} feature {i+1}: expected {expected}, got {actual}"
        
        # Verify test subjects remain unchanged
        print("🔍 Verifying test subjects remain unchanged...")
        for subject_id in test_subjects:
            subject_data = test_df.filter(f"SubjectID = '{subject_id}'").first()
            if subject_data:
                actual_values = subject_data.features.toArray()
                expected_values = original_values[subject_id]
                
                print(f"📊 Test subject {subject_id}: expected {expected_values}, got {actual_values}")
                
                for i, (expected, actual) in enumerate(zip(expected_values, actual_values)):
                    assert abs(expected - actual) < 0.001, \
                        f"Test subject {subject_id} feature {i+1}: expected {expected}, got {actual}"
        
        print("✅ Train/test split verification passed - train data has +1, test data unchanged")
        
        # Clean up temporary file
        os.unlink(temp_config_path)
        
    finally:
        spark.stop()


def test_manual_split():
    """Test DummyTransformer with manual subject selection."""
    print("\n🧪 Testing DummyTransformer - Manual split...")
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("DummySplitTest") \
        .master("local[2]") \
        .getOrCreate()
    
    try:
        # Create test data
        df = create_test_data(spark)
        print(f"📊 Test data: {df.count()} rows, {len(df.columns)} columns")
        
        # Config for manual split
        config = {
            "test": True,
            "data_input": {
                "groups": {
                    "control": [
                        "/path/to/sub-001/eeg/data.set",
                        "/path/to/sub-002/eeg/data.set"
                    ],
                    "patient": [
                        "/path/to/sub-003/eeg/data.set",
                        "/path/to/sub-004/eeg/data.set"
                    ]
                }
            },
            "feature_extraction": {
                "output_format": "ml"
            },
            "data_leakage_prevention": {
                "strategy": "1 test/1 train split (inter subject split) with transforms applied to training set only (faster, single split)",
                "single_split_method": "Manually select test subjects",
                "test_subjects_paths": [
                    "/path/to/sub-003/eeg/data.set",
                    "/path/to/sub-004/eeg/data.set"
                ],
                "test_subjects_count": 2
            },
            "feature_transformation": {
                "transformations": "Dummy (+1)",
                "synthetic": "None"
            }
        }
        
        # Create temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            yaml.dump(config, temp_file, default_flow_style=False)
            temp_config_path = temp_file.name
        
        config_handler = UnifiedConfigHandler(temp_config_path)
        
        # Create pipeline
        pipeline = FeaturePipeline(config_handler)
        
        # Test fit_transform
        train_df, test_df = pipeline.fit_transform(df)
        
        print(f"📊 Train data: {train_df.count()} rows")
        print(f"📊 Test data: {test_df.count()} rows")
        
        # Get train and test subjects
        train_subjects = set(train_df.select("SubjectID").distinct().rdd.flatMap(lambda x: x).collect())
        test_subjects = set(test_df.select("SubjectID").distinct().rdd.flatMap(lambda x: x).collect())
        
        print(f"📊 Train subjects: {sorted(train_subjects)}")
        print(f"📊 Test subjects: {sorted(test_subjects)}")
        
        # Verify manual split worked correctly
        expected_train = {"sub-001", "sub-002"}
        expected_test = {"sub-003", "sub-004"}
        
        assert train_subjects == expected_train, f"Expected train subjects {expected_train}, got {train_subjects}"
        assert test_subjects == expected_test, f"Expected test subjects {expected_test}, got {test_subjects}"
        
        # Original values for comparison
        original_values = {
            "sub-001": [1.0, 2.0, 3.0],
            "sub-002": [2.0, 3.0, 4.0],
            "sub-003": [3.0, 4.0, 5.0],
            "sub-004": [4.0, 5.0, 6.0]
        }
        
        # Verify train subjects (sub-001, sub-002) have +1 applied
        print("🔍 Verifying train subjects (sub-001, sub-002) have +1 applied...")
        for subject_id in ["sub-001", "sub-002"]:
            subject_data = train_df.filter(f"SubjectID = '{subject_id}'").first()
            if subject_data:
                actual_values = subject_data.features.toArray()
                expected_values = [v + 1.0 for v in original_values[subject_id]]
                
                print(f"📊 Train subject {subject_id}: expected {expected_values}, got {actual_values}")
                
                for i, (expected, actual) in enumerate(zip(expected_values, actual_values)):
                    assert abs(expected - actual) < 0.001, \
                        f"Train subject {subject_id} feature {i+1}: expected {expected}, got {actual}"
        
        # Verify test subjects (sub-003, sub-004) remain unchanged
        print("🔍 Verifying test subjects (sub-003, sub-004) remain unchanged...")
        for subject_id in ["sub-003", "sub-004"]:
            subject_data = test_df.filter(f"SubjectID = '{subject_id}'").first()
            if subject_data:
                actual_values = subject_data.features.toArray()
                expected_values = original_values[subject_id]
                
                print(f"📊 Test subject {subject_id}: expected {expected_values}, got {actual_values}")
                
                for i, (expected, actual) in enumerate(zip(expected_values, actual_values)):
                    assert abs(expected - actual) < 0.001, \
                        f"Test subject {subject_id} feature {i+1}: expected {expected}, got {actual}"
        
        print("✅ Manual split verification passed - train data has +1, test data unchanged")
        
        # Clean up temporary file
        os.unlink(temp_config_path)
        
    finally:
        spark.stop()


def main():
    """Run all tests."""
    print("🚀 Starting DummyTransformer Split Functionality Tests...")
    print("=" * 60)
    
    try:
        # Test 1: Transform all data together
        test_transform_all_data_together()
        
        # Test 2: Train/test split (automatic)
        test_train_test_split()
        
        # Test 3: Manual split
        test_manual_split()
        
        print("\n" + "=" * 60)
        print("🎉 All DummyTransformer Split Functionality Tests Passed!")
        print("✅ Transform all data together: All subjects get +1")
        print("✅ Train/test split: Train subjects get +1, test subjects unchanged")
        print("✅ Manual split: Correct subjects assigned and transformed")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
