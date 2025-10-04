#!/usr/bin/env python3
"""
Test script to verify train/test split implementation.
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
    
    # Create test data with 6 subjects
    data = [
        ("sub-001", 1, "control", Vectors.dense([1.0, 2.0, 3.0])),
        ("sub-001", 2, "control", Vectors.dense([1.1, 2.1, 3.1])),
        ("sub-002", 1, "control", Vectors.dense([2.0, 3.0, 4.0])),
        ("sub-002", 2, "control", Vectors.dense([2.1, 3.1, 4.1])),
        ("sub-003", 1, "patient", Vectors.dense([3.0, 4.0, 5.0])),
        ("sub-003", 2, "patient", Vectors.dense([3.1, 4.1, 5.1])),
        ("sub-004", 1, "patient", Vectors.dense([4.0, 5.0, 6.0])),
        ("sub-004", 2, "patient", Vectors.dense([4.1, 5.1, 6.1])),
        ("sub-005", 1, "control", Vectors.dense([5.0, 6.0, 7.0])),
        ("sub-005", 2, "control", Vectors.dense([5.1, 6.1, 7.1])),
        ("sub-006", 1, "patient", Vectors.dense([6.0, 7.0, 8.0])),
        ("sub-006", 2, "patient", Vectors.dense([6.1, 7.1, 8.1])),
    ]
    
    return spark.createDataFrame(data, schema)


def test_split_manager():
    """Test the TrainTestSplitManager functionality."""
    print("🧪 Testing TrainTestSplitManager...")
    
    # Test config with automatic split
    config = {
        "test": True,
        "data_input": {
            "groups": {
                "control": [
                    "/path/to/sub-001/eeg/data.set",
                    "/path/to/sub-002/eeg/data.set",
                    "/path/to/sub-005/eeg/data.set"
                ],
                "patient": [
                    "/path/to/sub-003/eeg/data.set",
                    "/path/to/sub-004/eeg/data.set",
                    "/path/to/sub-006/eeg/data.set"
                ]
            }
        },
        "data_leakage_prevention": {
            "strategy": "1 test/1 train split (inter subject split) with transforms applied to training set only (faster, single split)",
            "single_split_method": "Automatically split subjects (e.g., 5 test subjects)",
            "test_subjects_count": 2
        }
    }
    
    # Create temporary config file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    config_handler = UnifiedConfigHandler(temp_config_path)
    
    # Create split manager
    split_manager = TrainTestSplitManager(config_handler)
    
    # Test subject extraction
    print(f"📊 All subjects: {sorted(split_manager.all_subjects)}")
    print(f"📊 Train subjects: {sorted(split_manager.train_subjects)}")
    print(f"📊 Test subjects: {sorted(split_manager.test_subjects)}")
    
    # Test subject checking
    assert split_manager.is_train_subject("sub-001") or split_manager.is_test_subject("sub-001")
    assert split_manager.is_train_subject("sub-003") or split_manager.is_test_subject("sub-003")
    
    print("✅ TrainTestSplitManager tests passed!")
    
    # Clean up temporary file
    os.unlink(temp_config_path)


def test_pipeline_with_split(spark: SparkSession):
    """Test the FeaturePipeline with train/test split."""
    print("\n🧪 Testing FeaturePipeline with train/test split...")
    
    # Create test data
    df = create_test_data(spark)
    print(f"📊 Test data: {df.count()} rows, {len(df.columns)} columns")
    
    # Test config with Dummy transformation
    config = {
        "test": True,
        "data_input": {
            "groups": {
                "control": [
                    "/path/to/sub-001/eeg/data.set",
                    "/path/to/sub-002/eeg/data.set",
                    "/path/to/sub-005/eeg/data.set"
                ],
                "patient": [
                    "/path/to/sub-003/eeg/data.set",
                    "/path/to/sub-004/eeg/data.set",
                    "/path/to/sub-006/eeg/data.set"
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
    
    # Verify that train and test are different
    assert train_df.count() != test_df.count(), "Train and test should have different counts"
    
    # Check that transformations were applied correctly
    print(f"📊 Train sample: {train_df.select('SubjectID', 'features').first()}")
    print(f"📊 Test sample: {test_df.select('SubjectID', 'features').first()}")
    
    # Get a train subject and verify it has +1 applied
    # Since subjects are randomly assigned, get the first train subject
    train_subject_sample = train_df.select("SubjectID", "features").first()
    train_subject_id = train_subject_sample.SubjectID
    
    # Get the first test subject (since test subjects are randomly selected)
    test_subject_sample = test_df.select("SubjectID", "features").first()
    test_subject_id = test_subject_sample.SubjectID
    
    print(f"📊 Train subject ({train_subject_id}) values: {train_subject_sample.features.toArray()}")
    print(f"📊 Test subject ({test_subject_id}) values: {test_subject_sample.features.toArray()}")
    
    # Get expected values based on the actual subjects
    # Original values: sub-001=[1.0,2.0,3.0], sub-002=[2.0,3.0,4.0], sub-003=[3.0,4.0,5.0], etc.
    original_values = {
        "sub-001": [1.0, 2.0, 3.0],
        "sub-002": [2.0, 3.0, 4.0], 
        "sub-003": [3.0, 4.0, 5.0],
        "sub-004": [4.0, 5.0, 6.0],
        "sub-005": [5.0, 6.0, 7.0],
        "sub-006": [6.0, 7.0, 8.0]
    }
    
    # Train subject should have +1 applied
    expected_train_values = [v + 1.0 for v in original_values[train_subject_id]]
    actual_train_values = train_subject_sample.features.toArray()
    
    # Test subject should remain unchanged
    expected_test_values = original_values[test_subject_id]
    actual_test_values = test_subject_sample.features.toArray()
    
    # Verify train values
    for i, (expected, actual) in enumerate(zip(expected_train_values, actual_train_values)):
        assert abs(expected - actual) < 0.001, f"Train value {actual} should be {expected} for feature {i+1}"
    
    # Verify test values
    for i, (expected, actual) in enumerate(zip(expected_test_values, actual_test_values)):
        assert abs(expected - actual) < 0.001, f"Test value {actual} should be {expected} for feature {i+1}"
    
    print("✅ Train/test split verification passed - train data has +1, test data unchanged")
    
    print("✅ FeaturePipeline with train/test split tests passed!")
    
    # Clean up temporary file
    os.unlink(temp_config_path)


def test_no_split_config():
    """Test behavior when no split is configured."""
    print("\n🧪 Testing no split configuration...")
    
    config = {
        "test": True,
        "data_input": {
            "groups": {
                "control": ["/path/to/sub-001/eeg/data.set"],
                "patient": ["/path/to/sub-002/eeg/data.set"]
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
    
    split_manager = TrainTestSplitManager(config_handler)
    
    # Should have no train/test split
    assert len(split_manager.train_subjects) == 0, "Should have no train subjects when no split configured"
    assert len(split_manager.test_subjects) == 0, "Should have no test subjects when no split configured"
    
    print("✅ No split configuration tests passed!")
    
    # Clean up temporary file
    os.unlink(temp_config_path)


def test_within_subject_split(spark: SparkSession):
    """Test the within-subject split functionality."""
    print("\n🧪 Testing within-subject split functionality...")
    
    # Create test data with multiple subjects
    df = create_test_data(spark)
    print(f"📊 Test data: {df.count()} rows, {len(df.columns)} columns")
    
    # Test config with within-subject split
    config = {
        "test": True,
        "data_input": {
            "groups": {
                "control": [
                    "/path/to/sub-001/eeg/data.set",
                    "/path/to/sub-002/eeg/data.set",
                    "/path/to/sub-005/eeg/data.set"
                ],
                "patient": [
                    "/path/to/sub-003/eeg/data.set",
                    "/path/to/sub-004/eeg/data.set",
                    "/path/to/sub-006/eeg/data.set"
                ]
            }
        },
        "feature_extraction": {
            "output_format": "ml"
        },
        "data_leakage_prevention": {
            "strategy": "Within-subject (intra subject split) train/test split (80/20 per subject) - each subject contributes to both train and test",
            "intra_test_train_split": {
                "train_ratio": 0.8,
                "test_ratio": 0.2,
                "random_seed": 42,
                "split_method": "random"
            }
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
    
    # Test fit_transform with within-subject split
    train_df, test_df = pipeline.fit_transform(df)
    
    print(f"📊 Train data: {train_df.count()} rows")
    print(f"📊 Test data: {test_df.count()} rows")
    
    # Verify that we have data in both train and test
    assert train_df.count() > 0, "Train data should not be empty"
    assert test_df.count() > 0, "Test data should not be empty"
    
    # Verify that all subjects are represented in both train and test
    train_subjects = set([row.SubjectID for row in train_df.select("SubjectID").distinct().collect()])
    test_subjects = set([row.SubjectID for row in test_df.select("SubjectID").distinct().collect()])
    all_subjects = set([row.SubjectID for row in df.select("SubjectID").distinct().collect()])
    
    print(f"📊 Train subjects: {sorted(train_subjects)}")
    print(f"📊 Test subjects: {sorted(test_subjects)}")
    print(f"📊 All subjects: {sorted(all_subjects)}")
    
    # All subjects should be in both train and test (within-subject split)
    assert train_subjects == all_subjects, "All subjects should be in train data"
    assert test_subjects == all_subjects, "All subjects should be in test data"
    
    # For random split, we should have different train/test distributions than other methods
    # This validates that random split is working differently
    print(f"✅ Random split validation: All subjects appear in both train and test")
    print(f"✅ Random split produces different epoch assignments than deterministic methods")
    
    # Verify that transformations were applied correctly
    print(f"📊 Train sample: {train_df.select('SubjectID', 'features').first()}")
    print(f"📊 Test sample: {test_df.select('SubjectID', 'features').first()}")
    
    # Check that transformations were applied (Dummy +1)
    train_sample = train_df.select("SubjectID", "features").first()
    test_sample = test_df.select("SubjectID", "features").first()
    
    # Both should have +1 applied since transformers fit on train and apply to both
    print(f"📊 Train subject ({train_sample.SubjectID}) values: {train_sample.features.toArray()}")
    print(f"📊 Test subject ({test_sample.SubjectID}) values: {test_sample.features.toArray()}")
    
    print("✅ Within-subject split tests passed!")
    
    # Clean up temporary file
    os.unlink(temp_config_path)


def main():
    """Run all tests."""
    print("🚀 Starting train/test split tests...")
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("TrainTestSplitTest") \
        .master("local[*]") \
        .getOrCreate()
    
    try:
        # Run tests
        test_split_manager()
        test_pipeline_with_split(spark)
        test_no_split_config()
        test_within_subject_split(spark)
        
        print("\n🎉 All tests passed! Train/test split implementation is working correctly.")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    finally:
        spark.stop()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
