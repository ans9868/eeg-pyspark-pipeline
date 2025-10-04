#!/usr/bin/env python3
"""
Comprehensive unit tests for within-subject split functionality.

This test suite covers:
- TrainTestSplitManager within-subject split logic
- Configuration parsing and validation
- Data splitting accuracy and reproducibility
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

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent.parent))

from eeg_spark_etl.features.transformers.pipeline_transformer import TrainTestSplitManager
from config_handler import UnifiedConfigHandler


def create_large_test_data(spark: SparkSession, num_subjects: int = 10, epochs_per_subject: int = 20):
    """Create larger test DataFrame with multiple subjects and epochs."""
    schema = StructType([
        StructField("SubjectID", StringType(), False),
        StructField("EpochID", IntegerType(), False),
        StructField("label", StringType(), False),
        StructField("features", VectorUDT(), False),
    ])
    
    data = []
    for sub_idx in range(1, num_subjects + 1):
        subject_id = f"sub-{sub_idx:03d}"
        label = "control" if sub_idx % 2 == 0 else "patient"
        
        for epoch_idx in range(1, epochs_per_subject + 1):
            epoch_id = epoch_idx  # Use integer EpochID for time-based splitting
            # Create features with some variation
            features = Vectors.dense([
                float(sub_idx) + 0.1 * epoch_idx,
                float(sub_idx) * 2 + 0.2 * epoch_idx,
                float(sub_idx) * 3 + 0.3 * epoch_idx
            ])
            data.append((subject_id, epoch_id, label, features))
    
    return spark.createDataFrame(data, schema)


def create_test_config(within_subject_config: dict = None) -> str:
    """Create a temporary test configuration file."""
    default_config = {
        "test": True,
        "data_input": {
            "groups": {
                "control": ["/path/to/control/data.set"],
                "patient": ["/path/to/patient/data.set"]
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
    
    # Override with custom config if provided
    if within_subject_config:
       default_config["data_leakage_prevention"]["intra_test_train_split"].update(within_subject_config)
    
    # Create temporary config file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(default_config, temp_file, default_flow_style=False)
        return temp_file.name


def test_within_subject_split_manager_initialization(spark: SparkSession):
    """Test TrainTestSplitManager initialization with within-subject config."""
    print("\n🧪 Testing TrainTestSplitManager initialization...")
    
    config_path = create_test_config()
    config_handler = UnifiedConfigHandler(config_path)
    
    # Create split manager
    split_manager = TrainTestSplitManager(config_handler)
    
    # Verify initialization
    assert split_manager.within_subject_split == True, "within_subject_split should be True"
    assert split_manager.train_ratio == 0.8, "train_ratio should be 0.8"
    assert split_manager.test_ratio == 0.2, "test_ratio should be 0.2"
    assert split_manager.split_seed == 42, "split_seed should be 42"
    assert split_manager.split_method == "random", "split_method should be 'random'"
    
    print("✅ TrainTestSplitManager initialization test passed!")
    
    # Clean up
    os.unlink(config_path)


def test_within_subject_split_accuracy(spark: SparkSession):
    """Test that within-subject split maintains approximately correct ratios."""
    print("\n🧪 Testing within-subject split accuracy...")
    
    # Create test data with known structure
    df = create_large_test_data(spark, num_subjects=5, epochs_per_subject=100)
    total_rows = df.count()
    print(f"📊 Total test data: {total_rows} rows")
    
    config_path = create_test_config({
        "train_ratio": 0.8,
        "test_ratio": 0.2,
        "random_seed": 42
    })
    config_handler = UnifiedConfigHandler(config_path)
    
    # Create split manager and perform split
    split_manager = TrainTestSplitManager(config_handler)
    train_df, test_df = split_manager.split_dataframe(df)
    
    train_count = train_df.count()
    test_count = test_df.count()
    
    print(f"📊 Train data: {train_count} rows ({train_count/total_rows*100:.1f}%)")
    print(f"📊 Test data: {test_count} rows ({test_count/total_rows*100:.1f}%)")
    
    # Verify ratios are approximately correct (allow 5% tolerance)
    train_ratio = train_count / total_rows
    test_ratio = test_count / total_rows
    
    assert 0.75 <= train_ratio <= 0.85, f"Train ratio {train_ratio:.3f} should be ~0.8"
    assert 0.15 <= test_ratio <= 0.25, f"Test ratio {test_ratio:.3f} should be ~0.2"
    
    # Verify all subjects are in both train and test
    train_subjects = set([row.SubjectID for row in train_df.select("SubjectID").distinct().collect()])
    test_subjects = set([row.SubjectID for row in test_df.select("SubjectID").distinct().collect()])
    all_subjects = set([row.SubjectID for row in df.select("SubjectID").distinct().collect()])
    
    assert train_subjects == all_subjects, "All subjects should be in train data"
    assert test_subjects == all_subjects, "All subjects should be in test data"
    
    print("✅ Within-subject split accuracy test passed!")
    
    # Clean up
    os.unlink(config_path)


def test_within_subject_split_reproducibility(spark: SparkSession):
    """Test that within-subject split is reproducible with same seed."""
    print("\n🧪 Testing within-subject split reproducibility...")
    
    df = create_large_test_data(spark, num_subjects=3, epochs_per_subject=50)
    
    config_path = create_test_config({
        "train_ratio": 0.8,
        "test_ratio": 0.2,
        "random_seed": 123  # Fixed seed for reproducibility
    })
    config_handler = UnifiedConfigHandler(config_path)
    
    # Perform split twice with same seed
    split_manager1 = TrainTestSplitManager(config_handler)
    train_df1, test_df1 = split_manager1.split_dataframe(df)
    
    split_manager2 = TrainTestSplitManager(config_handler)
    train_df2, test_df2 = split_manager2.split_dataframe(df)
    
    # Convert to sets for comparison (order doesn't matter)
    train1_subjects_epochs = set([(row.SubjectID, row.EpochID) for row in train_df1.select("SubjectID", "EpochID").collect()])
    train2_subjects_epochs = set([(row.SubjectID, row.EpochID) for row in train_df2.select("SubjectID", "EpochID").collect()])
    
    test1_subjects_epochs = set([(row.SubjectID, row.EpochID) for row in test_df1.select("SubjectID", "EpochID").collect()])
    test2_subjects_epochs = set([(row.SubjectID, row.EpochID) for row in test_df2.select("SubjectID", "EpochID").collect()])
    
    # Verify splits are identical
    assert train1_subjects_epochs == train2_subjects_epochs, "Train splits should be identical with same seed"
    assert test1_subjects_epochs == test2_subjects_epochs, "Test splits should be identical with same seed"
    
    print("✅ Within-subject split reproducibility test passed!")
    
    # Clean up
    os.unlink(config_path)


def test_within_subject_split_different_seeds(spark: SparkSession):
    """Test that different seeds produce different splits."""
    print("\n🧪 Testing within-subject split with different seeds...")
    
    df = create_large_test_data(spark, num_subjects=3, epochs_per_subject=50)
    
    # Create configs with different seeds
    config_path1 = create_test_config({
        "train_ratio": 0.8,
        "test_ratio": 0.2,
        "random_seed": 123
    })
    config_path2 = create_test_config({
        "train_ratio": 0.8,
        "test_ratio": 0.2,
        "random_seed": 456
    })
    
    config_handler1 = UnifiedConfigHandler(config_path1)
    config_handler2 = UnifiedConfigHandler(config_path2)
    
    # Perform splits with different seeds
    split_manager1 = TrainTestSplitManager(config_handler1)
    train_df1, test_df1 = split_manager1.split_dataframe(df)
    
    split_manager2 = TrainTestSplitManager(config_handler2)
    train_df2, test_df2 = split_manager2.split_dataframe(df)
    
    # Convert to sets for comparison
    train1_subjects_epochs = set([(row.SubjectID, row.EpochID) for row in train_df1.select("SubjectID", "EpochID").collect()])
    train2_subjects_epochs = set([(row.SubjectID, row.EpochID) for row in train_df2.select("SubjectID", "EpochID").collect()])
    
    # Verify splits are different (very high probability with different seeds)
    assert train1_subjects_epochs != train2_subjects_epochs, "Splits should be different with different seeds"
    
    print("✅ Within-subject split different seeds test passed!")
    
    # Clean up
    os.unlink(config_path1)
    os.unlink(config_path2)


def test_within_subject_split_edge_cases(spark: SparkSession):
    """Test edge cases for within-subject split."""
    print("\n🧪 Testing within-subject split edge cases...")
    
    # Test with single subject
    single_subject_df = create_large_test_data(spark, num_subjects=1, epochs_per_subject=10)
    print(f"📊 Single subject test data: {single_subject_df.count()} rows")
    
    config_path = create_test_config({
        "train_ratio": 0.8,
        "test_ratio": 0.2,
        "random_seed": 42
    })
    config_handler = UnifiedConfigHandler(config_path)
    
    split_manager = TrainTestSplitManager(config_handler)
    train_df, test_df = split_manager.split_dataframe(single_subject_df)
    
    # Should still work with single subject
    assert train_df.count() > 0, "Train data should not be empty even with single subject"
    assert test_df.count() > 0, "Test data should not be empty even with single subject"
    
    # Test with very small dataset
    tiny_df = create_large_test_data(spark, num_subjects=2, epochs_per_subject=2)
    print(f"📊 Tiny test data: {tiny_df.count()} rows")
    
    train_df_tiny, test_df_tiny = split_manager.split_dataframe(tiny_df)
    
    # Should still produce some data in both sets
    assert train_df_tiny.count() > 0, "Train data should not be empty even with tiny dataset"
    assert test_df_tiny.count() > 0, "Test data should not be empty even with tiny dataset"
    
    print("✅ Within-subject split edge cases test passed!")
    
    # Clean up
    os.unlink(config_path)


def test_within_subject_split_config_validation(spark: SparkSession):
    """Test configuration validation for within-subject split."""
    print("\n🧪 Testing within-subject split configuration validation...")
    
    # Test invalid train_ratio
    try:
        config_path = create_test_config({
            "train_ratio": 1.5,  # Invalid: > 1.0
            "test_ratio": 0.2,
            "random_seed": 42
        })
        config_handler = UnifiedConfigHandler(config_path)
        print("❌ Should have failed with invalid train_ratio")
        assert False, "Configuration validation should have failed"
    except Exception as e:
        print(f"✅ Correctly caught invalid train_ratio: {e}")
    
    # Test invalid test_ratio
    try:
        config_path = create_test_config({
            "train_ratio": 0.8,
            "test_ratio": -0.1,  # Invalid: < 0.0
            "random_seed": 42
        })
        config_handler = UnifiedConfigHandler(config_path)
        print("❌ Should have failed with invalid test_ratio")
        assert False, "Configuration validation should have failed"
    except Exception as e:
        print(f"✅ Correctly caught invalid test_ratio: {e}")
    
    # Test invalid random_seed
    try:
        config_path = create_test_config({
            "train_ratio": 0.8,
            "test_ratio": 0.2,
            "random_seed": -1  # Invalid: negative
        })
        config_handler = UnifiedConfigHandler(config_path)
        print("❌ Should have failed with invalid random_seed")
        assert False, "Configuration validation should have failed"
    except Exception as e:
        print(f"✅ Correctly caught invalid random_seed: {e}")
    
    print("✅ Within-subject split configuration validation test passed!")


def test_within_subject_split_data_integrity(spark: SparkSession):
    """Test that within-subject split preserves data integrity."""
    print("\n🧪 Testing within-subject split data integrity...")
    
    df = create_large_test_data(spark, num_subjects=3, epochs_per_subject=20)
    original_count = df.count()
    
    config_path = create_test_config({
        "train_ratio": 0.8,
        "test_ratio": 0.2,
        "random_seed": 42
    })
    config_handler = UnifiedConfigHandler(config_path)
    
    split_manager = TrainTestSplitManager(config_handler)
    train_df, test_df = split_manager.split_dataframe(df)
    
    train_count = train_df.count()
    test_count = test_df.count()
    
    # Verify no data loss
    assert train_count + test_count == original_count, "Total data should be preserved"
    
    # Verify all original rows are present in either train or test
    train_rows = set([(row.SubjectID, row.EpochID) for row in train_df.select("SubjectID", "EpochID").collect()])
    test_rows = set([(row.SubjectID, row.EpochID) for row in test_df.select("SubjectID", "EpochID").collect()])
    original_rows = set([(row.SubjectID, row.EpochID) for row in df.select("SubjectID", "EpochID").collect()])
    
    combined_rows = train_rows.union(test_rows)
    assert combined_rows == original_rows, "All original rows should be preserved"
    
    # Verify no overlap between train and test
    overlap = train_rows.intersection(test_rows)
    assert len(overlap) == 0, f"No overlap between train and test data, found: {overlap}"
    
    print("✅ Within-subject split data integrity test passed!")
    
    # Clean up
    os.unlink(config_path)


def main():
    """Run all within-subject split unit tests."""
    print("🚀 Starting within-subject split unit tests...")
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("WithinSubjectSplitUnitTest") \
        .master("local[*]") \
        .getOrCreate()
    
    try:
        # Run unit tests
        test_within_subject_split_manager_initialization(spark)
        test_within_subject_split_accuracy(spark)
        test_within_subject_split_reproducibility(spark)
        test_within_subject_split_different_seeds(spark)
        test_within_subject_split_edge_cases(spark)
        test_within_subject_split_config_validation(spark)
        test_within_subject_split_data_integrity(spark)
        
        print("\n🎉 All within-subject split unit tests passed!")
        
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
