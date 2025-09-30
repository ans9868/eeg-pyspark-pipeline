"""
Test script for the encode_groups_to_labels function with fingerprinting support.

This test verifies that:
1. ML Classification creates binary labels (0, 1) from Group column
2. ML Fingerprinting creates subject labels (0, 1, 2, 3) from SubjectID column
3. Both preserve the correct columns for their respective use cases
4. Error handling works correctly for invalid inputs
"""

import sys
import os
import tempfile
import yaml
from pathlib import Path

# Add the parent directory to the path to import the package
sys.path.append(str(Path(__file__).parent.parent.parent))

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType
from pyspark.sql.functions import col

# Import the function we're testing
from eeg_spark_etl.processing.process_subjects import encode_groups_to_labels

# Import config handler
from config_handler import UnifiedConfigHandler


def create_test_spark_session():
    """Create a test Spark session."""
    return SparkSession.builder \
        .appName("TestFingerprintingLabels") \
        .master("local[1]") \
        .config("spark.sql.adaptive.enabled", "false") \
        .getOrCreate()


def create_test_data(spark):
    """Create test data with both Group and SubjectID columns."""
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("Group", StringType(), True),
        StructField("EpochID", IntegerType(), True),
        StructField("features", StringType(), True)
    ])
    
    data = [
        ("sub-001", "alz", 0, "features1"),
        ("sub-001", "alz", 1, "features2"),
        ("sub-002", "alz", 0, "features3"),
        ("sub-002", "alz", 1, "features4"),
        ("sub-037", "cntrl", 0, "features5"),
        ("sub-037", "cntrl", 1, "features6"),
        ("sub-038", "cntrl", 0, "features7"),
        ("sub-038", "cntrl", 1, "features8"),
    ]
    
    return spark.createDataFrame(data, schema)


def create_test_config(experiment_type):
    """Create a test configuration with the specified experiment type."""
    config_data = {
        "project": {
            "name": "test_fingerprinting",
            "experiment_type": experiment_type,
            "deployment_method": "Docker",
            "random_seed": 42
        },
        "data_input": {
            "groups": {
                "alz": ["file1.set"],
                "cntrl": ["file2.set"]
            }
        }
    }
    
    # Create temporary config file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        temp_config_path = f.name
    
    config_handler = UnifiedConfigHandler(temp_config_path)
    
    # Clean up temp file
    os.unlink(temp_config_path)
    
    return config_handler


def test_classification_labels():
    """Test that ML Classification creates binary labels from Group column."""
    print("\n🧪 Testing ML Classification...")
    
    spark = create_test_spark_session()
    df = create_test_data(spark)
    config = create_test_config("ML Classification")
    
    print("📊 Input data:")
    df.show()
    print(f"   Columns: {df.columns}")
    print(f"   Unique Groups: {[row['Group'] for row in df.select('Group').distinct().collect()]}")
    print(f"   Unique SubjectIDs: {[row['SubjectID'] for row in df.select('SubjectID').distinct().collect()]}")
    
    # Test the function
    result_df = encode_groups_to_labels(df, config, show_intermediate_counts=True)
    
    print("\n📊 Output data:")
    result_df.show()
    print(f"   Columns: {result_df.columns}")
    
    # Check results
    unique_labels = [row['label'] for row in result_df.select('label').distinct().collect()]
    print(f"   Unique labels: {unique_labels}")
    
    # Verify binary labels
    assert set(unique_labels) == {0.0, 1.0}, f"Expected binary labels [0.0, 1.0], got {unique_labels}"
    
    # Verify Group column is dropped
    assert "Group" not in result_df.columns, "Group column should be dropped for classification"
    
    # Verify SubjectID column is preserved
    assert "SubjectID" in result_df.columns, "SubjectID column should be preserved"
    
    print("✅ ML Classification test passed!")
    
    spark.stop()


def test_fingerprinting_labels():
    """Test that ML Fingerprinting creates subject labels from SubjectID column."""
    print("\n🧪 Testing ML Fingerprinting...")
    
    spark = create_test_spark_session()
    df = create_test_data(spark)
    config = create_test_config("ML Fingerprinting")
    
    print("📊 Input data:")
    df.show()
    print(f"   Columns: {df.columns}")
    print(f"   Unique Groups: {[row['Group'] for row in df.select('Group').distinct().collect()]}")
    print(f"   Unique SubjectIDs: {[row['SubjectID'] for row in df.select('SubjectID').distinct().collect()]}")
    
    # Test the function
    result_df = encode_groups_to_labels(df, config, show_intermediate_counts=True)
    
    print("\n📊 Output data:")
    result_df.show()
    print(f"   Columns: {result_df.columns}")
    
    # Check results
    unique_labels = [row['label'] for row in result_df.select('label').distinct().collect()]
    print(f"   Unique labels: {unique_labels}")
    
    # Verify subject labels (should be 0, 1, 2, 3 for 4 subjects)
    expected_labels = {0.0, 1.0, 2.0, 3.0}
    assert set(unique_labels) == expected_labels, f"Expected subject labels {expected_labels}, got {unique_labels}"
    
    # Verify SubjectID column is preserved
    assert "SubjectID" in result_df.columns, "SubjectID column should be preserved for fingerprinting"
    
    # Verify Group column is preserved (not dropped for fingerprinting)
    assert "Group" in result_df.columns, "Group column should be preserved for fingerprinting"
    
    # Verify label mapping makes sense
    label_mapping = {}
    for row in result_df.select("SubjectID", "label").distinct().collect():
        label_mapping[row['SubjectID']] = row['label']
    
    print(f"   Label mapping: {label_mapping}")
    
    # Verify alphabetical ordering (sub-001=0, sub-002=1, sub-037=2, sub-038=3)
    expected_mapping = {"sub-001": 0.0, "sub-002": 1.0, "sub-037": 2.0, "sub-038": 3.0}
    assert label_mapping == expected_mapping, f"Expected mapping {expected_mapping}, got {label_mapping}"
    
    print("✅ ML Fingerprinting test passed!")
    
    spark.stop()


def test_error_cases():
    """Test error cases."""
    print("\n🧪 Testing error cases...")
    
    spark = create_test_spark_session()
    
    # Test with no SubjectID for fingerprinting
    schema = StructType([
        StructField("Group", StringType(), True),
        StructField("EpochID", IntegerType(), True),
    ])
    
    data = [("alz", 0), ("cntrl", 1)]
    df = spark.createDataFrame(data, schema)
    config = create_test_config("ML Fingerprinting")
    
    try:
        encode_groups_to_labels(df, config)
        assert False, "Should have raised ValueError for missing SubjectID"
    except ValueError as e:
        print(f"✅ Correctly caught error: {e}")
    
    # Test with unsupported experiment type
    config = create_test_config("ML Clustering")
    try:
        encode_groups_to_labels(df, config)
        assert False, "Should have raised ValueError for unsupported experiment type"
    except ValueError as e:
        print(f"✅ Correctly caught error: {e}")
    
    spark.stop()


def test_existing_label_column():
    """Test behavior when label column already exists."""
    print("\n🧪 Testing existing label column...")
    
    spark = create_test_spark_session()
    
    # Create data with existing label column
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("Group", StringType(), True),
        StructField("label", IntegerType(), True),
    ])
    
    data = [("sub-001", "alz", 5), ("sub-002", "cntrl", 10)]
    df = spark.createDataFrame(data, schema)
    config = create_test_config("ML Classification")
    
    # Should return DataFrame as-is when label column exists
    result_df = encode_groups_to_labels(df, config)
    
    # Verify original labels are preserved
    original_labels = [row['label'] for row in df.select('label').collect()]
    result_labels = [row['label'] for row in result_df.select('label').collect()]
    
    assert original_labels == result_labels, "Existing labels should be preserved"
    assert "SubjectID" in result_df.columns, "SubjectID should be preserved"
    assert "Group" in result_df.columns, "Group should be preserved"
    
    print("✅ Existing label column test passed!")
    
    spark.stop()


def main():
    """Run all tests."""
    print("🚀 Starting fingerprinting label tests...")
    
    try:
        test_classification_labels()
        test_fingerprinting_labels()
        test_error_cases()
        test_existing_label_column()
        
        print("\n🎉 All tests passed! The fingerprinting implementation is working correctly.")
        print("\n📋 Summary:")
        print("   ✅ ML Classification: Creates binary labels (0,1) from Group column")
        print("   ✅ ML Fingerprinting: Creates subject labels (0,1,2,3) from SubjectID column")
        print("   ✅ Error handling: Properly validates input data")
        print("   ✅ Column preservation: Keeps appropriate columns for each experiment type")
        print("   ✅ Existing labels: Preserves existing label columns")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
