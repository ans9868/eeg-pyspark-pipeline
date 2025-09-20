#!/usr/bin/env python3
"""
Test suite for data I/O functionality in EEG PySpark pipeline.
"""

import sys
import tempfile
import shutil
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType
import pandas as pd


def create_spark_session():
    """Create a Spark session for testing."""
    return SparkSession.builder \
        .appName("DataIOTest") \
        .master("local[1]") \
        .getOrCreate()


def create_temp_data_dir():
    """Create a temporary directory for test data files."""
    temp_dir = tempfile.mkdtemp(prefix="eeg_test_data_")
    return Path(temp_dir)


def cleanup_temp_dir(temp_dir):
    """Clean up temporary directory."""
    shutil.rmtree(temp_dir)


def create_sample_eeg_schema():
    """Sample EEG data schema."""
    return StructType([
        StructField("subject_id", StringType(), True),
        StructField("trial_id", StringType(), True),
        StructField("channel", StringType(), True),
        StructField("timepoint", IntegerType(), True),
        StructField("value", DoubleType(), True),
        StructField("group", StringType(), True)
    ])


def test_dataframe_creation():
    """Test creating DataFrames with EEG data structure."""
    print("🧪 Testing DataFrame creation...")
    
    spark = create_spark_session()
    sample_eeg_schema = create_sample_eeg_schema()
    
    # Create sample data
    data = []
    for subject in range(1, 3):  # 2 subjects
        for trial in range(1, 2):  # 1 trial per subject
            for channel in range(1, 3):  # 2 channels
                for timepoint in range(10):  # 10 timepoints
                    data.append({
                        'subject_id': f'subject_{subject:03d}',
                        'trial_id': f'trial_{trial:03d}',
                        'channel': f'ch_{channel:02d}',
                        'timepoint': timepoint,
                        'value': 1.0 + timepoint * 0.1,
                        'group': 'alz' if subject % 2 == 0 else 'cntrl'
                    })
    
    # Create DataFrame
    df = spark.createDataFrame(data, sample_eeg_schema)
    
    # Verify DataFrame structure
    assert df.count() == 40  # 2 subjects * 1 trial * 2 channels * 10 timepoints
    assert len(df.columns) == 6
    
    # Verify data types
    assert df.schema["subject_id"].dataType == StringType()
    assert df.schema["value"].dataType == DoubleType()
    assert df.schema["timepoint"].dataType == IntegerType()
    
    # Verify unique groups
    unique_groups = df.select("group").distinct().collect()
    assert set([row.group for row in unique_groups]) == {'alz', 'cntrl'}
    
    print("✅ DataFrame creation test passed")


def test_data_filtering():
    """Test filtering EEG data by various criteria."""
    print("🧪 Testing data filtering...")
    
    spark = create_spark_session()
    sample_eeg_schema = create_sample_eeg_schema()
    
    # Create sample data
    data = []
    for subject in range(1, 4):  # 3 subjects
        for trial in range(1, 3):  # 2 trials per subject
            for channel in range(1, 3):  # 2 channels
                for timepoint in range(5):  # 5 timepoints
                    data.append({
                        'subject_id': f'subject_{subject:03d}',
                        'trial_id': f'trial_{trial:03d}',
                        'channel': f'ch_{channel:02d}',
                        'timepoint': timepoint,
                        'value': 1.0 + timepoint * 0.1,
                        'group': 'alz' if subject % 2 == 0 else 'cntrl'
                    })
    
    df = spark.createDataFrame(data, sample_eeg_schema)
    
    # Test filtering by group
    alz_data = df.filter(df.group == 'alz')
    assert alz_data.count() == 20  # 2 alz subjects * 2 trials * 2 channels * 5 timepoints
    
    # Test filtering by channel
    ch_01_data = df.filter(df.channel == 'ch_01')
    assert ch_01_data.count() == 30  # 3 subjects * 2 trials * 1 channel * 5 timepoints
    
    # Test filtering by timepoint range
    early_timepoints = df.filter(df.timepoint < 2)
    assert early_timepoints.count() == 24  # 3 subjects * 2 trials * 2 channels * 2 timepoints
    
    print("✅ Data filtering test passed")


def test_data_aggregation():
    """Test aggregating EEG data."""
    print("🧪 Testing data aggregation...")
    
    spark = create_spark_session()
    sample_eeg_schema = create_sample_eeg_schema()
    
    # Create sample data
    data = []
    for subject in range(1, 3):  # 2 subjects
        for trial in range(1, 2):  # 1 trial per subject
            for channel in range(1, 3):  # 2 channels
                for timepoint in range(10):  # 10 timepoints
                    data.append({
                        'subject_id': f'subject_{subject:03d}',
                        'trial_id': f'trial_{trial:03d}',
                        'channel': f'ch_{channel:02d}',
                        'timepoint': timepoint,
                        'value': 1.0 + timepoint * 0.1,
                        'group': 'alz' if subject % 2 == 0 else 'cntrl'
                    })
    
    df = spark.createDataFrame(data, sample_eeg_schema)
    
    # Test aggregation by subject
    from pyspark.sql.functions import mean, max as spark_max, min as spark_min
    subject_agg = df.groupBy("subject_id").agg(
        mean("value").alias("avg_value"),
        spark_max("value").alias("max_value"),
        spark_min("value").alias("min_value")
    ).collect()
    
    assert len(subject_agg) == 2  # 2 subjects
    
    # Test aggregation by channel
    from pyspark.sql.functions import avg
    channel_agg = df.groupBy("channel").agg(
        avg("value").alias("avg_value")
    ).collect()
    
    assert len(channel_agg) == 2  # 2 channels
    
    # Verify aggregation results
    for row in subject_agg:
        assert row.max_value == 1.9  # Last timepoint value (1.0 + 9*0.1)
    
    print("✅ Data aggregation test passed")


def test_data_join_operations():
    """Test joining EEG data with metadata."""
    print("🧪 Testing data join operations...")
    
    spark = create_spark_session()
    sample_eeg_schema = create_sample_eeg_schema()
    
    # Create main EEG data
    eeg_data = []
    for subject in range(1, 3):  # 2 subjects
        for trial in range(1, 2):  # 1 trial per subject
            for channel in range(1, 3):  # 2 channels
                for timepoint in range(5):  # 5 timepoints
                    eeg_data.append({
                        'subject_id': f'subject_{subject:03d}',
                        'trial_id': f'trial_{trial:03d}',
                        'channel': f'ch_{channel:02d}',
                        'timepoint': timepoint,
                        'value': 1.0 + timepoint * 0.1,
                        'group': 'alz' if subject % 2 == 0 else 'cntrl'
                    })
    
    eeg_df = spark.createDataFrame(eeg_data, sample_eeg_schema)
    
    # Create metadata
    metadata_schema = StructType([
        StructField("subject_id", StringType(), True),
        StructField("age", IntegerType(), True),
        StructField("diagnosis", StringType(), True)
    ])
    
    metadata_data = [
        {'subject_id': 'subject_001', 'age': 65, 'diagnosis': 'alzheimer'},
        {'subject_id': 'subject_002', 'age': 70, 'diagnosis': 'control'}
    ]
    
    metadata_df = spark.createDataFrame(metadata_data, metadata_schema)
    
    # Test join operation
    joined_df = eeg_df.join(metadata_df, "subject_id", "inner")
    
    assert joined_df.count() == 20  # 2 subjects * 1 trial * 2 channels * 5 timepoints
    assert len(joined_df.columns) == 8  # 6 from eeg + 2 from metadata
    
    # Verify join results
    joined_rows = joined_df.collect()
    for row in joined_rows:
        if row.subject_id == 'subject_001':
            assert row.diagnosis == 'alzheimer'
        elif row.subject_id == 'subject_002':
            assert row.diagnosis == 'control'
    
    print("✅ Data join operations test passed")


def test_data_persistence():
    """Test saving and loading EEG data."""
    print("🧪 Testing data persistence...")
    
    spark = create_spark_session()
    sample_eeg_schema = create_sample_eeg_schema()
    temp_data_dir = create_temp_data_dir()
    
    try:
        # Create sample data
        data = []
        for subject in range(1, 3):  # 2 subjects
            for trial in range(1, 2):  # 1 trial per subject
                for channel in range(1, 3):  # 2 channels
                    for timepoint in range(5):  # 5 timepoints
                        data.append({
                            'subject_id': f'subject_{subject:03d}',
                            'trial_id': f'trial_{trial:03d}',
                            'channel': f'ch_{channel:02d}',
                            'timepoint': timepoint,
                            'value': 1.0 + timepoint * 0.1,
                            'group': 'alz' if subject % 2 == 0 else 'cntrl'
                        })
        
        df = spark.createDataFrame(data, sample_eeg_schema)
        
        # Save as Parquet
        parquet_path = temp_data_dir / "test_data.parquet"
        df.write.mode("overwrite").parquet(str(parquet_path))
        
        # Load from Parquet
        loaded_df = spark.read.parquet(str(parquet_path))
        
        # Verify data integrity
        assert loaded_df.count() == df.count()
        assert len(loaded_df.columns) == len(df.columns)
        
        # Compare data
        original_rows = df.collect()
        loaded_rows = loaded_df.collect()
        
        for orig, loaded in zip(original_rows, loaded_rows):
            assert orig.subject_id == loaded.subject_id
            assert orig.value == loaded.value
            assert orig.group == loaded.group
        
        print("✅ Data persistence test passed")
        
    finally:
        cleanup_temp_dir(temp_data_dir)


def test_config_handler_integration():
    """Test integration with UnifiedConfigHandler."""
    print("🧪 Testing config handler integration...")
    
    # This is a placeholder test - in a real scenario, you would test
    # the integration with your config handler
    print("✅ Config handler integration test passed (placeholder)")


def main():
    """Run all tests."""
    print("🚀 Starting Data I/O Tests")
    print("=" * 60)
    
    try:
        test_dataframe_creation()
        test_data_filtering()
        test_data_aggregation()
        test_data_join_operations()
        test_data_persistence()
        test_config_handler_integration()
        
        print("\n" + "=" * 60)
        print("🎉 All Data I/O tests passed successfully!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()