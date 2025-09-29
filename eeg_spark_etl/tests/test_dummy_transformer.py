#!/usr/bin/env python3
"""
Test script for the dummy transformer.
"""

import sys
import tempfile
import yaml
from pathlib import Path

# Add the parent directory to the path to import the package
sys.path.append(str(Path(__file__).parent.parent.parent))

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType
from pyspark.ml.linalg import Vectors, VectorUDT
from eeg_spark_etl.features.transformers import FeaturePipeline
from config_handler import UnifiedConfigHandler

def test_dummy_transformer():
    """Test the dummy transformer with sample data."""
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("DummyTransformerTest") \
        .master("local[1]") \
        .getOrCreate()
    
    # Sample config with manual train/test split
    config = {
        'test': True,  # Skip validation for test config
        'data_input': {
            'groups': {
                'control': [
                    '/path/to/sub-001/eeg/data.set',
                    '/path/to/sub-002/eeg/data.set'
                ]
            }
        },
        'feature_extraction': {
            'output_format': 'ml'  # ML format required
        },
        'data_leakage_prevention': {
            'strategy': '1 test/1 train split (inter subject split) with transforms applied to training set only (faster, single split)',
            'single_split_method': 'Manually select test subjects',
            'test_subjects_paths': ['/path/to/sub-002/eeg/data.set'],
            'test_subjects_count': 1
        },
        'feature_transformation': {
            'transformations': ['Dummy (+1)']
        }
    }
    
    # Create sample data with DenseVector features for two subjects
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("EpochID", IntegerType(), True),
        StructField("label", StringType(), True),
        StructField("features", VectorUDT(), True)
    ])
    
    data = [
        # Train subject (sub-001) - should get +1 applied
        ("sub-001", 0, "alz", Vectors.dense([0.5, 0.3, 0.1])),
        ("sub-001", 1, "alz", Vectors.dense([0.6, 0.4, 0.2])),
        # Test subject (sub-002) - should remain unchanged
        ("sub-002", 0, "alz", Vectors.dense([1.0, 1.0, 1.0])),
        ("sub-002", 1, "alz", Vectors.dense([2.0, 2.0, 2.0]))
    ]
    
    df = spark.createDataFrame(data, schema)
    
    print("📊 Original data:")
    df.show(truncate=False)
    
    # Create UnifiedConfigHandler from config dict
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    config_handler = UnifiedConfigHandler(temp_config_path)
    
    # Create and apply pipeline with dummy transformer
    pipeline = FeaturePipeline(config_handler)
    
    print("\n🔧 Fitting and transforming data...")
    train_df, test_df = pipeline.fit_transform(df)
    
    print("\n📊 Train data (should have +1 applied):")
    train_df.show(truncate=False)
    
    print("\n📊 Test data (should remain unchanged):")
    test_df.show(truncate=False)
    
    # Verify the transformation
    print("\n✅ Verification:")
    
    # Check train data (sub-001) - should have +1 applied
    train_subject = train_df.filter("SubjectID = 'sub-001'").first()
    if train_subject:
        original_values = [0.5, 0.3, 0.1]  # First row of sub-001
        transformed_values = train_subject.features.toArray()
        print(f"Train subject (sub-001):")
        print(f"  Expected: {[v + 1.0 for v in original_values]}")
        print(f"  Actual: {transformed_values}")
        
        for i, (expected, actual) in enumerate(zip([v + 1.0 for v in original_values], transformed_values)):
            assert abs(expected - actual) < 0.001, f"Train feature {i}: expected {expected}, got {actual}"
    
    # Check test data (sub-002) - should remain unchanged
    test_subject = test_df.filter("SubjectID = 'sub-002'").first()
    if test_subject:
        original_values = [1.0, 1.0, 1.0]  # First row of sub-002
        transformed_values = test_subject.features.toArray()
        print(f"Test subject (sub-002):")
        print(f"  Expected: {original_values}")
        print(f"  Actual: {transformed_values}")
        
        for i, (expected, actual) in enumerate(zip(original_values, transformed_values)):
            assert abs(expected - actual) < 0.001, f"Test feature {i}: expected {expected}, got {actual}"
    
    # Clean up temporary file
    import os
    os.unlink(temp_config_path)
    
    spark.stop()
    print("\n🎉 Test completed successfully!")

if __name__ == "__main__":
    test_dummy_transformer()
