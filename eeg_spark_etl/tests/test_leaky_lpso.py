#!/usr/bin/env python3
"""
Test script for Leaky LPSO functionality.
This test verifies that leaky LPSO causes data leakage by comparing
standard LPSO vs leaky LPSO with MinMax scaler.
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
from pyspark.sql.functions import col
from eeg_spark_etl.features.transformers.pipeline_transformer import FeaturePipeline
from config_handler import UnifiedConfigHandler

def create_test_data(spark):
    """Create test data with known patterns for data leakage detection."""
    
    # Create data where test subjects have different value ranges than train subjects
    # This will make data leakage obvious when MinMax scaler is applied
    
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("EpochID", IntegerType(), True),
        StructField("label", StringType(), True),
        StructField("features", VectorUDT(), True)
    ])
    
    data = [
        # Train subjects: values in range [0, 10]
        ("sub-001", 0, "alz", Vectors.dense([1.0, 2.0, 3.0, 4.0])),
        ("sub-001", 1, "alz", Vectors.dense([2.0, 3.0, 4.0, 5.0])),
        ("sub-001", 2, "alz", Vectors.dense([3.0, 4.0, 5.0, 6.0])),
        ("sub-002", 0, "alz", Vectors.dense([4.0, 5.0, 6.0, 7.0])),
        ("sub-002", 1, "alz", Vectors.dense([5.0, 6.0, 7.0, 8.0])),
        ("sub-002", 2, "alz", Vectors.dense([6.0, 7.0, 8.0, 9.0])),
        ("sub-003", 0, "alz", Vectors.dense([7.0, 8.0, 9.0, 10.0])),
        ("sub-003", 1, "alz", Vectors.dense([8.0, 9.0, 10.0, 0.0])),
        ("sub-003", 2, "alz", Vectors.dense([9.0, 10.0, 0.0, 1.0])),
        
        # Test subjects: values in range [50, 60] - very different from train!
        ("sub-004", 0, "alz", Vectors.dense([50.0, 51.0, 52.0, 53.0])),
        ("sub-004", 1, "alz", Vectors.dense([51.0, 52.0, 53.0, 54.0])),
        ("sub-005", 0, "alz", Vectors.dense([55.0, 56.0, 57.0, 58.0])),
        ("sub-005", 1, "alz", Vectors.dense([56.0, 57.0, 58.0, 59.0])),
    ]
    
    return spark.createDataFrame(data, schema)

def create_config(leaky_lpso=False):
    """Create test configuration for LPSO testing."""
    
    config = {
        'test': True,  # Skip validation for test config
        'feature_extraction': {
            'output_format': 'ml'  # ML format required
        },
        'feature_transformation': {
            'transformations': ['MinMax scaler'],
            'range': [0.0, 1.0]  # MinMax range
        },
        'data_input': {
            'groups': {
                'alz': [
                    '/fake/path/sub-001.set',
                    '/fake/path/sub-002.set', 
                    '/fake/path/sub-003.set',
                    '/fake/path/sub-004.set',
                    '/fake/path/sub-005.set'
                ]
            }
        },
        'data_leakage_prevention': {
            'use_lpso': True,
            'leaky_lpso': leaky_lpso,  # This is the key difference!
            'strategy': 'LPSO (Leave-P-Subjects-Out)',
            'lpso_folds': [
                ['/fake/path/sub-004.set', '/fake/path/sub-005.set']  # Test subjects
            ],
            'lpso_metadata': {
                'subjects_per_group': 2,
                'total_folds': 1
            }
        }
    }
    
    return config

def extract_minmax_params(transformed_df, spark):
    """Extract MinMax parameters from transformed data to detect data leakage."""
    
    # Get the features column and convert to array for analysis
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql.functions import col, min as spark_min, max as spark_max, expr
    
    # Convert vector to array for analysis
    df_with_arrays = transformed_df.withColumn("feature_array", vector_to_array(col("features")))
    
    # Get min and max values across all features
    min_vals = []
    max_vals = []
    
    for i in range(4):  # We have 4 features
        # Use expr to access array elements
        min_val = df_with_arrays.select(spark_min(expr(f"feature_array[{i}]"))).collect()[0][0]
        max_val = df_with_arrays.select(spark_max(expr(f"feature_array[{i}]"))).collect()[0][0]
        min_vals.append(min_val)
        max_vals.append(max_val)
    
    return min_vals, max_vals

def test_standard_lpso(spark):
    """Test standard LPSO (no data leakage)."""
    
    print("=" * 60)
    print("🧪 TESTING STANDARD LPSO (No Data Leakage)")
    print("=" * 60)
    
    # Create test data
    df = create_test_data(spark)
    print(f"📊 Created test data with {df.count()} samples")
    
    # Show original data ranges
    print("\n📋 Original data ranges:")
    train_data = df.filter(col("SubjectID").isin(["sub-001", "sub-002", "sub-003"]))
    test_data = df.filter(col("SubjectID").isin(["sub-004", "sub-005"]))
    
    print(f"   Train subjects: {[row.SubjectID for row in train_data.select('SubjectID').distinct().collect()]}")
    print(f"   Test subjects: {[row.SubjectID for row in test_data.select('SubjectID').distinct().collect()]}")
    
    # Create config for standard LPSO
    config = create_config(leaky_lpso=False)
    
    # Create temporary config file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    try:
        # Create config handler
        config_handler = UnifiedConfigHandler(temp_config_path)
        
        # Create pipeline
        pipeline = FeaturePipeline(config_handler)
        
        # Split data manually (simulating LPSO)
        train_df = df.filter(col("SubjectID").isin(["sub-001", "sub-002", "sub-003"]))
        test_df = df.filter(col("SubjectID").isin(["sub-004", "sub-005"]))
        
        print(f"\n🔧 Fitting pipeline on train data only ({train_df.count()} samples)")
        print(f"   Train data range: [0, 10]")
        print(f"   Test data range: [50, 60]")
        
        # Fit and transform
        transformed_train, transformed_test = pipeline.fit_transform(train_df, test_df)
        
        # Analyze results
        print(f"\n📊 Standard LPSO Results:")
        print(f"   Transformed train samples: {transformed_train.count()}")
        print(f"   Transformed test samples: {transformed_test.count()}")
        
        # Extract MinMax parameters
        train_min, train_max = extract_minmax_params(transformed_train, spark)
        test_min, test_max = extract_minmax_params(transformed_test, spark)
        
        print(f"\n🔍 MinMax Parameters:")
        print(f"   Train data min: {train_min}")
        print(f"   Train data max: {train_max}")
        print(f"   Test data min: {test_min}")
        print(f"   Test data max: {test_max}")
        
        # Check if test data is properly scaled (should be outside [0,1] range)
        test_outside_range = any(val < 0.0 or val > 1.0 for val in test_min + test_max)
        print(f"\n✅ Standard LPSO: Test data outside [0,1] range: {test_outside_range}")
        print(f"   This is EXPECTED - test data should be poorly scaled when fitted only on train data")
        
        return {
            'train_min': train_min,
            'train_max': train_max,
            'test_min': test_min,
            'test_max': test_max,
            'test_outside_range': test_outside_range
        }
        
    finally:
        # Clean up
        import os
        os.unlink(temp_config_path)

def test_leaky_lpso(spark):
    """Test leaky LPSO (with data leakage)."""
    
    print("\n" + "=" * 60)
    print("🧪 TESTING LEAKY LPSO (With Data Leakage)")
    print("=" * 60)
    
    # Create test data
    df = create_test_data(spark)
    
    # Create config for leaky LPSO
    config = create_config(leaky_lpso=True)
    
    # Create temporary config file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    try:
        # Create config handler
        config_handler = UnifiedConfigHandler(temp_config_path)
        
        # Create pipeline
        pipeline = FeaturePipeline(config_handler)
        
        # Split data manually (simulating LPSO)
        train_df = df.filter(col("SubjectID").isin(["sub-001", "sub-002", "sub-003"]))
        test_df = df.filter(col("SubjectID").isin(["sub-004", "sub-005"]))
        
        print(f"🔧 Fitting pipeline on ALL data (train + test) - LEAKY!")
        print(f"   Train data range: [0, 10]")
        print(f"   Test data range: [50, 60]")
        print(f"   Combined range: [0, 60]")
        
        # Fit and transform
        transformed_train, transformed_test = pipeline.fit_transform(train_df, test_df)
        
        # Analyze results
        print(f"\n📊 Leaky LPSO Results:")
        print(f"   Transformed train samples: {transformed_train.count()}")
        print(f"   Transformed test samples: {transformed_test.count()}")
        
        # Extract MinMax parameters
        train_min, train_max = extract_minmax_params(transformed_train, spark)
        test_min, test_max = extract_minmax_params(transformed_test, spark)
        
        print(f"\n🔍 MinMax Parameters:")
        print(f"   Train data min: {train_min}")
        print(f"   Train data max: {train_max}")
        print(f"   Test data min: {test_min}")
        print(f"   Test data max: {test_max}")
        
        # Check if test data is properly scaled (should be in [0,1] range)
        test_in_range = all(0.0 <= val <= 1.0 for val in test_min + test_max)
        print(f"\n⚠️  Leaky LPSO: Test data in [0,1] range: {test_in_range}")
        print(f"   This shows DATA LEAKAGE - test data is well-scaled because it influenced the scaler!")
        
        return {
            'train_min': train_min,
            'train_max': train_max,
            'test_min': test_min,
            'test_max': test_max,
            'test_in_range': test_in_range
        }
        
    finally:
        # Clean up
        import os
        os.unlink(temp_config_path)

def main():
    """Run the leaky LPSO test."""
    
    print("🧪 LEAKY LPSO DATA LEAKAGE TEST")
    print("=" * 60)
    print("This test verifies that leaky LPSO causes data leakage")
    print("by comparing standard LPSO vs leaky LPSO with MinMax scaler.")
    print("=" * 60)
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("LeakyLPSOTest") \
        .master("local[1]") \
        .getOrCreate()
    
    try:
        # Test standard LPSO
        standard_results = test_standard_lpso(spark)
        
        # Test leaky LPSO
        leaky_results = test_leaky_lpso(spark)
        
        # Compare results
        print("\n" + "=" * 60)
        print("🔍 COMPARISON RESULTS")
        print("=" * 60)
        
        print(f"Standard LPSO - Test data outside [0,1]: {standard_results['test_outside_range']}")
        print(f"Leaky LPSO - Test data in [0,1]: {leaky_results['test_in_range']}")
        
        # Verify data leakage
        if standard_results['test_outside_range'] and leaky_results['test_in_range']:
            print("\n✅ DATA LEAKAGE SUCCESSFULLY DETECTED!")
            print("   Standard LPSO: Test data poorly scaled (no leakage)")
            print("   Leaky LPSO: Test data well scaled (data leakage confirmed)")
            print("\n🎯 The leaky LPSO implementation is working correctly!")
        else:
            print("\n❌ DATA LEAKAGE TEST FAILED!")
            print("   Expected: Standard LPSO should have poorly scaled test data")
            print("   Expected: Leaky LPSO should have well-scaled test data")
        
        # Show the difference in scaling
        print(f"\n📊 Scaling Comparison:")
        print(f"   Standard LPSO test data range: [{min(leaky_results['test_min'])}, {max(leaky_results['test_max'])}]")
        print(f"   Leaky LPSO test data range: [{min(leaky_results['test_min'])}, {max(leaky_results['test_max'])}]")
        
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
