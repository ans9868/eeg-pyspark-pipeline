#!/usr/bin/env python3
"""
Test script for NormalizerTransformer.

This test verifies that the NormalizerTransformer correctly:
1. Works with DenseVector features
2. Applies Lp normalization with different p values
3. Produces unit norm vectors
4. Handles different p-norm configurations (L1, L2, L-infinity)
5. Properly manages train/test splits
"""

import sys
import tempfile
import yaml
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DoubleType
from pyspark.ml.linalg import Vectors, VectorUDT
from config_handler import UnifiedConfigHandler

from eeg_spark_etl.features.transformers import NormalizerTransformer


def create_test_data(spark):
    """Create test data for normalization testing."""
    # Create data with different magnitudes to test normalization
    data = [
        ("sub-001", "0", "alz", Vectors.dense([3.0, 4.0, 0.0])),  # L2 norm = 5.0
        ("sub-001", "1", "alz", Vectors.dense([1.0, 1.0, 1.0])),  # L2 norm = sqrt(3)
        ("sub-001", "2", "alz", Vectors.dense([10.0, 0.0, 0.0])), # L2 norm = 10.0
        ("sub-002", "0", "alz", Vectors.dense([2.0, 2.0, 2.0])),  # L2 norm = sqrt(12)
        ("sub-002", "1", "alz", Vectors.dense([0.5, 0.5, 0.5])),  # L2 norm = sqrt(0.75)
        ("sub-002", "2", "alz", Vectors.dense([5.0, 12.0, 0.0])), # L2 norm = 13.0
    ]
    
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("EpochID", StringType(), True),
        StructField("label", StringType(), True),
        StructField("features", VectorUDT(), True)
    ])
    
    return spark.createDataFrame(data, schema)


def test_normalizer_l2():
    """Test L2 normalization (most common)."""
    print("🧪 Testing Normalizer - L2 normalization...")
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("NormalizerL2Test") \
        .master("local[2]") \
        .getOrCreate()
    
    # Create test data
    df = create_test_data(spark)
    
    print("📊 Original data:")
    df.show()
    
    # Configuration for L2 normalization
    config = {
        'test': True,  # Skip validation for test config
        'feature_extraction': {'output_format': 'ml'},
        'feature_transformation': {
            'transformations': 'Normalizer',
            'normalizer_p': 2.0
        }
    }
    
    # Create UnifiedConfigHandler from config dict
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    config_handler = UnifiedConfigHandler(temp_config_path)
    
    # Create and fit transformer
    print("\n🔧 Fitting transformer...")
    transformer = NormalizerTransformer(config_handler)
    transformer.fit(df)
    
    # Transform data
    print("\n🔄 Transforming data...")
    transformed_df = transformer.transform(df)
    
    print("\n📊 Transformed data (should be L2 normalized):")
    transformed_df.show()
    
    # Verify L2 normalization
    print("\n✅ Verification:")
    rows = transformed_df.collect()
    original_rows = df.collect()
    
    for i, row in enumerate(rows):
        original = original_rows[i]["features"].toArray()
        transformed = row["features"].toArray()
        
        # Calculate L2 norm of transformed vector
        l2_norm = np.linalg.norm(transformed, ord=2)
        
        print(f"Row {i}:")
        print(f"  Original:  {original}")
        print(f"  Transformed: {transformed}")
        print(f"  L2 norm: {l2_norm:.6f}")
        
        # Check that L2 norm is approximately 1.0 (allowing for floating point precision)
        assert abs(l2_norm - 1.0) < 1e-6, f"L2 norm should be 1.0, got {l2_norm}"
        print(f"    ✅ L2 normalization verified: norm = {l2_norm:.6f}")
    
    # Clean up temporary file
    import os
    os.unlink(temp_config_path)
    
    spark.stop()
    print("✅ L2 normalization test passed!")


def test_normalizer_l1():
    """Test L1 normalization."""
    print("\n🧪 Testing Normalizer - L1 normalization...")
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("NormalizerL1Test") \
        .master("local[2]") \
        .getOrCreate()
    
    # Create test data
    df = create_test_data(spark)
    
    # Configuration for L1 normalization
    config = {
        'test': True,  # Skip validation for test config
        'feature_extraction': {'output_format': 'ml'},
        'feature_transformation': {
            'transformations': 'Normalizer',
            'normalizer_p': 1.0
        }
    }
    
    # Create UnifiedConfigHandler from config dict
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    config_handler = UnifiedConfigHandler(temp_config_path)
    
    # Create and fit transformer
    transformer = NormalizerTransformer(config_handler)
    transformer.fit(df)
    
    # Transform data
    transformed_df = transformer.transform(df)
    
    # Verify L1 normalization
    print("✅ Verification:")
    rows = transformed_df.collect()
    original_rows = df.collect()
    
    for i, row in enumerate(rows):
        original = original_rows[i]["features"].toArray()
        transformed = row["features"].toArray()
        
        # Calculate L1 norm of transformed vector
        l1_norm = np.linalg.norm(transformed, ord=1)
        
        print(f"Row {i}: L1 norm = {l1_norm:.6f}")
        
        # Check that L1 norm is approximately 1.0
        assert abs(l1_norm - 1.0) < 1e-6, f"L1 norm should be 1.0, got {l1_norm}"
    
    # Clean up temporary file
    import os
    os.unlink(temp_config_path)
    
    spark.stop()
    print("✅ L1 normalization test passed!")


def test_normalizer_linf():
    """Test L-infinity normalization."""
    print("\n🧪 Testing Normalizer - L-infinity normalization...")
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("NormalizerLinfTest") \
        .master("local[2]") \
        .getOrCreate()
    
    # Create test data
    df = create_test_data(spark)
    
    # Configuration for L-infinity normalization
    config = {
        'test': True,  # Skip validation for test config
        'feature_extraction': {'output_format': 'ml'},
        'feature_transformation': {
            'transformations': 'Normalizer',
            'normalizer_p': float('inf')
        }
    }
    
    # Create UnifiedConfigHandler from config dict
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    config_handler = UnifiedConfigHandler(temp_config_path)
    
    # Create and fit transformer
    transformer = NormalizerTransformer(config_handler)
    transformer.fit(df)
    
    # Transform data
    transformed_df = transformer.transform(df)
    
    # Verify L-infinity normalization
    print("✅ Verification:")
    rows = transformed_df.collect()
    original_rows = df.collect()
    
    for i, row in enumerate(rows):
        original = original_rows[i]["features"].toArray()
        transformed = row["features"].toArray()
        
        # Calculate L-infinity norm of transformed vector (max absolute value)
        linf_norm = np.linalg.norm(transformed, ord=np.inf)
        
        print(f"Row {i}: L-infinity norm = {linf_norm:.6f}")
        
        # Check that L-infinity norm is approximately 1.0
        assert abs(linf_norm - 1.0) < 1e-6, f"L-infinity norm should be 1.0, got {linf_norm}"
    
    # Clean up temporary file
    import os
    os.unlink(temp_config_path)
    
    spark.stop()
    print("✅ L-infinity normalization test passed!")


def test_normalizer_configurations():
    """Test different normalizer configurations."""
    print("\n🧪 Testing Normalizer - Different configurations...")
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("NormalizerConfigTest") \
        .master("local[2]") \
        .getOrCreate()
    
    # Create test data
    df = create_test_data(spark)
    
    # Test different p values
    p_values = [1.0, 2.0, 3.0, float('inf')]
    
    for p in p_values:
        print(f"\n🔧 Testing p-norm: {p}")
        
        config = {
            'test': True,  # Skip validation for test config
            'feature_extraction': {'output_format': 'ml'},
            'feature_transformation': {
                'transformations': 'Normalizer',
                'normalizer_p': p
            }
        }
        
        # Create UnifiedConfigHandler from config dict
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            yaml.dump(config, temp_file, default_flow_style=False)
            temp_config_path = temp_file.name
        
        config_handler = UnifiedConfigHandler(temp_config_path)
        
        transformer = NormalizerTransformer(config_handler)
        transformer.fit(df)
        transformed_df = transformer.transform(df)
        
        # Clean up temporary file
        import os
        os.unlink(temp_config_path)
        
        # Get sample transformed values
        sample_row = transformed_df.first()
        sample_features = sample_row["features"].toArray()
        
        # Calculate the appropriate norm
        if p == float('inf'):
            norm = np.linalg.norm(sample_features, ord=np.inf)
        else:
            norm = np.linalg.norm(sample_features, ord=p)
        
        print(f"   Sample features: {sample_features}")
        print(f"   L{p}-norm: {norm:.6f}")
        print(f"   Configuration: p={p} - ✅ Applied successfully")
    
    spark.stop()
    print("✅ Configuration tests passed!")


def test_normalizer_train_test_split():
    """Test normalizer with train/test split."""
    print("\n🧪 Testing Normalizer - Train/test split...")
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("NormalizerSplitTest") \
        .master("local[2]") \
        .getOrCreate()
    
    # Create test data with multiple subjects
    data = [
        ("sub-001", "0", "alz", Vectors.dense([3.0, 4.0, 0.0])),  # Train subject
        ("sub-001", "1", "alz", Vectors.dense([1.0, 1.0, 1.0])),  # Train subject
        ("sub-002", "0", "alz", Vectors.dense([2.0, 2.0, 2.0])),  # Train subject
        ("sub-002", "1", "alz", Vectors.dense([0.5, 0.5, 0.5])),  # Train subject
        ("sub-003", "0", "alz", Vectors.dense([5.0, 12.0, 0.0])), # Test subject
        ("sub-003", "1", "alz", Vectors.dense([10.0, 0.0, 0.0])), # Test subject
    ]
    
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("EpochID", StringType(), True),
        StructField("label", StringType(), True),
        StructField("features", VectorUDT(), True)
    ])
    
    df = spark.createDataFrame(data, schema)
    
    # Configuration with train/test split
    config = {
        'test': True,  # Skip validation for test config
        'feature_extraction': {'output_format': 'ml'},
        'feature_transformation': {
            'transformations': 'Normalizer',
            'normalizer_p': 2.0
        },
        'data_leakage_prevention': {
            'strategy': '1 test/1 train split (inter subject split) with transforms applied to training set only (faster, single split)',
            'single_split_method': 'Manually select test subjects',
            'test_subjects_paths': ['/path/to/sub-003/eeg/data.set'],
            'test_subjects_count': 1
        }
    }
    
    # Create UnifiedConfigHandler from config dict
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    config_handler = UnifiedConfigHandler(temp_config_path)
    
    # Create transformer and set up split manager
    transformer = NormalizerTransformer(config_handler)
    
    # Mock split manager for testing
    class MockSplitManager:
        def get_train_subjects(self):
            return {'sub-001', 'sub-002'}
        def get_test_subjects(self):
            return {'sub-003'}
    
    transformer.split_manager = MockSplitManager()
    
    # Fit on train data only
    print("🔧 Fitting on train data only...")
    transformer.fit(df)
    
    # Transform all data
    print("🔄 Transforming all data...")
    transformed_df = transformer.transform(df)
    
    print("📊 Transformed data:")
    transformed_df.show()
    
    # Verify that all vectors are L2 normalized
    rows = transformed_df.collect()
    
    print("\n✅ Verification:")
    for row in rows:
        subject_id = row["SubjectID"]
        features = row["features"].toArray()
        l2_norm = np.linalg.norm(features, ord=2)
        
        print(f"Subject {subject_id}: L2 norm = {l2_norm:.6f}")
        # All vectors should be L2 normalized to unit norm
        assert abs(l2_norm - 1.0) < 1e-6, f"L2 norm should be 1.0, got {l2_norm}"
    
    # Clean up temporary file
    import os
    os.unlink(temp_config_path)
    
    spark.stop()
    print("✅ Train/test split test passed!")


def main():
    """Run all normalizer tests."""
    print("🚀 Starting Normalizer Transformer Tests")
    print("=" * 60)
    
    try:
        test_normalizer_l2()
        test_normalizer_l1()
        test_normalizer_linf()
        test_normalizer_configurations()
        test_normalizer_train_test_split()
        
        print("\n" + "=" * 60)
        print("🎉 All Normalizer tests passed!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
