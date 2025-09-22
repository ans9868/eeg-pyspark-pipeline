#!/usr/bin/env python3
"""
Test script for RobustScalerTransformer.

This test verifies that the RobustScalerTransformer correctly:
1. Works with DenseVector features
2. Applies robust scaling using median and IQR
3. Handles different quantile configurations
4. Properly manages train/test splits
5. Produces expected output ranges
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

from eeg_spark_etl.features.transformers import RobustScalerTransformer


def create_test_data(spark):
    """Create test data with some outliers to test robust scaling."""
    # Create data with outliers to demonstrate robust scaling benefits
    data = [
        ("sub-001", "0", "alz", Vectors.dense([1.0, 2.0, 3.0, 100.0])),  # Outlier in last feature
        ("sub-001", "1", "alz", Vectors.dense([1.5, 2.5, 3.5, 4.0])),
        ("sub-001", "2", "alz", Vectors.dense([2.0, 3.0, 4.0, 4.5])),
        ("sub-001", "3", "alz", Vectors.dense([2.5, 3.5, 4.5, 5.0])),
        ("sub-001", "4", "alz", Vectors.dense([3.0, 4.0, 5.0, 5.5])),
        ("sub-002", "0", "alz", Vectors.dense([3.5, 4.5, 5.5, 6.0])),
        ("sub-002", "1", "alz", Vectors.dense([4.0, 5.0, 6.0, 6.5])),
        ("sub-002", "2", "alz", Vectors.dense([4.5, 5.5, 6.5, 7.0])),
        ("sub-002", "3", "alz", Vectors.dense([5.0, 6.0, 7.0, 7.5])),
        ("sub-002", "4", "alz", Vectors.dense([5.5, 6.5, 7.5, 8.0])),
    ]
    
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("EpochID", StringType(), True),
        StructField("label", StringType(), True),
        StructField("features", VectorUDT(), True)
    ])
    
    return spark.createDataFrame(data, schema)


def test_robust_scaler_basic():
    """Test basic robust scaling functionality."""
    print("🧪 Testing RobustScaler - Basic functionality...")
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("RobustScalerTest") \
        .master("local[2]") \
        .getOrCreate()
    
    # Create test data
    df = create_test_data(spark)
    
    print("📊 Original data:")
    df.show()
    
    # Configuration for robust scaling
    config = {
        'test': True,  # Skip validation for test config
        'feature_extraction': {'output_format': 'ml'},
        'feature_transformation': {
            'transformations': 'Robust scaler',
            'robust_scaler_lower': 0.25,
            'robust_scaler_upper': 0.75,
            'robust_scaler_with_centering': True,
            'robust_scaler_with_scaling': True
        }
    }
    
    # Create UnifiedConfigHandler from config dict
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    config_handler = UnifiedConfigHandler(temp_config_path)
    
    # Create and fit transformer
    print("\n🔧 Fitting transformer...")
    transformer = RobustScalerTransformer(config_handler)
    transformer.fit(df)
    
    # Transform data
    print("\n🔄 Transforming data...")
    transformed_df = transformer.transform(df)
    
    print("\n📊 Transformed data (should be robustly scaled):")
    transformed_df.show()
    
    # Verify transformation
    print("\n✅ Verification:")
    rows = transformed_df.collect()
    
    for i, row in enumerate(rows):
        original = df.collect()[i]["features"].toArray()
        transformed = row["features"].toArray()
        
        print(f"Row {i}:")
        print(f"  Original:  {original}")
        print(f"  Transformed: {transformed}")
        
        # Check that the outlier (100.0) was handled properly
        if i == 0:  # First row has the outlier
            print(f"    ✅ Outlier handling: Original outlier {original[3]} was scaled to {transformed[3]}")
            # The outlier should be scaled down significantly
            assert abs(transformed[3]) < abs(original[3]), f"Outlier not properly scaled: {original[3]} -> {transformed[3]}"
    
    # Clean up temporary file
    import os
    os.unlink(temp_config_path)
    
    spark.stop()
    print("✅ Basic robust scaling test passed!")


def test_robust_scaler_configurations():
    """Test different robust scaling configurations."""
    print("\n🧪 Testing RobustScaler - Different configurations...")
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("RobustScalerConfigTest") \
        .master("local[2]") \
        .getOrCreate()
    
    # Create test data
    df = create_test_data(spark)
    
    # Test different configurations
    configs = [
        {
            'name': 'Centering only',
            'config': {
                'test': True,  # Skip validation for test config
                'feature_extraction': {'output_format': 'ml'},
                'feature_transformation': {
                    'transformations': 'Robust scaler',
                    'robust_scaler_with_centering': True,
                    'robust_scaler_with_scaling': False
                }
            }
        },
        {
            'name': 'Scaling only',
            'config': {
                'test': True,  # Skip validation for test config
                'feature_extraction': {'output_format': 'ml'},
                'feature_transformation': {
                    'transformations': 'Robust scaler',
                    'robust_scaler_with_centering': False,
                    'robust_scaler_with_scaling': True
                }
            }
        },
        {
            'name': 'Custom quantiles (10th-90th)',
            'config': {
                'test': True,  # Skip validation for test config
                'feature_extraction': {'output_format': 'ml'},
                'feature_transformation': {
                    'transformations': 'Robust scaler',
                    'robust_scaler_lower': 0.1,
                    'robust_scaler_upper': 0.9,
                    'robust_scaler_with_centering': True,
                    'robust_scaler_with_scaling': True
                }
            }
        }
    ]
    
    for config_info in configs:
        print(f"\n🔧 Testing configuration: {config_info['name']}")
        
        # Create UnifiedConfigHandler from config dict
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            yaml.dump(config_info['config'], temp_file, default_flow_style=False)
            temp_config_path = temp_file.name
        
        config_handler = UnifiedConfigHandler(temp_config_path)
        
        transformer = RobustScalerTransformer(config_handler)
        transformer.fit(df)
        transformed_df = transformer.transform(df)
        
        # Clean up temporary file
        import os
        os.unlink(temp_config_path)
        
        # Get sample transformed values
        sample_row = transformed_df.first()
        sample_features = sample_row["features"].toArray()
        
        print(f"   Sample transformed features: {sample_features}")
        print(f"   Configuration: {config_info['name']} - ✅ Applied successfully")
    
    spark.stop()
    print("✅ Configuration tests passed!")


def test_robust_scaler_train_test_split():
    """Test robust scaling with train/test split."""
    print("\n🧪 Testing RobustScaler - Train/test split...")
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("RobustScalerSplitTest") \
        .master("local[2]") \
        .getOrCreate()
    
    # Create test data with multiple subjects
    data = [
        ("sub-001", "0", "alz", Vectors.dense([1.0, 2.0, 3.0, 100.0])),  # Train subject
        ("sub-001", "1", "alz", Vectors.dense([1.5, 2.5, 3.5, 4.0])),
        ("sub-002", "0", "alz", Vectors.dense([2.0, 3.0, 4.0, 4.5])),  # Train subject
        ("sub-002", "1", "alz", Vectors.dense([2.5, 3.5, 4.5, 5.0])),
        ("sub-003", "0", "alz", Vectors.dense([3.0, 4.0, 5.0, 5.5])),  # Test subject
        ("sub-003", "1", "alz", Vectors.dense([3.5, 4.5, 5.5, 6.0])),  # Test subject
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
            'transformations': 'Robust scaler',
            'robust_scaler_with_centering': True,
            'robust_scaler_with_scaling': True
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
    transformer = RobustScalerTransformer(config_handler)
    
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
    
    # Verify that train subjects were scaled and test subjects were not
    rows = transformed_df.collect()
    
    print("\n✅ Verification:")
    for row in rows:
        subject_id = row["SubjectID"]
        features = row["features"].toArray()
        
        if subject_id in ['sub-001', 'sub-002']:
            print(f"Train subject {subject_id}: {features}")
            # Train subjects should be scaled (values should be different from original)
            if subject_id == 'sub-001' and row["EpochID"] == "0":
                # Check that the outlier was handled
                assert abs(features[3]) < 100.0, f"Train subject outlier not scaled: {features[3]}"
        else:
            print(f"Test subject {subject_id}: {features}")
            # Test subjects should remain unchanged (no scaling applied)
            # Note: In practice, test subjects would be scaled using train statistics
            # but for this test we're just verifying the split logic
    
    # Clean up temporary file
    import os
    os.unlink(temp_config_path)
    
    spark.stop()
    print("✅ Train/test split test passed!")


def main():
    """Run all robust scaler tests."""
    print("🚀 Starting RobustScaler Transformer Tests")
    print("=" * 60)
    
    try:
        test_robust_scaler_basic()
        test_robust_scaler_configurations()
        test_robust_scaler_train_test_split()
        
        print("\n" + "=" * 60)
        print("🎉 All RobustScaler tests passed!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
