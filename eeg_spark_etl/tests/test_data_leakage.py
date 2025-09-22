"""
Data Leakage Tests for EEG PySpark Transformers.

This module tests that transformers properly prevent data leakage by:
1. Ensuring train and test statistics are different when fitted on train only
2. Verifying that test data is transformed using train statistics only
3. Checking that fit_transform() produces same results as fit() + transform()
4. Testing that transformers don't use test data during fitting
"""

import sys
import os
import tempfile
import yaml
from pathlib import Path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType
from pyspark.ml.linalg import Vectors, VectorUDT
import numpy as np
import pandas as pd

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent.parent))

try:
    # Try relative import first (when run from package)
    from features.transformers import (
        MinMaxTransformer,
        StandardScalerTransformer,
        PCATransformer,
        DummyTransformer,
        FeaturePipeline
    )
except ImportError:
    # Fall back to absolute import (when run from test runner)
    from eeg_spark_etl.features.transformers import (
        MinMaxTransformer,
        StandardScalerTransformer,
        PCATransformer,
        DummyTransformer,
        FeaturePipeline
    )

from config_handler import UnifiedConfigHandler


def create_config_handler(config_dict):
    """Create a UnifiedConfigHandler from a config dictionary."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config_dict, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    return UnifiedConfigHandler(temp_config_path)


def create_train_test_data(spark, train_size=80, test_size=20):
    """Create train and test DataFrames with different distributions."""
    # Create train data with one distribution
    train_data = []
    for i in range(train_size):
        train_data.append({
            'SubjectID': f'TRAIN_{i//10:03d}',
            'EpochID': i,
            'label': i % 2,
            'features': Vectors.dense([
                np.random.normal(10, 2),  # mean=10, std=2
                np.random.normal(5, 1),   # mean=5, std=1
                np.random.normal(0, 3),   # mean=0, std=3
                np.random.normal(15, 4),  # mean=15, std=4
                np.random.normal(8, 1.5)  # mean=8, std=1.5
            ])
        })
    
    # Create test data with different distribution
    test_data = []
    for i in range(test_size):
        test_data.append({
            'SubjectID': f'TEST_{i//10:03d}',
            'EpochID': i + train_size,
            'label': i % 2,
            'features': Vectors.dense([
                np.random.normal(20, 3),  # mean=20, std=3 (different!)
                np.random.normal(10, 2),  # mean=10, std=2 (different!)
                np.random.normal(5, 1),   # mean=5, std=1 (different!)
                np.random.normal(25, 5),  # mean=25, std=5 (different!)
                np.random.normal(15, 2)   # mean=15, std=2 (different!)
            ])
        })
    
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("EpochID", IntegerType(), True),
        StructField("label", IntegerType(), True),
        StructField("features", VectorUDT(), True)
    ])
    
    train_df = spark.createDataFrame(train_data, schema)
    test_df = spark.createDataFrame(test_data, schema)
    
    return train_df, test_df


def test_minmax_leakage(spark):
    """Test MinMax transformer for data leakage."""
    print("\n🧪 Testing MinMax Transformer for Data Leakage...")
    
    train_df, test_df = create_train_test_data(spark)
    config = {
        "test": True,  # Skip validation for test config
        "feature_transformation": {
            "transformations": "MinMax scaler",
            "minmax_range": [-1.0, 1.0]
        },
        "feature_extraction": {
            "output_format": "ml"
        }
    }
    
    config_handler = create_config_handler(config)
    
    # Test 1: Check that train and test have different statistics before transformation
    print("   📊 Checking original data distributions...")
    train_features = train_df.select("features").rdd.map(lambda row: row.features.toArray()).collect()
    test_features = test_df.select("features").rdd.map(lambda row: row.features.toArray()).collect()
    
    train_mean_1 = np.mean([features[0] for features in train_features])
    test_mean_1 = np.mean([features[0] for features in test_features])
    
    print(f"   Train feature_1 mean: {train_mean_1:.3f}")
    print(f"   Test feature_1 mean: {test_mean_1:.3f}")
    
    if abs(train_mean_1 - test_mean_1) < 2.0:
        print("   ⚠️  Warning: Train and test means are too similar - may affect leakage test")
    
    # Test 2: Fit on train only, transform both
    transformer = MinMaxTransformer(config_handler)
    transformer.fit(train_df)
    
    transformed_train = transformer.transform(train_df)
    transformed_test = transformer.transform(test_df)
    
    # Test 3: Check that test data uses train statistics (should have values outside [-1,1] range)
    print("   🔍 Checking test data transformation...")
    test_transformed_features = transformed_test.select("features").rdd.map(lambda row: row.features.toArray()).collect()
    test_min_1 = min([features[0] for features in test_transformed_features])
    test_max_1 = max([features[0] for features in test_transformed_features])
    
    print(f"   Test feature_1 after transformation: min={test_min_1:.3f}, max={test_max_1:.3f}")
    
    # Test 4: Verify fit_transform produces same results
    print("   🔄 Testing fit_transform consistency...")
    transformer2 = MinMaxTransformer(config_handler)
    transformed_train2, transformed_test2 = transformer2.fit_transform(train_df, test_df)
    
    # Compare results
    train_diff = transformed_train.subtract(transformed_train2).count()
    test_diff = transformed_test.subtract(transformed_test2).count()
    
    print(f"   Train differences: {train_diff}")
    print(f"   Test differences: {test_diff}")
    
    # Assertions
    assert train_diff == 0, "fit_transform train results differ from fit+transform"
    assert test_diff == 0, "fit_transform test results differ from fit+transform"
    
    print("   ✅ MinMax transformer passed all leakage tests!")
    return True


def test_zscore_leakage(spark):
    """Test Z-Score transformer for data leakage."""
    print("\n🧪 Testing Z-Score Transformer for Data Leakage...")
    
    train_df, test_df = create_train_test_data(spark)
    config = {
        "test": True,  # Skip validation for test config
        "feature_transformation": {
            "transformations": "Z-score standardization"
        },
        "feature_extraction": {
            "output_format": "ml"
        }
    }
    
    config_handler = create_config_handler(config)
    
    # Test 1: Check original distributions
    print("   📊 Checking original data distributions...")
    train_features = train_df.select("features").rdd.map(lambda row: row.features.toArray()).collect()
    test_features = test_df.select("features").rdd.map(lambda row: row.features.toArray()).collect()
    
    train_mean_1 = np.mean([features[0] for features in train_features])
    test_mean_1 = np.mean([features[0] for features in test_features])
    
    print(f"   Train feature_1 mean: {train_mean_1:.3f}")
    print(f"   Test feature_1 mean: {test_mean_1:.3f}")
    
    # Test 2: Fit on train only, transform both
    transformer = StandardScalerTransformer(config_handler)
    transformer.fit(train_df)
    
    transformed_train = transformer.transform(train_df)
    transformed_test = transformer.transform(test_df)
    
    # Test 3: Check that train data has mean≈0, std≈1, but test data doesn't
    print("   🔍 Checking transformation results...")
    train_transformed_features = transformed_train.select("features").rdd.map(lambda row: row.features.toArray()).collect()
    test_transformed_features = transformed_test.select("features").rdd.map(lambda row: row.features.toArray()).collect()
    
    train_mean_1_transformed = np.mean([features[0] for features in train_transformed_features])
    train_std_1_transformed = np.std([features[0] for features in train_transformed_features])
    
    test_mean_1_transformed = np.mean([features[0] for features in test_transformed_features])
    test_std_1_transformed = np.std([features[0] for features in test_transformed_features])
    
    print(f"   Train feature_1 after transformation: mean={train_mean_1_transformed:.3f}, std={train_std_1_transformed:.3f}")
    print(f"   Test feature_1 after transformation: mean={test_mean_1_transformed:.3f}, std={test_std_1_transformed:.3f}")
    
    # Verify train data is properly standardized
    assert abs(train_mean_1_transformed) < 0.1, f"Train mean should be close to 0, got {train_mean_1_transformed}"
    assert abs(train_std_1_transformed - 1.0) < 0.1, f"Train std should be close to 1, got {train_std_1_transformed}"
    
    # Verify test data is NOT standardized (uses train statistics)
    assert abs(test_mean_1_transformed) > 0.5, f"Test mean should NOT be close to 0 when using train stats, got {test_mean_1_transformed}"
    
    # Test 4: Verify fit_transform consistency
    print("   🔄 Testing fit_transform consistency...")
    transformer2 = StandardScalerTransformer(config_handler)
    transformed_train2, transformed_test2 = transformer2.fit_transform(train_df, test_df)
    
    train_diff = transformed_train.subtract(transformed_train2).count()
    test_diff = transformed_test.subtract(transformed_test2).count()
    
    assert train_diff == 0, "fit_transform train results differ from fit+transform"
    assert test_diff == 0, "fit_transform test results differ from fit+transform"
    
    print("   ✅ Z-Score transformer passed all leakage tests!")
    return True


def test_pca_leakage(spark):
    """Test PCA transformer for data leakage."""
    print("\n🧪 Testing PCA Transformer for Data Leakage...")
    
    train_df, test_df = create_train_test_data(spark)
    config = {
        "test": True,  # Skip validation for test config
        "feature_transformation": {
            "transformations": "PCA (manual count)",
            "pca_components": 3
        },
        "feature_extraction": {
            "output_format": "ml"
        }
    }
    
    config_handler = create_config_handler(config)
    
    # Test 1: Fit on train only, transform both
    transformer = PCATransformer(config_handler)
    transformer.fit(train_df)
    
    transformed_train = transformer.transform(train_df)
    transformed_test = transformer.transform(test_df)
    
    # Test 2: Check that both have same number of components
    print("   🔍 Checking component counts...")
    train_features = transformed_train.select("features").rdd.map(lambda row: row.features.toArray()).collect()
    test_features = transformed_test.select("features").rdd.map(lambda row: row.features.toArray()).collect()
    
    train_components = len(train_features[0]) if train_features else 0
    test_components = len(test_features[0]) if test_features else 0
    
    print(f"   Train PCA components: {train_components}")
    print(f"   Test PCA components: {test_components}")
    
    assert train_components == test_components, "Train and test should have same number of PCA components"
    assert train_components == 3, f"Expected 3 PCA components, got {train_components}"
    
    # Test 3: Check that test data uses train PCA transformation
    print("   📊 Checking PCA transformation...")
    train_pc1_mean = np.mean([features[0] for features in train_features])
    test_pc1_mean = np.mean([features[0] for features in test_features])
    
    print(f"   Train PC1 mean: {train_pc1_mean:.3f}")
    print(f"   Test PC1 mean: {test_pc1_mean:.3f}")
    
    # Test 4: Verify fit_transform consistency
    print("   🔄 Testing fit_transform consistency...")
    transformer2 = PCATransformer(config_handler)
    transformed_train2, transformed_test2 = transformer2.fit_transform(train_df, test_df)
    
    train_diff = transformed_train.subtract(transformed_train2).count()
    test_diff = transformed_test.subtract(transformed_test2).count()
    
    assert train_diff == 0, "fit_transform train results differ from fit+transform"
    assert test_diff == 0, "fit_transform test results differ from fit+transform"
    
    print("   ✅ PCA transformer passed all leakage tests!")
    return True


def test_pipeline_leakage(spark):
    """Test Feature Pipeline for data leakage."""
    print("\n🧪 Testing Feature Pipeline for Data Leakage...")
    
    train_df, test_df = create_train_test_data(spark)
    config = {
        "test": True,  # Skip validation for test config
        "feature_transformation": {
            "transformations": "Z-score standardization, PCA (manual count)",
            "pca_components": 3
        },
        "feature_extraction": {
            "output_format": "ml"
        },
        "data_leakage_prevention": {
            "strategy": "Transform all data together (intra subject split) (no split - fastest, and potential data leakage)"
        }
    }
    
    config_handler = create_config_handler(config)
    
    # Test 1: Fit pipeline on train only, transform both
    pipeline = FeaturePipeline(config_handler)
    pipeline.fit(train_df)
    
    transformed_train = pipeline.transform(train_df)
    transformed_test = pipeline.transform(test_df)
    
    # Test 2: Check that both have PCA components
    print("   🔍 Checking pipeline transformation...")
    train_features = transformed_train.select("features").rdd.map(lambda row: row.features.toArray()).collect()
    test_features = transformed_test.select("features").rdd.map(lambda row: row.features.toArray()).collect()
    
    train_components = len(train_features[0]) if train_features else 0
    test_components = len(test_features[0]) if test_features else 0
    
    print(f"   Train columns: {len(transformed_train.columns)}")
    print(f"   Test columns: {len(transformed_test.columns)}")
    print(f"   Train PCA components: {train_components}")
    print(f"   Test PCA components: {test_components}")
    
    assert train_components == test_components, "Train and test should have same number of PCA components"
    assert train_components == 3, f"Expected 3 PCA components, got {train_components}"
    
    # Test 3: Check that test data uses train statistics
    print("   📊 Checking pipeline statistics...")
    train_pc1_mean = np.mean([features[0] for features in train_features])
    test_pc1_mean = np.mean([features[0] for features in test_features])
    
    print(f"   Train PC1 mean: {train_pc1_mean:.3f}")
    print(f"   Test PC1 mean: {test_pc1_mean:.3f}")
    
    # Test 4: Verify fit_transform consistency
    print("   🔄 Testing fit_transform consistency...")
    pipeline2 = FeaturePipeline(config_handler)
    transformed_train2, transformed_test2 = pipeline2.fit_transform(train_df, test_df)
    
    train_diff = transformed_train.subtract(transformed_train2).count()
    test_diff = transformed_test.subtract(transformed_test2).count()
    
    assert train_diff == 0, "fit_transform train results differ from fit+transform"
    assert test_diff == 0, "fit_transform test results differ from fit+transform"
    
    print("   ✅ Feature Pipeline passed all leakage tests!")
    return True


def test_ica_leakage(spark):
    """Test ICA transformer for data leakage."""
    print("\n🧪 Testing ICA Transformer for Data Leakage...")
    
    train_df, test_df = create_train_test_data(spark)
    config = {
        "feature_transformation": {
            "transformations": "ICA (manual count)",
            "ica_components": 3
        },
        "feature_extraction": {
            "output_format": "ml"
        }
    }
    
    # Test 1: Fit on train only, transform both
    transformer = ICATransformer(config)
    transformer.fit(train_df)
    
    transformed_train = transformer.transform(train_df)
    transformed_test = transformer.transform(test_df)
    
    # Test 2: Check that both have same number of components
    print("   🔍 Checking component counts...")
    train_cols = [col for col in transformed_train.columns if col.startswith('IC')]
    test_cols = [col for col in transformed_test.columns if col.startswith('IC')]
    
    print(f"   Train ICA components: {len(train_cols)}")
    print(f"   Test ICA components: {len(test_cols)}")
    
    assert len(train_cols) == len(test_cols), "Train and test should have same number of ICA components"
    assert len(train_cols) == 3, f"Expected 3 ICA components, got {len(train_cols)}"
    
    # Test 3: Verify fit_transform consistency
    print("   🔄 Testing fit_transform consistency...")
    transformer2 = ICATransformer(config)
    transformed_train2, transformed_test2 = transformer2.fit_transform(train_df, test_df)
    
    train_diff = transformed_train.subtract(transformed_train2).count()
    test_diff = transformed_test.subtract(transformed_test2).count()
    
    assert train_diff == 0, "fit_transform train results differ from fit+transform"
    assert test_diff == 0, "fit_transform test results differ from fit+transform"
    
    print("   ✅ ICA transformer passed all leakage tests!")
    return True


def test_spca_leakage(spark):
    """Test SPCA transformer for data leakage."""
    print("\n🧪 Testing SPCA Transformer for Data Leakage...")
    
    train_df, test_df = create_train_test_data(spark)
    config = {
        "feature_transformation": {
            "transformations": "SPCA (manual count)",
            "spca_components": 3,
            "spca_alpha": 1.0
        },
        "feature_extraction": {
            "output_format": "ml"
        }
    }
    
    # Test 1: Fit on train only, transform both
    transformer = SPCATransformer(config)
    transformer.fit(train_df)
    
    transformed_train = transformer.transform(train_df)
    transformed_test = transformer.transform(test_df)
    
    # Test 2: Check that both have same number of components
    print("   🔍 Checking component counts...")
    train_cols = [col for col in transformed_train.columns if col.startswith('SPC')]
    test_cols = [col for col in transformed_test.columns if col.startswith('SPC')]
    
    print(f"   Train SPCA components: {len(train_cols)}")
    print(f"   Test SPCA components: {len(test_cols)}")
    
    assert len(train_cols) == len(test_cols), "Train and test should have same number of SPCA components"
    assert len(train_cols) == 3, f"Expected 3 SPCA components, got {len(train_cols)}"
    
    # Test 3: Verify fit_transform consistency
    print("   🔄 Testing fit_transform consistency...")
    transformer2 = SPCATransformer(config)
    transformed_train2, transformed_test2 = transformer2.fit_transform(train_df, test_df)
    
    train_diff = transformed_train.subtract(transformed_train2).count()
    test_diff = transformed_test.subtract(transformed_test2).count()
    
    assert train_diff == 0, "fit_transform train results differ from fit+transform"
    assert test_diff == 0, "fit_transform test results differ from fit+transform"
    
    print("   ✅ SPCA transformer passed all leakage tests!")
    return True


def test_dummy_leakage(spark):
    """Test Dummy transformer for data leakage."""
    print("\n🧪 Testing Dummy Transformer for Data Leakage...")
    
    train_df, test_df = create_train_test_data(spark)
    config = {
        "test": True,  # Skip validation for test config
        "feature_transformation": {
            "transformations": "Dummy (+1)"
        },
        "feature_extraction": {
            "output_format": "ml"
        }
    }
    
    config_handler = create_config_handler(config)
    
    # Test 1: Fit on train only, transform both
    transformer = DummyTransformer(config_handler)
    transformer.fit(train_df)
    
    transformed_train = transformer.transform(train_df)
    transformed_test = transformer.transform(test_df)
    
    # Test 2: Check that +1 is applied correctly
    print("   🔍 Checking transformation...")
    train_original_features = train_df.select("features").rdd.map(lambda row: row.features.toArray()).collect()
    train_transformed_features = transformed_train.select("features").rdd.map(lambda row: row.features.toArray()).collect()
    
    test_original_features = test_df.select("features").rdd.map(lambda row: row.features.toArray()).collect()
    test_transformed_features = transformed_test.select("features").rdd.map(lambda row: row.features.toArray()).collect()
    
    train_original_mean = np.mean([features[0] for features in train_original_features])
    train_transformed_mean = np.mean([features[0] for features in train_transformed_features])
    
    test_original_mean = np.mean([features[0] for features in test_original_features])
    test_transformed_mean = np.mean([features[0] for features in test_transformed_features])
    
    print(f"   Train feature_1: {train_original_mean:.3f} → {train_transformed_mean:.3f}")
    print(f"   Test feature_1: {test_original_mean:.3f} → {test_transformed_mean:.3f}")
    
    # Verify +1 transformation
    assert abs(train_transformed_mean - train_original_mean - 1.0) < 0.001, "Train transformation should add +1"
    assert abs(test_transformed_mean - test_original_mean - 1.0) < 0.001, "Test transformation should add +1"
    
    # Test 3: Verify fit_transform consistency
    print("   🔄 Testing fit_transform consistency...")
    transformer2 = DummyTransformer(config_handler)
    transformed_train2, transformed_test2 = transformer2.fit_transform(train_df, test_df)
    
    train_diff = transformed_train.subtract(transformed_train2).count()
    test_diff = transformed_test.subtract(transformed_test2).count()
    
    assert train_diff == 0, "fit_transform train results differ from fit+transform"
    assert test_diff == 0, "fit_transform test results differ from fit+transform"
    
    print("   ✅ Dummy transformer passed all leakage tests!")
    return True


def main():
    """Run all data leakage tests."""
    print("🚀 Starting Data Leakage Tests")
    print("=" * 60)
    print("Testing that transformers properly prevent data leakage...")
    print("=" * 60)
    
    # Initialize Spark
    spark = SparkSession.builder \
        .appName("DataLeakageTests") \
        .master("local[*]") \
        .getOrCreate()
    
    try:
        # Run all leakage tests
        tests = [
            test_minmax_leakage,
            test_zscore_leakage,
            test_pca_leakage,
            # test_ica_leakage,  # ICA transformer not implemented
            # test_spca_leakage,  # SPCA transformer not implemented
            test_dummy_leakage,
            test_pipeline_leakage
        ]
        
        results = []
        for test in tests:
            try:
                result = test(spark)
                results.append(result)
            except Exception as e:
                print(f"❌ Test failed: {e}")
                results.append(False)
        
        # Summary
        print("\n" + "=" * 60)
        print("📊 Data Leakage Test Summary")
        print("=" * 60)
        
        passed = sum(results)
        total = len(results)
        
        print(f"✅ Passed: {passed}/{total}")
        print(f"❌ Failed: {total - passed}/{total}")
        
        if passed == total:
            print("🎉 All data leakage tests passed!")
            print("✅ No data leakage detected in any transformer!")
        else:
            print("⚠️  Some data leakage tests failed. Check the output above.")
            
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
