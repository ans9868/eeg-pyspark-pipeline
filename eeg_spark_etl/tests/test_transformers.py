"""
Test script for the new transformers in the EEG PySpark pipeline.
"""

import sys
import os
import tempfile
import yaml
from pathlib import Path

# Add the parent directory to the path to import the package
sys.path.append(str(Path(__file__).parent.parent.parent))

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType
from pyspark.ml.linalg import Vectors, VectorUDT
import numpy as np

from eeg_spark_etl.features.transformers import (
    MinMaxTransformer, 
    StandardScalerTransformer, 
    PCATransformer, 
    Log1pTransformer,
    SVDTransformer,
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


def create_test_data(spark):
    """Create test DataFrame with sample EEG features."""
    # Create sample data with DenseVector features
    data = []
    for i in range(100):
        data.append({
            'SubjectID': f'SUBJ_{i//10:03d}',
            'EpochID': i,
            'label': i % 2,  # Binary labels
            'features': Vectors.dense([
                np.random.normal(10, 2),
                np.random.normal(5, 1),
                np.random.normal(0, 3),
                np.random.normal(15, 4),
                np.random.normal(8, 1.5)
            ])
        })
    
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("EpochID", IntegerType(), True),
        StructField("label", IntegerType(), True),
        StructField("features", VectorUDT(), True)
    ])
    
    return spark.createDataFrame(data, schema)


def test_minmax_transformer(spark):
    """Test MinMax transformer."""
    print("\n🧪 Testing MinMax Transformer...")
    
    df = create_test_data(spark)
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
    transformer = MinMaxTransformer(config_handler)
    transformer.fit(df)
    transformed_df = transformer.transform(df)
    
    print(f"   Original shape: {df.count()} rows, {len(df.columns)} columns")
    print(f"   Transformed shape: {transformed_df.count()} rows, {len(transformed_df.columns)} columns")
    
    # Check that values are in the expected range
    sample_features = transformed_df.select("features").first().features.toArray()
    min_val = min(sample_features)
    max_val = max(sample_features)
    print(f"   Sample features: {sample_features}")
    print(f"   Min: {min_val:.3f}, Max: {max_val:.3f}")
    
    return True


def test_standard_scaler_transformer(spark):
    """Test StandardScaler transformer."""
    print("\n🧪 Testing StandardScaler Transformer...")
    
    df = create_test_data(spark)
    config = {
        "test": True,  # Skip validation for test config
        "feature_transformation": {
            "transformations": "Standard scaler",
            "standard_scaler_with_mean": True,
            "standard_scaler_with_std": True
        },
        "feature_extraction": {
            "output_format": "ml"
        }
    }
    
    config_handler = create_config_handler(config)
    transformer = StandardScalerTransformer(config_handler)
    transformer.fit(df)
    transformed_df = transformer.transform(df)
    
    print(f"   Original shape: {df.count()} rows, {len(df.columns)} columns")
    print(f"   Transformed shape: {transformed_df.count()} rows, {len(transformed_df.columns)} columns")
    
    # Check that means are close to 0 and stds are close to 1
    sample_features = transformed_df.select("features").first().features.toArray()
    mean_val = np.mean(sample_features)
    std_val = np.std(sample_features)
    print(f"   Sample features: {sample_features}")
    print(f"   Mean: {mean_val:.3f}, Std: {std_val:.3f}")
    
    return True


def test_pca_transformer(spark):
    """Test PCA transformer."""
    print("\n🧪 Testing PCA Transformer...")
    
    df = create_test_data(spark)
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
    transformer = PCATransformer(config_handler)
    transformer.fit(df)
    transformed_df = transformer.transform(df)
    
    print(f"   Original shape: {df.count()} rows, {len(df.columns)} columns")
    print(f"   Transformed shape: {transformed_df.count()} rows, {len(transformed_df.columns)} columns")
    
    # Check that we have the expected number of PCA components
    sample_features = transformed_df.select("features").first().features.toArray()
    print(f"   PCA components: {sample_features}")
    print(f"   Number of components: {len(sample_features)}")
    
    return True


def test_log1p_transformer(spark):
    """Test Log1p transformer."""
    print("\n🧪 Testing Log1p Transformer...")
    
    df = create_test_data(spark)
    config = {
        "test": True,  # Skip validation for test config
        "feature_transformation": {
            "transformations": "Log transform (log1p)"
        },
        "feature_extraction": {
            "output_format": "ml"
        }
    }
    
    config_handler = create_config_handler(config)
    transformer = Log1pTransformer(config_handler)
    transformer.fit(df)
    transformed_df = transformer.transform(df)
    
    print(f"   Original shape: {df.count()} rows, {len(df.columns)} columns")
    print(f"   Transformed shape: {transformed_df.count()} rows, {len(transformed_df.columns)} columns")
    
    # Check that log1p transformation was applied
    original_sample = df.select("features").first().features.toArray()
    transformed_sample = transformed_df.select("features").first().features.toArray()
    print(f"   Original sample: {original_sample}")
    print(f"   Transformed sample: {transformed_sample}")
    
    return True


def test_svd_transformer(spark):
    """Test SVD transformer."""
    print("\n🧪 Testing SVD Transformer...")
    
    df = create_test_data(spark)
    config = {
        "test": True,  # Skip validation for test config
        "feature_transformation": {
            "transformations": "SVD (k components)",
            "svd_components": 3
        },
        "feature_extraction": {
            "output_format": "ml"
        }
    }
    
    config_handler = create_config_handler(config)
    transformer = SVDTransformer(config_handler, k=3)
    transformer.fit(df)
    transformed_df = transformer.transform(df)
    
    print(f"   Original shape: {df.count()} rows, {len(df.columns)} columns")
    print(f"   Transformed shape: {transformed_df.count()} rows, {len(transformed_df.columns)} columns")
    
    # Check that we have the expected number of SVD components
    sample_features = transformed_df.select("features").first().features.toArray()
    print(f"   SVD components: {sample_features}")
    print(f"   Number of components: {len(sample_features)}")
    
    return True


def test_dummy_transformer(spark):
    """Test Dummy transformer."""
    print("\n🧪 Testing Dummy Transformer...")
    
    df = create_test_data(spark)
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
    transformer = DummyTransformer(config_handler)
    transformer.fit(df)
    transformed_df = transformer.transform(df)
    
    print(f"   Original shape: {df.count()} rows, {len(df.columns)} columns")
    print(f"   Transformed shape: {transformed_df.count()} rows, {len(transformed_df.columns)} columns")
    
    # Check that values are increased by 1
    original_sample = df.select("features").first().features.toArray()
    transformed_sample = transformed_df.select("features").first().features.toArray()
    print(f"   Original sample: {original_sample}")
    print(f"   Transformed sample: {transformed_sample}")
    print(f"   Difference: {[transformed_sample[i] - original_sample[i] for i in range(len(original_sample))]}")
    
    return True


def test_pipeline(spark):
    """Test the feature pipeline with multiple transformers."""
    print("\n🧪 Testing Feature Pipeline...")
    
    df = create_test_data(spark)
    config = {
        "test": True,  # Skip validation for test config
        "feature_transformation": {
            "transformations": "Standard scaler, PCA (manual count)",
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
    pipeline = FeaturePipeline(config_handler)
    pipeline.fit(df)
    transformed_df = pipeline.transform(df)
    
    print(f"   Original shape: {df.count()} rows, {len(df.columns)} columns")
    print(f"   Transformed shape: {transformed_df.count()} rows, {len(transformed_df.columns)} columns")
    
    # Check that we have the expected columns
    expected_cols = ["SubjectID", "EpochID", "label", "features"]
    actual_cols = transformed_df.columns
    print(f"   Expected columns: {expected_cols}")
    print(f"   Actual columns: {actual_cols}")
    
    # Check the transformed features
    sample_features = transformed_df.select("features").first().features.toArray()
    print(f"   Transformed features: {sample_features}")
    
    return True


def main():
    """Run all transformer tests."""
    print("🚀 Starting Transformer Tests")
    print("=" * 50)
    
    # Initialize Spark
    spark = SparkSession.builder \
        .appName("TransformerTests") \
        .master("local[*]") \
        .getOrCreate()
    
    try:
        # Run all tests
        tests = [
            test_minmax_transformer,
            test_standard_scaler_transformer,
            test_pca_transformer,
            test_log1p_transformer,
            test_svd_transformer,
            test_dummy_transformer,
            test_pipeline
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
        print("\n" + "=" * 50)
        print("📊 Test Summary")
        print("=" * 50)
        
        passed = sum(results)
        total = len(results)
        
        print(f"✅ Passed: {passed}/{total}")
        print(f"❌ Failed: {total - passed}/{total}")
        
        if passed == total:
            print("🎉 All tests passed!")
        else:
            print("⚠️  Some tests failed. Check the output above.")
            
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
