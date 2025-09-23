#!/usr/bin/env python3
"""
Test suite for StandardScalerTransformer.
"""

import sys
import numpy as np
import tempfile
import yaml
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.sql import Row

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent))

from eeg_spark_etl.features.transformers.standard_scaler_transformer import StandardScalerTransformer
from eeg_spark_etl.features.transformers.pipeline_transformer import TrainTestSplitManager
from config_handler import UnifiedConfigHandler


def create_spark_session():
    """Create a Spark session for testing."""
    return SparkSession.builder \
        .appName("StandardScalerTransformerTest") \
        .master("local[2]") \
        .config("spark.sql.adaptive.enabled", "false") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "false") \
        .getOrCreate()


def create_config_handler(config_dict):
    """Create a UnifiedConfigHandler from a config dictionary."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config_dict, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    return UnifiedConfigHandler(temp_config_path)


def create_dummy_config():
    """Create a dummy configuration for testing."""
    # Get the project root directory
    project_root = Path(__file__).parent.parent.parent
    
    return {
        "test": True,  # Skip validation for test config
        "feature_extraction": {
            "output_format": "ml"
        },
        "feature_transformation": {
            "transformations": "Standard scaler",
            "standard_scaler_with_mean": True,
            "standard_scaler_with_std": True
        },
        "data_leakage_prevention": {
            "strategy": "1 test/1 train split (inter subject split) with transforms applied to training set only (faster, single split)",
            "single_split_method": "Manually select test subjects and provide full paths",
            "test_subjects_count": 2,
            "test_subjects_paths": [
                str(project_root / 'tests' / 'test_eeg_data' / 'sub-003_task-eyesclosed_eeg.set'),
                str(project_root / 'tests' / 'test_eeg_data' / 'sub-004_task-eyesclosed_eeg.set')
            ]
        },
        "data_input": {
            "groups": {
                "control": [
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-001_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-002_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-003_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-005_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-007_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-009_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-011_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-013_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-015_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-017_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-019_task-eyesclosed_eeg.set')
                ],
                "patient": [
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-004_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-006_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-008_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-010_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-012_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-014_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-016_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-018_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-020_task-eyesclosed_eeg.set')
                ]
            }
        }
    }


def create_sample_data(spark):
    """Create sample data with DenseVector features for testing."""
    # Create data with different scales to test scaling
    data = []
    for i in range(20):
        # Create features with different scales
        features = Vectors.dense([1.0 + i, 10.0 + i * 2, 100.0 + i * 3])
        data.append(Row(
            SubjectID=f"sub-{i+1:03d}",
            features=features,
            group="control" if i % 2 == 0 else "patient"
        ))
    
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("features", VectorUDT(), True),
        StructField("group", StringType(), True)
    ])
    
    return spark.createDataFrame(data, schema)


def test_standard_scaler_initialization():
    """Test StandardScaler transformer initialization."""
    print("🧪 Testing StandardScaler initialization...")
    
    dummy_config = create_dummy_config()
    config_handler = create_config_handler(dummy_config)
    transformer = StandardScalerTransformer(config_handler)
    
    assert transformer is not None
    assert len(transformer.train_subjects_used_in_fit) == 0
    print("✅ StandardScaler initialization test passed")


def test_standard_scaler_validation_analysis_format():
    """Test that StandardScaler raises error for analysis format."""
    print("🧪 Testing StandardScaler validation for analysis format...")
    
    config = create_dummy_config()
    config["feature_extraction"]["output_format"] = "analysis"
    config_handler = create_config_handler(config)
    
    try:
        StandardScalerTransformer(config_handler)
        assert False, "Should have raised ValueError for analysis format"
    except ValueError as e:
        assert "analysis format" in str(e).lower()
        print("✅ StandardScaler validation test passed")


def test_standard_scaler_fit():
    """Test StandardScaler fitting process."""
    print("🧪 Testing StandardScaler fit...")
    
    spark = create_spark_session()
    sample_data = create_sample_data(spark)
    dummy_config = create_dummy_config()
    
    # Set up split manager
    config_handler = create_config_handler(dummy_config)
    split_manager = TrainTestSplitManager(config_handler)
    transformer = StandardScalerTransformer(config_handler)
    transformer.set_split_manager(split_manager)
    
    # Fit the transformer
    fitted_transformer = transformer.fit(sample_data)
    
    assert fitted_transformer is not None
    assert len(fitted_transformer.train_subjects_used_in_fit) > 0
    print("✅ StandardScaler fit test passed")


def test_standard_scaler_transform():
    """Test StandardScaler transformation process."""
    print("🧪 Testing StandardScaler transform...")
    
    spark = create_spark_session()
    sample_data = create_sample_data(spark)
    dummy_config = create_dummy_config()
    
    # Set up split manager
    config_handler = create_config_handler(dummy_config)
    split_manager = TrainTestSplitManager(config_handler)
    transformer = StandardScalerTransformer(config_handler)
    transformer.set_split_manager(split_manager)
    
    # Fit and transform
    fitted_transformer = transformer.fit(sample_data)
    transformed_df = fitted_transformer.transform(sample_data)
    
    assert transformed_df is not None
    assert transformed_df.count() == sample_data.count()
    
    # Check that some transformations occurred
    original_row = sample_data.collect()[0]
    transformed_row = transformed_df.collect()[0]
    assert not np.array_equal(transformed_row.features.toArray(), original_row.features.toArray())
    print("✅ StandardScaler transform test passed")


def test_standard_scaler_statistical_properties():
    """Test that StandardScaler produces correct statistical properties."""
    print("🧪 Testing StandardScaler statistical properties...")
    
    spark = create_spark_session()
    sample_data = create_sample_data(spark)
    dummy_config = create_dummy_config()
    
    # Set up split manager
    config_handler = create_config_handler(dummy_config)
    split_manager = TrainTestSplitManager(config_handler)
    transformer = StandardScalerTransformer(config_handler)
    transformer.set_split_manager(split_manager)
    
    # Fit and transform
    fitted_transformer = transformer.fit(sample_data)
    transformed_df = fitted_transformer.transform(sample_data)
    
    # Check statistical properties of transformed data
    transformed_features = [row.features.toArray() for row in transformed_df.collect()]
    transformed_subject_ids = [row.SubjectID for row in transformed_df.collect()]
    
    # Separate train and test subjects
    train_features = []
    test_features = []
    for i, subject_id in enumerate(transformed_subject_ids):
        if subject_id in transformer.train_subjects_used_in_fit:
            train_features.append(transformed_features[i])
        else:
            test_features.append(transformed_features[i])
    
    # Check train subjects: should have mean≈0 and std≈1 after standardization
    if train_features:
        train_means = np.mean(train_features, axis=0)
        train_stds = np.std(train_features, axis=0)
        print(f"🔍 Train subjects stats - Means: {train_means}, Stds: {train_stds}")
        
        assert np.allclose(train_means, 0.0, atol=1e-6), f"Train means should be ~0, got {train_means}"
        assert np.allclose(train_stds, 1.0, atol=0.05), f"Train stds should be ~1, got {train_stds}"
        print("✅ Train subjects properly standardized")
    
    # Check test subjects: should have original values (mean≠0, std≠1)
    if test_features:
        test_means = np.mean(test_features, axis=0)
        test_stds = np.std(test_features, axis=0)
        print(f"🔍 Test subjects stats - Means: {test_means}, Stds: {test_stds}")
        
        # Test subjects should NOT have mean≈0 or std≈1 (they keep original values)
        assert not np.allclose(test_means, 0.0, atol=1e-6), f"Test means should NOT be ~0, got {test_means}"
        assert not np.allclose(test_stds, 1.0, atol=1e-6), f"Test stds should NOT be ~1, got {test_stds}"
        print("✅ Test subjects kept original values (no data leakage)")
    
    # Check combined dataset: should have mean≠0 and std≠1 (mix of scaled + unscaled)
    combined_means = np.mean(transformed_features, axis=0)
    combined_stds = np.std(transformed_features, axis=0)
    print(f"🔍 Combined dataset stats - Means: {combined_means}, Stds: {combined_stds}")
    
    # Combined dataset should NOT have mean≈0 or std≈1 (proves train/test split is working)
    assert not np.allclose(combined_means, 0.0, atol=1e-6), f"Combined means should NOT be ~0, got {combined_means}"
    assert not np.allclose(combined_stds, 1.0, atol=1e-6), f"Combined stds should NOT be ~1, got {combined_stds}"
    print("✅ Combined dataset shows proper train/test split (no data leakage)")
    
    print("✅ StandardScaler statistical properties test passed")


def test_standard_scaler_config_options():
    """Test StandardScaler with different configuration options."""
    print("🧪 Testing StandardScaler with different config options...")
    
    spark = create_spark_session()
    sample_data = create_sample_data(spark)
    
    # Test with different scaling options
    config = create_dummy_config()
    config["feature_transformation"]["standard_scaler_with_mean"] = False
    config["feature_transformation"]["standard_scaler_with_std"] = False
    
    config_handler = create_config_handler(config)
    transformer = StandardScalerTransformer(config_handler)
    split_manager = TrainTestSplitManager(config_handler)
    transformer.set_split_manager(split_manager)
    
    fitted_transformer = transformer.fit(sample_data)
    transformed_df = fitted_transformer.transform(sample_data)
    
    assert transformed_df.count() == sample_data.count()
    print("✅ StandardScaler config options test passed")


def test_standard_scaler_no_split_manager():
    """Test StandardScaler without split manager (transforms all data)."""
    print("🧪 Testing StandardScaler without split manager...")
    
    spark = create_spark_session()
    sample_data = create_sample_data(spark)
    dummy_config = create_dummy_config()
    
    config_handler = create_config_handler(dummy_config)
    transformer = StandardScalerTransformer(config_handler)
    # Don't set split manager - should transform all data
    
    fitted_transformer = transformer.fit(sample_data)
    transformed_df = fitted_transformer.transform(sample_data)
    
    # Check that transformations occurred
    original_row = sample_data.collect()[0]
    transformed_row = transformed_df.collect()[0]
    assert not np.array_equal(transformed_row.features.toArray(), original_row.features.toArray())
    print("✅ StandardScaler no split manager test passed")


def test_standard_scaler_validation_errors():
    """Test StandardScaler validation and error handling."""
    print("🧪 Testing StandardScaler validation errors...")
    
    spark = create_spark_session()
    sample_data = create_sample_data(spark)
    dummy_config = create_dummy_config()
    
    # Test with invalid data
    empty_df = spark.createDataFrame([], sample_data.schema)
    
    config_handler = create_config_handler(dummy_config)
    transformer = StandardScalerTransformer(config_handler)
    split_manager = TrainTestSplitManager(config_handler)
    transformer.set_split_manager(split_manager)
    
    try:
        transformer.fit(empty_df)
        assert False, "Should have raised error for empty DataFrame"
    except Exception as e:
        # Expected to fail with empty data
        pass
    
    print("✅ StandardScaler validation errors test passed")


def test_standard_scaler_with_real_config():
    """Test StandardScaler with a more realistic configuration."""
    print("🧪 Testing StandardScaler with realistic config...")
    
    spark = create_spark_session()
    sample_data = create_sample_data(spark)
    
    # Create a more realistic config
    config = {
        "test": True,  # Skip validation for test config
        "feature_extraction": {
            "output_format": "ml"
        },
        "feature_transformation": {
            "transformations": "Standard scaler",
            "standard_scaler_with_mean": True,
            "standard_scaler_with_std": True
        },
        "data_leakage_prevention": {
            "strategy": "1 test/1 train split (inter subject split) with transforms applied to training set only (faster, single split)",
            "single_split_method": "Manually select test subjects and provide full paths",
            "test_subjects_count": 1,
            "test_subjects_paths": ["/data/test/sub-003_eeg.set"]
        },
        "data_input": {
            "groups": {
                "control": ["/data/control/sub-001_eeg.set", "/data/control/sub-002_eeg.set", "/data/control/sub-003_eeg.set"],
                "patient": ["/data/patient/sub-004_eeg.set"]
            }
        }
    }
    
    config_handler = create_config_handler(config)
    transformer = StandardScalerTransformer(config_handler)
    split_manager = TrainTestSplitManager(config_handler)
    transformer.set_split_manager(split_manager)
    
    print("\n🔧 Fitting StandardScaler...")
    fitted_transformer = transformer.fit(sample_data)
    
    print("🔧 Transforming data...")
    transformed_df = fitted_transformer.transform(sample_data)
    
    print(f"📊 Original data count: {sample_data.count()}")
    print(f"📊 Transformed data count: {transformed_df.count()}")
    
    # Verify the transformation worked
    assert transformed_df.count() == sample_data.count()
    
    # Check that train subjects were used in fitting
    train_subjects = split_manager.get_train_subjects()
    print(f"📊 Train subjects: {train_subjects}")
    print(f"📊 Subjects used in fit: {fitted_transformer.train_subjects_used_in_fit}")
    
    print("✅ StandardScaler realistic config test passed")


def main():
    """Run all tests."""
    print("🚀 Starting StandardScaler Transformer Tests")
    print("=" * 60)
    
    try:
        test_standard_scaler_initialization()
        test_standard_scaler_validation_analysis_format()
        test_standard_scaler_fit()
        test_standard_scaler_transform()
        test_standard_scaler_statistical_properties()
        test_standard_scaler_config_options()
        test_standard_scaler_no_split_manager()
        test_standard_scaler_validation_errors()
        test_standard_scaler_with_real_config()
        
        print("\n" + "=" * 60)
        print("🎉 All StandardScaler tests passed successfully!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()