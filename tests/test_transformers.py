#!/usr/bin/env python3
"""
Comprehensive test suite for EEG PySpark transformers.
"""

import sys
import numpy as np
import tempfile
import yaml
from pathlib import Path
from pyspark.sql.types import StructType, StructField, StringType
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.sql import Row, SparkSession

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent))

from eeg_spark_etl.features.transformers.standard_scaler_transformer import StandardScalerTransformer
from eeg_spark_etl.features.transformers.log1p_transformer import Log1pTransformer
from eeg_spark_etl.features.transformers.pipeline_transformer import TrainTestSplitManager
from config_handler import UnifiedConfigHandler


def create_spark_session():
    """Create a Spark session for testing."""
    return SparkSession.builder \
        .appName("TransformerTest") \
        .master("local[1]") \
        .getOrCreate()


def create_config_handler(config_dict):
    """Create a UnifiedConfigHandler from a config dictionary."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config_dict, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    return UnifiedConfigHandler(temp_config_path)


def create_transformer_config():
    """Configuration for StandardScaler transformer."""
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


def create_sample_transformer_data(spark):
    """Create sample data for transformer testing using MNE data."""
    # Create sample data with DenseVector features
    data = []
    for i in range(20):
        # Create features with different scales to test scaling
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
    """Test transformer initialization."""
    print("🧪 Testing StandardScaler initialization...")
    
    transformer_config = create_transformer_config()
    config_handler = create_config_handler(transformer_config)
    transformer = StandardScalerTransformer(config_handler)
    
    assert transformer is not None
    assert len(transformer.train_subjects_used_in_fit) == 0
    print("✅ StandardScaler initialization test passed")


def test_standard_scaler_validation_analysis_format():
    """Test that transformer raises error for analysis format."""
    print("🧪 Testing StandardScaler validation for analysis format...")
    
    config = create_transformer_config()
    config["feature_extraction"]["output_format"] = "analysis"
    config_handler = create_config_handler(config)
    
    try:
        StandardScalerTransformer(config_handler)
        assert False, "Should have raised ValueError for analysis format"
    except ValueError as e:
        assert "analysis format" in str(e).lower()
        print("✅ StandardScaler validation test passed")


def test_standard_scaler_fit():
    """Test transformer fitting process."""
    print("🧪 Testing StandardScaler fit...")
    
    spark = create_spark_session()
    transformer_data = create_sample_transformer_data(spark)
    transformer_config = create_transformer_config()
    
    # Set up split manager
    config_handler = create_config_handler(transformer_config)
    split_manager = TrainTestSplitManager(config_handler)
    transformer = StandardScalerTransformer(config_handler)
    transformer.set_split_manager(split_manager)
    
    # Fit the transformer
    fitted_transformer = transformer.fit(transformer_data)
    
    assert fitted_transformer is not None
    assert len(fitted_transformer.train_subjects_used_in_fit) > 0
    print("✅ StandardScaler fit test passed")


def test_standard_scaler_transform():
    """Test transformer transformation process."""
    print("🧪 Testing StandardScaler transform...")
    
    spark = create_spark_session()
    transformer_data = create_sample_transformer_data(spark)
    transformer_config = create_transformer_config()
    
    # Set up split manager
    config_handler = create_config_handler(transformer_config)
    split_manager = TrainTestSplitManager(config_handler)
    transformer = StandardScalerTransformer(config_handler)
    transformer.set_split_manager(split_manager)
    
    # Fit and transform
    fitted_transformer = transformer.fit(transformer_data)
    transformed_df = fitted_transformer.transform(transformer_data)
    
    assert transformed_df is not None
    assert transformed_df.count() == transformer_data.count()
    
    # Check that some transformations occurred
    original_row = transformer_data.collect()[0]
    transformed_row = transformed_df.collect()[0]
    assert not np.array_equal(transformed_row.features.toArray(), original_row.features.toArray())
    print("✅ StandardScaler transform test passed")


def test_standard_scaler_statistical_properties():
    """Test that transformer produces correct statistical properties."""
    print("🧪 Testing StandardScaler statistical properties...")
    
    spark = create_spark_session()
    transformer_data = create_sample_transformer_data(spark)
    transformer_config = create_transformer_config()
    
    # Set up split manager
    config_handler = create_config_handler(transformer_config)
    split_manager = TrainTestSplitManager(config_handler)
    transformer = StandardScalerTransformer(config_handler)
    transformer.set_split_manager(split_manager)
    
    # Fit and transform
    fitted_transformer = transformer.fit(transformer_data)
    transformed_df = fitted_transformer.transform(transformer_data)
    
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
    """Test transformer with different configuration options."""
    print("🧪 Testing StandardScaler with different config options...")
    
    spark = create_spark_session()
    transformer_data = create_sample_transformer_data(spark)
    
    # Test with different scaling options
    config = create_transformer_config()
    config["feature_transformation"]["standard_scaler_with_mean"] = False
    config["feature_transformation"]["standard_scaler_with_std"] = False
    
    config_handler = create_config_handler(config)
    transformer = StandardScalerTransformer(config_handler)
    split_manager = TrainTestSplitManager(config_handler)
    transformer.set_split_manager(split_manager)
    
    fitted_transformer = transformer.fit(transformer_data)
    transformed_df = fitted_transformer.transform(transformer_data)
    
    assert transformed_df.count() == transformer_data.count()
    print("✅ StandardScaler config options test passed")


def test_standard_scaler_no_split_manager():
    """Test transformer without split manager (transforms all data)."""
    print("🧪 Testing StandardScaler without split manager...")
    
    spark = create_spark_session()
    transformer_data = create_sample_transformer_data(spark)
    transformer_config = create_transformer_config()
    
    config_handler = create_config_handler(transformer_config)
    transformer = StandardScalerTransformer(config_handler)
    # Don't set split manager - should transform all data
    
    fitted_transformer = transformer.fit(transformer_data)
    transformed_df = fitted_transformer.transform(transformer_data)
    
    # Check that transformations occurred
    original_row = transformer_data.collect()[0]
    transformed_row = transformed_df.collect()[0]
    assert not np.array_equal(transformed_row.features.toArray(), original_row.features.toArray())
    print("✅ StandardScaler no split manager test passed")


def test_standard_scaler_validation_errors():
    """Test transformer validation and error handling."""
    print("🧪 Testing StandardScaler validation errors...")
    
    spark = create_spark_session()
    transformer_data = create_sample_transformer_data(spark)
    transformer_config = create_transformer_config()
    
    # Test with invalid data
    empty_df = spark.createDataFrame([], transformer_data.schema)
    
    config_handler = create_config_handler(transformer_config)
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


def create_log1p_config():
    """Configuration for Log1p transformer."""
    project_root = Path(__file__).parent.parent.parent
    
    return {
        "test": True,  # Skip validation for test config
        "feature_extraction": {
            "output_format": "ml"
        },
        "feature_transformation": {
            "transformations": "Log1p"
        },
        "data_leakage_prevention": {
            "strategy": "1 test/1 train split (inter subject split) with transforms applied to training set only (faster, single split)",
            "single_split_method": "Manually select test subjects and provide full paths",
            "test_subjects_count": 1,
            "test_subjects_paths": [str(project_root / 'tests' / 'test_eeg_data' / 'sub-003_task-eyesclosed_eeg.set')]
        },
        "data_input": {
            "groups": {
                "control": [
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-001_task-eyesclosed_eeg.set'), 
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-002_task-eyesclosed_eeg.set'), 
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-003_task-eyesclosed_eeg.set')
                ],
                "patient": [
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-004_task-eyesclosed_eeg.set')
                ]
            }
        }
    }


def test_log1p_initialization():
    """Test Log1p transformer initialization."""
    print("🧪 Testing Log1p initialization...")
    
    log1p_config = create_log1p_config()
    config_handler = create_config_handler(log1p_config)
    transformer = Log1pTransformer(config_handler)
    
    assert transformer is not None
    assert len(transformer.train_subjects_used_in_fit) == 0
    print("✅ Log1p initialization test passed")


def test_log1p_fit_and_transform():
    """Test Log1p transformer fit and transform process."""
    print("🧪 Testing Log1p fit and transform...")
    
    spark = create_spark_session()
    log1p_data = create_sample_transformer_data(spark)
    log1p_config = create_log1p_config()
    
    # Set up split manager
    config_handler = create_config_handler(log1p_config)
    split_manager = TrainTestSplitManager(config_handler)
    transformer = Log1pTransformer(config_handler)
    transformer.set_split_manager(split_manager)
    
    # Fit and transform
    fitted_transformer = transformer.fit(log1p_data)
    transformed_data = fitted_transformer.transform(log1p_data)
    
    assert transformed_data is not None
    assert transformed_data.count() == log1p_data.count()
    print("✅ Log1p fit and transform test passed")


def test_log1p_mathematical_correctness():
    """Test that Log1p transformation is mathematically correct."""
    print("🧪 Testing Log1p mathematical correctness...")
    
    spark = create_spark_session()
    log1p_data = create_sample_transformer_data(spark)
    log1p_config = create_log1p_config()
    
    # Set up split manager
    config_handler = create_config_handler(log1p_config)
    split_manager = TrainTestSplitManager(config_handler)
    transformer = Log1pTransformer(config_handler)
    transformer.set_split_manager(split_manager)
    
    # Fit and transform
    fitted_transformer = transformer.fit(log1p_data)
    transformed_data = fitted_transformer.transform(log1p_data)
    
    # Check mathematical correctness: log1p(x) = log(1 + x)
    original_rows = log1p_data.collect()
    transformed_rows = transformed_data.collect()
    
    for orig, trans in zip(original_rows, transformed_rows):
        if orig.SubjectID in split_manager.get_train_subjects():
            expected_features = np.log1p(orig.features.toArray())
            actual_features = trans.features.toArray()
            are_equal = np.allclose(expected_features, actual_features, atol=1e-10)
            assert are_equal, f"Log1p transformation incorrect for {trans.SubjectID}"
    
    print("✅ Log1p mathematical correctness test passed")


def test_log1p_test_subjects_unchanged():
    """Test that test subjects remain unchanged."""
    print("🧪 Testing Log1p test subjects unchanged...")
    
    spark = create_spark_session()
    log1p_data = create_sample_transformer_data(spark)
    log1p_config = create_log1p_config()
    
    # Set up split manager
    config_handler = create_config_handler(log1p_config)
    split_manager = TrainTestSplitManager(config_handler)
    transformer = Log1pTransformer(config_handler)
    transformer.set_split_manager(split_manager)
    
    # Fit and transform
    fitted_transformer = transformer.fit(log1p_data)
    transformed_data = fitted_transformer.transform(log1p_data)
    
    # Check that test subjects are unchanged
    test_subjects = split_manager.get_test_subjects()
    original_rows = {row.SubjectID: row for row in log1p_data.collect()}
    transformed_rows = {row.SubjectID: row for row in transformed_data.collect()}
    
    for test_subject in test_subjects:
        if test_subject in original_rows and test_subject in transformed_rows:
            orig_features = original_rows[test_subject].features.toArray()
            trans_features = transformed_rows[test_subject].features.toArray()
            assert np.array_equal(orig_features, trans_features), f"Test subject {test_subject} was changed"
    
    print("✅ Log1p test subjects unchanged test passed")


def create_split_config():
    """Configuration for train/test split."""
    project_root = Path(__file__).parent.parent.parent
    
    return {
        "test": True,  # Skip validation for test config
        "feature_extraction": {
            "output_format": "ml"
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
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-003_task-eyesclosed_eeg.set')
                ],
                "patient": [
                    str(project_root / 'tests' / 'test_eeg_data' / 'sub-004_task-eyesclosed_eeg.set')
                ]
            }
        }
    }


def test_split_manager_initialization():
    """Test split manager initialization."""
    print("🧪 Testing TrainTestSplitManager initialization...")
    
    split_config = create_split_config()
    config_handler = create_config_handler(split_config)
    split_manager = TrainTestSplitManager(config_handler)
    
    assert split_manager is not None
    assert split_manager.test_subjects is not None
    print("✅ TrainTestSplitManager initialization test passed")


def test_split_manager_get_train_subjects():
    """Test getting train subjects."""
    print("🧪 Testing TrainTestSplitManager get_train_subjects...")
    
    split_config = create_split_config()
    config_handler = create_config_handler(split_config)
    split_manager = TrainTestSplitManager(config_handler)
    train_subjects = split_manager.get_train_subjects()
    
    # Should include all subjects except test subjects
    expected_train_subjects = [
        "sub-001_task-eyesclosed_eeg.set",
        "sub-002_task-eyesclosed_eeg.set"
    ]
    
    assert set(train_subjects) == set(expected_train_subjects)
    print("✅ TrainTestSplitManager get_train_subjects test passed")


def test_split_manager_get_test_subjects():
    """Test getting test subjects."""
    print("🧪 Testing TrainTestSplitManager get_test_subjects...")
    
    split_config = create_split_config()
    config_handler = create_config_handler(split_config)
    split_manager = TrainTestSplitManager(config_handler)
    test_subjects = split_manager.get_test_subjects()
    
    expected_test_subjects = [
        "sub-003_task-eyesclosed_eeg.set",
        "sub-004_task-eyesclosed_eeg.set"
    ]
    
    assert set(test_subjects) == set(expected_test_subjects)
    print("✅ TrainTestSplitManager get_test_subjects test passed")


def main():
    """Run all tests."""
    print("🚀 Starting EEG PySpark Transformer Tests")
    print("=" * 60)
    
    try:
        # StandardScaler tests
        test_standard_scaler_initialization()
        test_standard_scaler_validation_analysis_format()
        test_standard_scaler_fit()
        test_standard_scaler_transform()
        test_standard_scaler_statistical_properties()
        test_standard_scaler_config_options()
        test_standard_scaler_no_split_manager()
        test_standard_scaler_validation_errors()
        
        # Log1p tests
        test_log1p_initialization()
        test_log1p_fit_and_transform()
        test_log1p_mathematical_correctness()
        test_log1p_test_subjects_unchanged()
        
        # Split manager tests
        test_split_manager_initialization()
        test_split_manager_get_train_subjects()
        test_split_manager_get_test_subjects()
        
        print("\n" + "=" * 60)
        print("🎉 All tests passed successfully!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()