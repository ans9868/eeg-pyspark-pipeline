"""
Test suite for StandardScalerTransformer.
"""

import sys
from pathlib import Path

# Try to import pytest, but don't fail if it's not available
try:
    import pytest
    HAS_PYTEST = True
except ImportError:
    HAS_PYTEST = False
    # Create a simple mock for pytest decorators
    class MockPytest:
        @staticmethod
        def fixture(*args, **kwargs):
            def decorator(func):
                return func
            return decorator

        @staticmethod
        def mark(*args, **kwargs):
            def decorator(func):
                return func
            return decorator

    pytest = MockPytest()
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.sql import Row

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent))

from eeg_spark_etl.features.transformers.standard_scaler_transformer import StandardScalerTransformer
from eeg_spark_etl.features.transformers.pipeline_transformer import TrainTestSplitManager


@pytest.fixture(scope="module")
def spark():
    """Create a Spark session for testing."""
    spark = SparkSession.builder \
        .appName("StandardScalerTransformerTest") \
        .master("local[2]") \
        .config("spark.sql.adaptive.enabled", "false") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "false") \
        .getOrCreate()
    
    yield spark
    spark.stop()


@pytest.fixture
def dummy_config():
    """Create a dummy configuration for testing."""
    from pathlib import Path
    project_root = Path(__file__).parent.parent.parent
    
    return {
        "feature_extraction": {
            "output_format": "ml"
        },
        "feature_transformation": {
            "transformations": "Standard scaler",
            "standard_scaler_with_mean": True,
            "standard_scaler_with_std": True
        },
        "data_leakage_prevention": {
            "strategy": "1 test/1 train split with transforms applied to training set only",
            "single_split_method": "Manually select test subjects and provide full paths",
            "test_subjects_count": 2,
            "test_subjects_paths": [
                str(project_root / 'tests' / 'test_data' / 'sub-003_task-eyesclosed_eeg.set'),
                str(project_root / 'tests' / 'test_data' / 'sub-004_task-eyesclosed_eeg.set')
            ]
        },
        "data_input": {
            "groups": {
                "control": [
                    str(project_root / 'tests' / 'test_data' / 'sub-001_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_data' / 'sub-002_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_data' / 'sub-003_task-eyesclosed_eeg.set')
                ],
                "patient": [
                    str(project_root / 'tests' / 'test_data' / 'sub-004_task-eyesclosed_eeg.set')
                ]
            }
        }
    }


@pytest.fixture
def sample_data(spark):
    """Create sample data with DenseVector features for testing."""
    # Define schema with DenseVector features
    schema = StructType([
        StructField("SubjectID", StringType(), False),
        StructField("EpochID", StringType(), False),
        StructField("Group", StringType(), True),
        StructField("features", VectorUDT(), False)
    ])
    
    # Create sample data with known statistical properties
    # Train subjects: sub-001, sub-002
    # Test subjects: sub-003, sub-004
    sample_rows = [
        # Train subjects - Group 1 (control)
        Row(SubjectID="sub-001", EpochID="0", Group="control", 
            features=Vectors.dense([1.0, 2.0, 3.0, 4.0])),
        Row(SubjectID="sub-001", EpochID="1", Group="control", 
            features=Vectors.dense([2.0, 3.0, 4.0, 5.0])),
        Row(SubjectID="sub-002", EpochID="0", Group="control", 
            features=Vectors.dense([3.0, 4.0, 5.0, 6.0])),
        Row(SubjectID="sub-002", EpochID="1", Group="control", 
            features=Vectors.dense([4.0, 5.0, 6.0, 7.0])),
        
        # Test subjects (should remain unchanged)
        Row(SubjectID="sub-003", EpochID="0", Group="control", 
            features=Vectors.dense([10.0, 11.0, 12.0, 13.0])),
        Row(SubjectID="sub-003", EpochID="1", Group="control", 
            features=Vectors.dense([11.0, 12.0, 13.0, 14.0])),
        Row(SubjectID="sub-004", EpochID="0", Group="patient", 
            features=Vectors.dense([12.0, 13.0, 14.0, 15.0])),
        Row(SubjectID="sub-004", EpochID="1", Group="patient", 
            features=Vectors.dense([13.0, 14.0, 15.0, 16.0]))
    ]
    
    return spark.createDataFrame(sample_rows, schema)


def test_standard_scaler_initialization(dummy_config):
    """Test StandardScaler transformer initialization."""
    transformer = StandardScalerTransformer(dummy_config)
    
    assert transformer.config == dummy_config
    assert transformer.with_mean == True
    assert transformer.with_std == True
    assert not transformer.is_fitted
    assert transformer.scaler_model is None
    assert len(transformer.train_subjects_used_in_fit) == 0


def test_standard_scaler_validation_analysis_format():
    """Test that StandardScaler raises error for analysis format."""
    config = {
        "feature_extraction": {
            "output_format": "analysis"
        },
        "feature_transformation": {
            "transformations": "Standard scaler"
        }
    }
    
    with pytest.raises(ValueError, match="not yet supported for 'analysis' format"):
        StandardScalerTransformer(config)


def test_standard_scaler_fit(sample_data, dummy_config):
    """Test StandardScaler fitting process."""
    transformer = StandardScalerTransformer(dummy_config)
    
    # Set up split manager
    split_manager = TrainTestSplitManager(dummy_config)
    transformer.set_split_manager(split_manager)
    
    # Fit the transformer
    fitted_transformer = transformer.fit(sample_data)
    
    # Verify fitting results
    assert fitted_transformer.is_fitted
    assert fitted_transformer.scaler_model is not None
    assert len(fitted_transformer.train_subjects_used_in_fit) == 2  # sub-001, sub-002
    
    # Check that train subjects are correctly identified
    expected_train_subjects = {"sub-001", "sub-002"}
    assert fitted_transformer.train_subjects_used_in_fit == expected_train_subjects


def test_standard_scaler_transform(sample_data, dummy_config):
    """Test StandardScaler transformation process."""
    transformer = StandardScalerTransformer(dummy_config)
    
    # Set up split manager
    split_manager = TrainTestSplitManager(dummy_config)
    transformer.set_split_manager(split_manager)
    
    # Fit and transform
    transformer.fit(sample_data)
    transformed_df = transformer.transform(sample_data)
    
    # Verify structure
    assert transformed_df.count() == sample_data.count()
    assert set(transformed_df.columns) == set(sample_data.columns)
    
    # Collect results for analysis
    results = transformed_df.collect()
    
    # Check that test subjects remain unchanged
    test_subjects = {"sub-003", "sub-004"}
    original_results = sample_data.collect()
    
    for result, original in zip(results, original_results):
        if result.SubjectID in test_subjects:
            # Test subjects should remain unchanged
            assert result.features.toArray().tolist() == original.features.toArray().tolist()
        else:
            # Train subjects should be transformed (different from original)
            assert not np.array_equal(result.features.toArray(), original.features.toArray())


def test_standard_scaler_statistical_properties(sample_data, dummy_config):
    """Test that StandardScaler produces correct statistical properties."""
    transformer = StandardScalerTransformer(dummy_config)
    
    # Set up split manager
    split_manager = TrainTestSplitManager(dummy_config)
    transformer.set_split_manager(split_manager)
    
    # Fit and transform
    transformer.fit(sample_data)
    transformed_df = transformer.transform(sample_data)
    
    # Extract transformed features for train subjects only
    train_subjects = {"sub-001", "sub-002"}
    train_features = []
    
    for row in transformed_df.collect():
        if row.SubjectID in train_subjects:
            train_features.append(row.features.toArray())
    
    # Convert to numpy array for statistical analysis
    train_features_array = np.array(train_features)
    
    # Check that mean is approximately 0 (within numerical tolerance)
    feature_means = np.mean(train_features_array, axis=0)
    assert np.allclose(feature_means, 0.0, atol=1e-10), f"Means should be ~0, got {feature_means}"
    
    # Check that standard deviation is approximately 1 (within numerical tolerance)
    feature_stds = np.std(train_features_array, axis=0, ddof=1)  # Use sample std
    assert np.allclose(feature_stds, 1.0, atol=1e-10), f"Stds should be ~1, got {feature_stds}"


def test_standard_scaler_config_options(sample_data):
    """Test StandardScaler with different configuration options."""
    # Test with mean=False, std=True
    config_no_mean = {
        "feature_extraction": {
            "output_format": "ml"
        },
        "feature_transformation": {
            "transformations": "Standard scaler",
            "standard_scaler_with_mean": False,
            "standard_scaler_with_std": True
        },
        "data_leakage_prevention": {
            "strategy": "Transform all data together"
        },
        "data_input": {"groups": {}}
    }
    
    transformer = StandardScalerTransformer(config_no_mean)
    assert transformer.with_mean == False
    assert transformer.with_std == True
    
    # Should still work without errors
    transformer.fit(sample_data)
    transformed_df = transformer.transform(sample_data)
    assert transformed_df.count() == sample_data.count()


def test_standard_scaler_no_split_manager(sample_data, dummy_config):
    """Test StandardScaler without split manager (transforms all data)."""
    transformer = StandardScalerTransformer(dummy_config)
    
    # Don't set split manager - should use all data for training
    transformer.fit(sample_data)
    transformed_df = transformer.transform(sample_data)
    
    # All subjects should be considered "train" subjects when no split manager
    assert len(transformer.train_subjects_used_in_fit) == 4  # All unique subjects
    
    # All data should be transformed
    results = transformed_df.collect()
    original_results = sample_data.collect()
    
    for result, original in zip(results, original_results):
        # All subjects should be transformed
        assert not np.array_equal(result.features.toArray(), original.features.toArray())


def test_standard_scaler_validation_errors(sample_data, dummy_config, spark):
    """Test StandardScaler validation and error handling."""
    transformer = StandardScalerTransformer(dummy_config)
    
    # Test transform before fit
    with pytest.raises(ValueError, match="must be fitted before calling transform"):
        transformer.transform(sample_data)
    
    # Test with missing features column
    from pyspark.sql.types import StructType, StructField, StringType
    
    bad_schema = StructType([
        StructField("SubjectID", StringType(), False),
        StructField("EpochID", StringType(), False),
        StructField("Group", StringType(), True)
        # Missing features column
    ])
    
    bad_data = spark.createDataFrame([], bad_schema)
    
    with pytest.raises(ValueError, match="Expected 'features' column with DenseVector not found"):
        transformer.fit(bad_data)


def run_manual_test():
    """Manual test that can be run directly to see output."""
    print("🧪 Running Manual StandardScaler Test...")
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("ManualStandardScalerTest") \
        .master("local[2]") \
        .getOrCreate()
    
    try:
        # Create test configuration
        config = {
            "test": True,
            "feature_extraction": {
                "output_format": "ml"
            },
            "feature_transformation": {
                "transformations": "Standard scaler",
                "standard_scaler_with_mean": True,
                "standard_scaler_with_std": True
            },
            "data_leakage_prevention": {
                "strategy": "1 test/1 train split with transforms applied to training set only",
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
        
        # Create temporary config file
        import tempfile
        import yaml
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            yaml.dump(config, temp_file, default_flow_style=False)
            temp_config_path = temp_file.name
        
        from config_handler import UnifiedConfigHandler
        config_handler = UnifiedConfigHandler(temp_config_path)
        
        # Create sample data
        schema = StructType([
            StructField("SubjectID", StringType(), False),
            StructField("EpochID", StringType(), False),
            StructField("Group", StringType(), True),
            StructField("features", VectorUDT(), False)
        ])
        
        sample_rows = [
            Row(SubjectID="sub-001", EpochID="0", Group="control", features=Vectors.dense([1.0, 2.0, 3.0])),
            Row(SubjectID="sub-001", EpochID="1", Group="control", features=Vectors.dense([2.0, 3.0, 4.0])),
            Row(SubjectID="sub-002", EpochID="0", Group="control", features=Vectors.dense([3.0, 4.0, 5.0])),
            Row(SubjectID="sub-002", EpochID="1", Group="control", features=Vectors.dense([4.0, 5.0, 6.0])),
            Row(SubjectID="sub-003", EpochID="0", Group="control", features=Vectors.dense([10.0, 11.0, 12.0])),  # Test subject
            Row(SubjectID="sub-004", EpochID="0", Group="patient", features=Vectors.dense([5.0, 6.0, 7.0])),
        ]
        
        data = spark.createDataFrame(sample_rows, schema)
        
        print("📊 Original Data:")
        data.show(truncate=False)
        
        # Create and configure transformer
        transformer = StandardScalerTransformer(config_handler)
        split_manager = TrainTestSplitManager(config_handler)
        transformer.set_split_manager(split_manager)
        
        print("\n🔧 Fitting StandardScaler...")
        transformer.fit(data)
        
        print(f"   Train subjects: {transformer.train_subjects_used_in_fit}")
        print(f"   Test subjects: {split_manager.get_test_subjects()}")
        
        print("\n🔄 Applying transformation...")
        transformed_data = transformer.transform(data)
        
        print("📈 Transformed Data:")
        transformed_data.show(truncate=False)
        
        # Calculate statistics for verification
        print("\n📊 Statistical Verification:")
        train_subjects = transformer.train_subjects_used_in_fit
        train_data = transformed_data.filter(transformed_data.SubjectID.isin(list(train_subjects)))
        
        # Extract features for statistical analysis
        train_features = [row.features.toArray() for row in train_data.collect()]
        if train_features:
            train_array = np.array(train_features)
            means = np.mean(train_array, axis=0)
            stds = np.std(train_array, axis=0, ddof=1)
            
            print(f"   Train data means: {means}")
            print(f"   Train data stds: {stds}")
            print(f"   Means ≈ 0? {np.allclose(means, 0.0, atol=1e-10)}")
            print(f"   Stds ≈ 1? {np.allclose(stds, 1.0, atol=1e-10)}")
        
        print("\n✅ Manual test completed successfully!")
        
    finally:
        # Clean up temporary file
        import os
        if 'temp_config_path' in locals():
            os.unlink(temp_config_path)
        spark.stop()


if __name__ == "__main__":
    # Run the manual test when this file is executed directly
    run_manual_test()
