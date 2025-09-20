"""
Comprehensive test suite for EEG PySpark transformers.
"""

import sys
import pytest
import numpy as np
from pathlib import Path
from pyspark.sql.types import StructType, StructField, StringType
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.sql import Row

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent))

from eeg_spark_etl.features.transformers.standard_scaler_transformer import StandardScalerTransformer
from eeg_spark_etl.features.transformers.log1p_transformer import Log1pTransformer
from eeg_spark_etl.features.transformers.pipeline_transformer import TrainTestSplitManager


class TestStandardScalerTransformer:
    """Test suite for StandardScalerTransformer."""
    
    @pytest.fixture
    def transformer_config(self):
        """Configuration for StandardScaler transformer."""
        # Get the project root directory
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
    def transformer_data(self, sample_transformer_data):
        """Sample data for transformer testing using MNE data."""
        return sample_transformer_data
    
    @pytest.mark.unit
    def test_initialization(self, transformer_config):
        """Test transformer initialization."""
        transformer = StandardScalerTransformer(transformer_config)
        
        assert transformer.config == transformer_config
        assert transformer.with_mean == True
        assert transformer.with_std == True
        assert not transformer.is_fitted
        assert transformer.scaler_model is None
        assert len(transformer.train_subjects_used_in_fit) == 0
    
    @pytest.mark.unit
    def test_validation_analysis_format(self):
        """Test that transformer raises error for analysis format."""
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
    
    @pytest.mark.spark
    def test_fit(self, transformer_data, transformer_config):
        """Test transformer fitting process."""
        transformer = StandardScalerTransformer(transformer_config)
        
        # Set up split manager
        split_manager = TrainTestSplitManager(transformer_config)
        transformer.set_split_manager(split_manager)
        
        # Fit the transformer
        fitted_transformer = transformer.fit(transformer_data)
        
        # Verify fitting results
        assert fitted_transformer.is_fitted
        assert fitted_transformer.scaler_model is not None
        assert len(fitted_transformer.train_subjects_used_in_fit) > 0  # Should have some train subjects
        
        # Check that train subjects are correctly identified
        assert len(fitted_transformer.train_subjects_used_in_fit) > 0
    
    @pytest.mark.spark
    def test_transform(self, transformer_data, transformer_config):
        """Test transformer transformation process."""
        transformer = StandardScalerTransformer(transformer_config)
        
        # Set up split manager
        split_manager = TrainTestSplitManager(transformer_config)
        transformer.set_split_manager(split_manager)
        
        # Fit and transform
        transformer.fit(transformer_data)
        transformed_df = transformer.transform(transformer_data)
        
        # Verify structure
        assert transformed_df.count() == transformer_data.count()
        assert set(transformed_df.columns) == set(transformer_data.columns)
        
        # Collect results for analysis
        results = transformed_df.collect()
        
        # Check that test subjects remain unchanged
        test_subjects = {"sub-003", "sub-004"}
        original_results = transformer_data.collect()
        
        for result, original in zip(results, original_results):
            if result.SubjectID in test_subjects:
                # Test subjects should remain unchanged
                assert result.features.toArray().tolist() == original.features.toArray().tolist()
            else:
                # Train subjects should be transformed (different from original)
                assert not np.array_equal(result.features.toArray(), original.features.toArray())
    
    @pytest.mark.spark
    def test_statistical_properties(self, transformer_data, transformer_config):
        """Test that transformer produces correct statistical properties."""
        transformer = StandardScalerTransformer(transformer_config)
        
        # Set up split manager
        split_manager = TrainTestSplitManager(transformer_config)
        transformer.set_split_manager(split_manager)
        
        # Fit and transform
        transformer.fit(transformer_data)
        transformed_df = transformer.transform(transformer_data)
        
        # Extract transformed features for train subjects only
        train_subjects = transformer.train_subjects_used_in_fit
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
    
    @pytest.mark.spark
    def test_config_options(self, transformer_data):
        """Test transformer with different configuration options."""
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
        transformer.fit(transformer_data)
        transformed_df = transformer.transform(transformer_data)
        assert transformed_df.count() == transformer_data.count()
    
    @pytest.mark.spark
    def test_no_split_manager(self, transformer_data, transformer_config):
        """Test transformer without split manager (transforms all data)."""
        transformer = StandardScalerTransformer(transformer_config)
        
        # Don't set split manager - should use all data for training
        transformer.fit(transformer_data)
        transformed_df = transformer.transform(transformer_data)
        
        # All subjects should be considered "train" subjects when no split manager
        assert len(transformer.train_subjects_used_in_fit) > 0  # Should have some subjects
        
        # All data should be transformed
        results = transformed_df.collect()
        original_results = transformer_data.collect()
        
        for result, original in zip(results, original_results):
            # All subjects should be transformed
            assert not np.array_equal(result.features.toArray(), original.features.toArray())
    
    @pytest.mark.spark
    def test_validation_errors(self, transformer_data, transformer_config, spark_session):
        """Test transformer validation and error handling."""
        transformer = StandardScalerTransformer(transformer_config)
        
        # Test transform before fit
        with pytest.raises(ValueError, match="must be fitted before calling transform"):
            transformer.transform(transformer_data)
        
        # Test with missing features column
        bad_schema = StructType([
            StructField("SubjectID", StringType(), False),
            StructField("EpochID", StringType(), False),
            StructField("Group", StringType(), True)
            # Missing features column
        ])
        
        bad_data = spark_session.createDataFrame([], bad_schema)
        
        with pytest.raises(ValueError, match="Expected 'features' column with DenseVector not found"):
            transformer.fit(bad_data)


class TestLog1pTransformer:
    """Test suite for Log1pTransformer."""
    
    @pytest.fixture
    def log1p_config(self):
        """Configuration for Log1p transformer."""
        # Get the project root directory
        project_root = Path(__file__).parent.parent.parent
        
        return {
            "feature_extraction": {
                "output_format": "ml"
            },
            "feature_transformation": {
                "transformations": "Log transform (log1p)",
                "log1p_apply_to_all": True
            },
            "data_leakage_prevention": {
                "strategy": "1 test/1 train split with transforms applied to training set only",
                "single_split_method": "Manually select test subjects and provide full paths",
                "test_subjects_count": 1,
                "test_subjects_paths": [str(project_root / 'tests' / 'test_data' / 'sub-003_task-eyesclosed_eeg.set')]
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
    def log1p_data(self, sample_transformer_data):
        """Sample data for Log1p transformer testing using MNE data."""
        return sample_transformer_data
    
    @pytest.mark.unit
    def test_initialization(self, log1p_config):
        """Test Log1p transformer initialization."""
        transformer = Log1pTransformer(log1p_config)
        
        assert transformer.apply_to_all_features == True
        assert not transformer.is_fitted
        assert len(transformer.train_subjects_used_in_fit) == 0
    
    @pytest.mark.spark
    def test_fit_and_transform(self, log1p_data, log1p_config):
        """Test Log1p transformer fit and transform process."""
        transformer = Log1pTransformer(log1p_config)
        
        # Set up split manager
        split_manager = TrainTestSplitManager(log1p_config)
        transformer.set_split_manager(split_manager)
        
        # Fit the transformer
        transformer.fit(log1p_data)
        assert transformer.is_fitted
        assert len(transformer.train_subjects_used_in_fit) > 0  # Should have some train subjects
        
        # Transform data
        transformed_data = transformer.transform(log1p_data)
        assert transformed_data.count() == log1p_data.count()
    
    @pytest.mark.spark
    def test_log1p_mathematical_correctness(self, log1p_data, log1p_config):
        """Test that Log1p transformation is mathematically correct."""
        transformer = Log1pTransformer(log1p_config)
        
        # Set up split manager
        split_manager = TrainTestSplitManager(log1p_config)
        transformer.set_split_manager(split_manager)
        
        # Fit and transform
        transformer.fit(log1p_data)
        transformed_data = transformer.transform(log1p_data)
        
        # Verify mathematical correctness for train subjects
        original_data = log1p_data.collect()
        transformed_results = transformed_data.collect()
        
        for orig, trans in zip(original_data, transformed_results):
            if trans.SubjectID in transformer.train_subjects_used_in_fit:
                orig_values = orig.features.toArray()
                trans_values = trans.features.toArray()
                
                # Verify log1p transformation: trans = log(1 + orig)
                expected_values = np.log1p(orig_values)
                
                # Check if transformation is correct (within numerical tolerance)
                are_equal = np.allclose(trans_values, expected_values, atol=1e-10)
                assert are_equal, f"Log1p transformation incorrect for {trans.SubjectID}"
    
    @pytest.mark.spark
    def test_test_subjects_unchanged(self, log1p_data, log1p_config):
        """Test that test subjects remain unchanged."""
        transformer = Log1pTransformer(log1p_config)
        
        # Set up split manager
        split_manager = TrainTestSplitManager(log1p_config)
        transformer.set_split_manager(split_manager)
        
        # Fit and transform
        transformer.fit(log1p_data)
        transformed_data = transformer.transform(log1p_data)
        
        # Verify test subjects unchanged
        original_data = log1p_data.collect()
        transformed_results = transformed_data.collect()
        
        test_unchanged_count = 0
        for orig, trans in zip(original_data, transformed_results):
            if trans.SubjectID == "sub-003":  # Our test subject
                # Test subjects should remain unchanged
                orig_features = orig.features.toArray()
                trans_features = trans.features.toArray()
                
                if np.array_equal(orig_features, trans_features):
                    test_unchanged_count += 1
        
        assert test_unchanged_count > 0, "Test subjects should remain unchanged"


class TestTrainTestSplitManager:
    """Test suite for TrainTestSplitManager."""
    
    @pytest.fixture
    def split_config(self):
        """Configuration for train/test split."""
        # Get the project root directory
        project_root = Path(__file__).parent.parent.parent
        
        return {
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
    
    @pytest.mark.unit
    def test_initialization(self, split_config):
        """Test split manager initialization."""
        split_manager = TrainTestSplitManager(split_config)
        
        assert split_manager.config == split_config
        assert split_manager.train_subjects is not None
        assert split_manager.test_subjects is not None
    
    @pytest.mark.unit
    def test_get_train_subjects(self, split_config):
        """Test getting train subjects."""
        split_manager = TrainTestSplitManager(split_config)
        train_subjects = split_manager.get_train_subjects()
        
        # Should include all subjects except test subjects
        expected_train_subjects = [
            "sub-001_task-eyesclosed_eeg.set",
            "sub-002_task-eyesclosed_eeg.set"
        ]
        
        assert set(train_subjects) == set(expected_train_subjects)
    
    @pytest.mark.unit
    def test_get_test_subjects(self, split_config):
        """Test getting test subjects."""
        split_manager = TrainTestSplitManager(split_config)
        test_subjects = split_manager.get_test_subjects()
        
        expected_test_subjects = [
            "sub-003_task-eyesclosed_eeg.set",
            "sub-004_task-eyesclosed_eeg.set"
        ]
        
        assert set(test_subjects) == set(expected_test_subjects)
