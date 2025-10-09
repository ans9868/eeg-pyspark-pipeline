"""
Test ANOVA F-test for ML Classification with Group ANOVA (matching case).

This test verifies that when experiment_type is "ML Classification" and 
anova_label_column is "Group", the transformer correctly uses the existing
hot-encoded 'label' column for ANOVA F-test.
"""

import unittest
import tempfile
import yaml
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, IntegerType, StringType
from pyspark.ml.linalg import Vectors, VectorUDT

import sys
import os
# Add the project root to the path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.append(project_root)

from eeg_spark_etl.features.transformers.anova_f_test_transformer import ANOVA_FTestTransformer
from config_handler import UnifiedConfigHandler


class TestANOVAClassificationMatching(unittest.TestCase):
    """Test ANOVA F-test for ML Classification with Group ANOVA (matching case)."""
    
    @classmethod
    def setUpClass(cls):
        """Set up Spark session for all tests."""
        cls.spark = SparkSession.builder \
            .appName("ANOVA_Classification_Matching_Test") \
            .master("local[2]") \
            .config("spark.sql.adaptive.enabled", "false") \
            .getOrCreate()
        cls.spark.sparkContext.setLogLevel("WARN")
    
    @classmethod
    def tearDownClass(cls):
        """Clean up Spark session."""
        cls.spark.stop()
    
    def create_classification_config(self):
        """Create configuration for ML Classification with Group ANOVA."""
        return {
            'test': True,
            'project': {
                'experiment_type': 'ML Classification',
                'deployment_method': 'local'
            },
            'feature_extraction': {
                'output_format': 'ml'
            },
            'feature_transformation': {
                'transformations': 'ANOVA F-test',
                'synthetic': False,
                'anova_selection_mode': 'numTopFeatures',
                'anova_selection_threshold': 2,
                'anova_label_column': 'Group',
                'anova_label_type': 'categorical'
            }
        }
    
    def create_test_data(self):
        """Create test data for classification with Group labels."""
        # Create data where Group is the target (classification)
        # Features should be different for control vs patient groups
        data = [
            # Control group (should have distinct features)
            (1, 1, "control", Vectors.dense([10.0, 1.0, 5.0, 5.0]), 0),  # Control, high feature 0, low feature 1
            (1, 2, "control", Vectors.dense([11.0, 1.1, 5.1, 5.1]), 0),  # Control, high feature 0, low feature 1
            (2, 1, "control", Vectors.dense([9.5, 0.9, 4.9, 4.9]), 0),   # Control, high feature 0, low feature 1
            (2, 2, "control", Vectors.dense([10.5, 1.2, 5.2, 5.2]), 0),  # Control, high feature 0, low feature 1
            
            # Patient group (should have distinct features)
            (3, 1, "patient", Vectors.dense([1.0, 10.0, 5.0, 5.0]), 1),  # Patient, low feature 0, high feature 1
            (3, 2, "patient", Vectors.dense([1.1, 11.0, 5.1, 5.1]), 1),  # Patient, low feature 0, high feature 1
            (4, 1, "patient", Vectors.dense([0.9, 9.5, 4.9, 4.9]), 1),   # Patient, low feature 0, high feature 1
            (4, 2, "patient", Vectors.dense([1.2, 10.5, 5.2, 5.2]), 1),  # Patient, low feature 0, high feature 1
        ]
        
        schema = StructType([
            StructField("SubjectID", IntegerType(), False),
            StructField("EpochID", IntegerType(), False),
            StructField("Group", StringType(), True),
            StructField("features", VectorUDT(), False),
            StructField("label", IntegerType(), False)  # Hot-encoded Group (0=control, 1=patient)
        ])
        
        return self.spark.createDataFrame(data, schema)
    
    def test_classification_matching_case(self):
        """Test ML Classification with Group ANOVA (matching case)."""
        print("\n" + "="*60)
        print("🧪 Testing ML Classification + Group ANOVA (Matching Case)")
        print("="*60)
        
        # Create config and test data
        config = self.create_classification_config()
        test_df = self.create_test_data()
        
        print(f"📊 Test data shape: {test_df.count()} rows, {len(test_df.columns)} columns")
        print("📋 Test data preview:")
        test_df.show(10, truncate=False)
        
        # Create temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config, f)
            config_path = f.name
        
        try:
            # Create config handler and transformer
            config_handler = UnifiedConfigHandler(config_path)
            transformer = ANOVA_FTestTransformer(config_handler)
            
            print(f"\n🔧 Transformer configuration:")
            print(f"   Experiment type: {config_handler.experiment_type}")
            print(f"   Target label column: {transformer.target_label_column}")
            print(f"   Selection mode: {transformer.selection_mode}")
            print(f"   Selection threshold: {transformer.selection_threshold}")
            
            # Fit the transformer
            print(f"\n🏋️ Fitting ANOVA transformer...")
            fitted_transformer = transformer.fit(test_df)
            
            # Transform the data
            print(f"🔄 Transforming data...")
            result_df = fitted_transformer.transform(test_df)
            
            print(f"\n📊 Results:")
            print(f"   Original features: {len(test_df.select('features').first()['features'])}")
            print(f"   Selected features: {len(result_df.select('features').first()['features'])}")
            print(f"   Expected features: {transformer.selection_threshold}")
            
            # Verify results
            self.assertEqual(len(result_df.select('features').first()['features']), 
                           transformer.selection_threshold)
            
            # Check that the transformer used the existing 'label' column
            self.assertEqual(transformer.anova_target_label_column, "label")
            self.assertFalse(transformer.anova_column_created)
            
            print(f"✅ Test passed! Used existing 'label' column for Group ANOVA")
            
            # Show selected features
            print(f"\n🎯 Selected features:")
            result_df.select("Group", "label", "features").show(5, truncate=False)
            
        finally:
            os.unlink(config_path)
    
    def test_classification_feature_selection_quality(self):
        """Test that ANOVA correctly selects features that distinguish groups."""
        print("\n" + "="*60)
        print("🧪 Testing Feature Selection Quality for Classification")
        print("="*60)
        
        config = self.create_classification_config()
        test_df = self.create_test_data()
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config, f)
            config_path = f.name
        
        try:
            config_handler = UnifiedConfigHandler(config_path)
            transformer = ANOVA_FTestTransformer(config_handler)
            fitted_transformer = transformer.fit(test_df)
            result_df = fitted_transformer.transform(test_df)
            
            # Get the selected feature indices from the transformer
            selected_features = fitted_transformer.selector_model.selectedFeatures
            print(f"🎯 Selected feature indices: {selected_features}")
            
            # Verify that the most discriminative features were selected
            # Feature 0 should be high for Control, low for Patient
            # Feature 1 should be high for Patient, low for Control
            # Features 2, 3 should be similar across groups (noise)
            
            # The ANOVA should select features 0, 1 (most discriminative)
            # and exclude features 2, 3 (least discriminative)
            expected_features = [0, 1]  # Most discriminative features
            
            print(f"📊 Expected most discriminative features: {expected_features}")
            print(f"📊 Actually selected features: {selected_features}")
            
            # Check that the most discriminative features were selected
            selected_set = set(selected_features)
            expected_set = set(expected_features)
            overlap = len(selected_set.intersection(expected_set))
            
            print(f"📊 Overlap with expected features: {overlap}/2")
            self.assertGreaterEqual(overlap, 2, 
                f"Expected at least 2 of {expected_features} to be selected, got {selected_features}")
            
            print(f"✅ Feature selection quality test passed!")
            
        finally:
            os.unlink(config_path)


if __name__ == '__main__':
    unittest.main()
