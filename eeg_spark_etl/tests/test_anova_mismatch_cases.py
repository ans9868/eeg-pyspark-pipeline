"""
Test ANOVA F-test for mismatch cases.

This test verifies the edge cases where experiment_type and anova_label_column don't match:
1. ML Classification + SubjectID ANOVA (should create anova_subject_label)
2. ML Fingerprinting + Group ANOVA (should create anova_group_label)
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


class TestANOVAMismatchCases(unittest.TestCase):
    """Test ANOVA F-test for mismatch cases."""
    
    @classmethod
    def setUpClass(cls):
        """Set up Spark session for all tests."""
        cls.spark = SparkSession.builder \
            .appName("ANOVA_Mismatch_Cases_Test") \
            .master("local[2]") \
            .config("spark.sql.adaptive.enabled", "false") \
            .getOrCreate()
        cls.spark.sparkContext.setLogLevel("WARN")
    
    @classmethod
    def tearDownClass(cls):
        """Clean up Spark session."""
        cls.spark.stop()
    
    def create_classification_with_subject_config(self):
        """Create configuration for ML Classification with SubjectID ANOVA (mismatch)."""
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
                'anova_label_column': 'SubjectID',
                'anova_label_type': 'categorical'
            }
        }
    
    def create_fingerprinting_with_group_config(self):
        """Create configuration for ML Fingerprinting with Group ANOVA (mismatch)."""
        return {
            'test': True,
            'project': {
                'experiment_type': 'ML Fingerprinting',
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
    
    def create_test_data_for_classification(self):
        """Create test data for classification (Group labels)."""
        # Data where Group is the main target, but we want to do Subject ANOVA
        data = [
            # Control group
            (1, 1, "control", Vectors.dense([10.0, 2.0, 1.0, 0.5]), 0),  # Control, high feature 1
            (1, 2, "control", Vectors.dense([11.0, 2.1, 1.1, 0.6]), 0),  # Control, high feature 1
            (2, 1, "control", Vectors.dense([9.5, 1.9, 0.9, 0.4]), 0),   # Control, high feature 1
            
            # Patient group
            (3, 1, "patient", Vectors.dense([1.0, 10.0, 0.5, 0.2]), 1),  # Patient, high feature 2
            (3, 2, "patient", Vectors.dense([1.1, 11.0, 0.6, 0.3]), 1),  # Patient, high feature 2
            (4, 1, "patient", Vectors.dense([0.9, 9.5, 0.4, 0.1]), 1),   # Patient, high feature 2
        ]
        
        schema = StructType([
            StructField("SubjectID", IntegerType(), False),
            StructField("EpochID", IntegerType(), False),
            StructField("Group", StringType(), True),
            StructField("features", VectorUDT(), False),
            StructField("label", IntegerType(), False)  # Hot-encoded Group (0=control, 1=patient)
        ])
        
        return self.spark.createDataFrame(data, schema)
    
    def create_test_data_for_fingerprinting(self):
        """Create test data for fingerprinting (SubjectID labels)."""
        # Data where SubjectID is the main target, but we want to do Group ANOVA
        data = [
            # Subject 1
            (1, 1, "control", Vectors.dense([10.0, 2.0, 1.0, 0.5]), 0),  # Subject 1, high feature 1
            (1, 2, "control", Vectors.dense([11.0, 2.1, 1.1, 0.6]), 0),  # Subject 1, high feature 1
            
            # Subject 2
            (2, 1, "patient", Vectors.dense([1.0, 10.0, 0.5, 0.2]), 1),  # Subject 2, high feature 2
            (2, 2, "patient", Vectors.dense([1.1, 11.0, 0.6, 0.3]), 1),  # Subject 2, high feature 2
            
            # Subject 3
            (3, 1, "control", Vectors.dense([0.5, 0.5, 10.0, 0.1]), 2),  # Subject 3, high feature 3
            (3, 2, "control", Vectors.dense([0.6, 0.6, 11.0, 0.2]), 2),  # Subject 3, high feature 3
        ]
        
        schema = StructType([
            StructField("SubjectID", IntegerType(), False),
            StructField("EpochID", IntegerType(), False),
            StructField("Group", StringType(), True),
            StructField("features", VectorUDT(), False),
            StructField("label", IntegerType(), False)  # Hot-encoded SubjectID (0, 1, 2)
        ])
        
        return self.spark.createDataFrame(data, schema)
    
    def test_classification_with_subject_anova(self):
        """Test ML Classification with SubjectID ANOVA (mismatch case)."""
        print("\n" + "="*60)
        print("🧪 Testing ML Classification + SubjectID ANOVA (Mismatch Case)")
        print("="*60)
        
        # Create config and test data
        config = self.create_classification_with_subject_config()
        test_df = self.create_test_data_for_classification()
        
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
            
            # Check that the transformer created a new anova_subject_label column
            self.assertEqual(transformer.anova_target_label_column, "anova_subject_label")
            self.assertTrue(transformer.anova_column_created)
            
            print(f"✅ Test passed! Created new 'anova_subject_label' column for Subject ANOVA")
            
            # Show selected features
            print(f"\n🎯 Selected features:")
            result_df.select("SubjectID", "Group", "label", "features").show(5, truncate=False)
            
        finally:
            os.unlink(config_path)
    
    def test_fingerprinting_with_group_anova(self):
        """Test ML Fingerprinting with Group ANOVA (mismatch case)."""
        print("\n" + "="*60)
        print("🧪 Testing ML Fingerprinting + Group ANOVA (Mismatch Case)")
        print("="*60)
        
        # Create config and test data
        config = self.create_fingerprinting_with_group_config()
        test_df = self.create_test_data_for_fingerprinting()
        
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
            
            # Check that the transformer created a new anova_group_label column
            self.assertEqual(transformer.anova_target_label_column, "anova_group_label")
            self.assertTrue(transformer.anova_column_created)
            
            print(f"✅ Test passed! Created new 'anova_group_label' column for Group ANOVA")
            
            # Show selected features
            print(f"\n🎯 Selected features:")
            result_df.select("SubjectID", "Group", "label", "features").show(5, truncate=False)
            
        finally:
            os.unlink(config_path)
    
    def test_mismatch_feature_selection_quality(self):
        """Test that mismatch cases still select meaningful features."""
        print("\n" + "="*60)
        print("🧪 Testing Feature Selection Quality for Mismatch Cases")
        print("="*60)
        
        # Test Classification + Subject ANOVA
        print("\n🔍 Testing Classification + Subject ANOVA feature selection...")
        config1 = self.create_classification_with_subject_config()
        test_df1 = self.create_test_data_for_classification()
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config1, f)
            config_path1 = f.name
        
        try:
            config_handler1 = UnifiedConfigHandler(config_path1)
            transformer1 = ANOVA_FTestTransformer(config_handler1)
            fitted_transformer1 = transformer1.fit(test_df1)
            result_df1 = fitted_transformer1.transform(test_df1)
            
            selected_features1 = fitted_transformer1.selector_model.selectedFeatures
            print(f"   Classification + Subject ANOVA selected: {selected_features1}")
            
            # Should select features that distinguish subjects
            self.assertEqual(len(selected_features1), 2)
            
        finally:
            os.unlink(config_path1)
        
        # Test Fingerprinting + Group ANOVA
        print("\n🔍 Testing Fingerprinting + Group ANOVA feature selection...")
        config2 = self.create_fingerprinting_with_group_config()
        test_df2 = self.create_test_data_for_fingerprinting()
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config2, f)
            config_path2 = f.name
        
        try:
            config_handler2 = UnifiedConfigHandler(config_path2)
            transformer2 = ANOVA_FTestTransformer(config_handler2)
            fitted_transformer2 = transformer2.fit(test_df2)
            result_df2 = fitted_transformer2.transform(test_df2)
            
            selected_features2 = fitted_transformer2.selector_model.selectedFeatures
            print(f"   Fingerprinting + Group ANOVA selected: {selected_features2}")
            
            # Should select features that distinguish groups
            self.assertEqual(len(selected_features2), 2)
            
        finally:
            os.unlink(config_path2)
        
        print(f"✅ Mismatch feature selection quality test passed!")


if __name__ == '__main__':
    unittest.main()
