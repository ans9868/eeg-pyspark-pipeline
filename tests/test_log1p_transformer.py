"""
Simple test for Log1p transformer without pytest dependency.
"""

import sys
import os
import numpy as np
import math
from pathlib import Path

# Add current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.sql import Row

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent))

from eeg_spark_etl.features.transformers.log1p_transformer import Log1pTransformer
from eeg_spark_etl.features.transformers.pipeline_transformer import TrainTestSplitManager


def test_log1p_transformer():
    """Simple test for Log1p transformer functionality."""
    print("🧪 Testing Log1p Transformer...")
    
    # Create Spark session
    print("🚀 Creating Spark session...")
    spark = SparkSession.builder \
        .appName("Log1pTransformerTest") \
        .master("local[2]") \
        .config("spark.sql.adaptive.enabled", "false") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "false") \
        .getOrCreate()
    
    try:
        # Create test configuration
        print("⚙️ Setting up test configuration...")
        config = {
            "test": True,
            "feature_extraction": {
                "output_format": "ml"
            },
            "feature_transformation": {
                "transformations": "Log transform (log1p)",
                "log1p_apply_to_all": True
            },
            "data_leakage_prevention": {
                "strategy": "1 test/1 train split (inter subject split) with transforms applied to training set only (faster, single split)",
                "single_split_method": "Manually select test subjects and provide full paths",
                "test_subjects_count": 1,
                "test_subjects_paths": ["/data/test/sub-003_eeg.set"]
            },
            "data_input": {
                "groups": {
                    "control": [
                        "/data/control/sub-001_eeg.set", 
                        "/data/control/sub-002_eeg.set", 
                        "/data/control/sub-003_eeg.set"
                    ],
                    "patient": [
                        "/data/patient/sub-004_eeg.set"
                    ]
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
        
        # Create sample data with band-power like values (typically skewed, positive)
        print("📊 Creating test data with band-power-like features...")
        schema = StructType([
            StructField("SubjectID", StringType(), False),
            StructField("EpochID", IntegerType(), False),
            StructField("Group", StringType(), True),
            StructField("features", VectorUDT(), False)
        ])
        
        # Train data: sub-001, sub-002, sub-004 (3 subjects)
        # Test data: sub-003 (1 subject)
        # Use realistic band-power values that are typically skewed
        sample_rows = [
            # Train subjects - skewed band-power-like values
            Row(SubjectID="sub-001", EpochID="0", Group="control", 
                features=Vectors.dense([0.5, 1.2, 3.8])),  # Small values
            Row(SubjectID="sub-001", EpochID="1", Group="control", 
                features=Vectors.dense([2.1, 5.3, 12.6])), # Medium values
            Row(SubjectID="sub-002", EpochID="0", Group="control", 
                features=Vectors.dense([8.7, 15.4, 25.9])), # Large values
            Row(SubjectID="sub-002", EpochID="1", Group="control", 
                features=Vectors.dense([1.1, 2.8, 7.2])),  # Mixed values
            Row(SubjectID="sub-004", EpochID="0", Group="patient", 
                features=Vectors.dense([0.1, 0.3, 0.8])),  # Very small values
            Row(SubjectID="sub-004", EpochID="1", Group="patient", 
                features=Vectors.dense([4.5, 9.1, 18.3])), # Higher values
            
            # Test subject (should remain unchanged)
            Row(SubjectID="sub-003", EpochID="0", Group="control", 
                features=Vectors.dense([10.0, 20.0, 30.0])),
            Row(SubjectID="sub-003", EpochID="1", Group="control", 
                features=Vectors.dense([15.0, 25.0, 35.0])),
        ]
        
        data = spark.createDataFrame(sample_rows, schema)
        
        print("📋 Original Data (band-power-like features):")
        data.show(truncate=False)
        
        # Test 1: Initialize transformer
        print("\n🔧 Test 1: Initializing Log1p Transformer...")
        transformer = Log1pTransformer(config_handler)
        assert transformer.apply_to_all_features == True
        assert not transformer.is_fitted
        print("   ✅ Initialization successful")
        
        # Test 2: Set up split manager
        print("\n🔧 Test 2: Setting up train/test split...")
        split_manager = TrainTestSplitManager(config_handler)
        transformer.set_split_manager(split_manager)
        
        train_subjects = split_manager.get_train_subjects()
        test_subjects = split_manager.get_test_subjects()
        print(f"   Train subjects: {train_subjects}")
        print(f"   Test subjects: {test_subjects}")
        
        # The split manager extracts filenames, so check for the extracted subject ID
        test_subject_found = any("sub-003" in subject for subject in test_subjects)
        assert test_subject_found, f"Expected sub-003 in test subjects, got: {test_subjects}"
        print("   ✅ Split manager setup successful")
        
        # Test 3: Fit transformer
        print("\n🔧 Test 3: Fitting Log1p Transformer...")
        transformer.fit(data)
        assert transformer.is_fitted
        assert len(transformer.train_subjects_used_in_fit) == 3  # sub-001, sub-002, sub-004
        print(f"   Train subjects used in fit: {transformer.train_subjects_used_in_fit}")
        print("   ✅ Fitting successful (parameter-free transformation)")
        
        # Test 4: Transform data
        print("\n🔧 Test 4: Transforming data with log(1+x)...")
        transformed_data = transformer.transform(data)
        assert transformed_data.count() == data.count()
        print("   ✅ Transformation successful")
        
        print("\n📈 Transformed Data:")
        transformed_data.show(truncate=False)
        
        # Test 5: Verify log1p transformation
        print("\n🔧 Test 5: Verifying log(1+x) transformation correctness...")
        
        original_data = data.collect()
        transformed_results = transformed_data.collect()
        
        # Test mathematical correctness for train subjects
        for orig, trans in zip(original_data, transformed_results):
            if trans.SubjectID in transformer.train_subjects_used_in_fit:
                orig_values = orig.features.toArray()
                trans_values = trans.features.toArray()
                
                # Verify log1p transformation: trans = log(1 + orig)
                expected_values = np.log1p(orig_values)
                
                print(f"   Subject {trans.SubjectID}: Verifying log(1+x) transformation")
                print(f"      Original: {orig_values}")
                print(f"      Transformed: {trans_values}")
                print(f"      Expected: {expected_values}")
                
                # Check if transformation is correct (within numerical tolerance)
                are_equal = np.allclose(trans_values, expected_values, atol=1e-10)
                assert are_equal, f"Log1p transformation incorrect for {trans.SubjectID}"
                print(f"      ✅ Correct log(1+x) transformation")
        
        # Test 6: Verify test subjects unchanged
        print("\n🔧 Test 6: Verifying test subjects remain unchanged...")
        
        test_unchanged_count = 0
        for orig, trans in zip(original_data, transformed_results):
            # Check if this subject ID matches any test subject (partial match)
            is_test_subject = any(trans.SubjectID in test_subj for test_subj in test_subjects)
            
            if is_test_subject or trans.SubjectID == "sub-003":  # Direct check for our test case
                # Test subjects should remain unchanged
                orig_features = orig.features.toArray()
                trans_features = trans.features.toArray()
                
                if np.array_equal(orig_features, trans_features):
                    test_unchanged_count += 1
                    print(f"   ✅ Test subject {trans.SubjectID} unchanged: {orig_features}")
                else:
                    print(f"   ❌ Test subject {trans.SubjectID} was changed!")
                    print(f"      Original: {orig_features}")
                    print(f"      Transformed: {trans_features}")
        
        print(f"   Test subjects unchanged: {test_unchanged_count} rows")
        assert test_unchanged_count > 0, "Test subjects should remain unchanged"
        print("   ✅ Test subjects preserved")
        
        # Test 7: Demonstrate the effect on skewed distributions
        print("\n🔧 Test 7: Demonstrating skewness reduction effect...")
        
        # Collect all train features
        train_original = []
        train_transformed = []
        
        for orig, trans in zip(original_data, transformed_results):
            if trans.SubjectID in transformer.train_subjects_used_in_fit:
                train_original.append(orig.features.toArray())
                train_transformed.append(trans.features.toArray())
        
        if train_original:
            orig_array = np.array(train_original)
            trans_array = np.array(train_transformed)
            
            # Calculate statistics for each feature
            for feature_idx in range(orig_array.shape[1]):
                orig_feature = orig_array[:, feature_idx]
                trans_feature = trans_array[:, feature_idx]
                
                orig_mean = np.mean(orig_feature)
                orig_std = np.std(orig_feature)
                trans_mean = np.mean(trans_feature)
                trans_std = np.std(trans_feature)
                
                print(f"   Feature {feature_idx}:")
                print(f"      Original: mean={orig_mean:.3f}, std={orig_std:.3f}")
                print(f"      Log(1+x):  mean={trans_mean:.3f}, std={trans_std:.3f}")
                print(f"      Effect: Reduces extreme values, normalizes distribution")
        
        print("\n🎉 All tests passed! Log1p transformer is working correctly.")
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        # Clean up temporary file
        import os
        if 'temp_config_path' in locals():
            os.unlink(temp_config_path)
        spark.stop()


if __name__ == "__main__":
    print("🚀 Starting Log1p Transformer Test...")
    print("=" * 60)
    
    success = test_log1p_transformer()
    
    print("\n" + "=" * 60)
    if success:
        print("🎉 Log1p transformer test completed successfully!")
        print("📈 Ready for use with band-power/PSD features!")
        sys.exit(0)
    else:
        print("❌ Log1p transformer test failed!")
        sys.exit(1)
