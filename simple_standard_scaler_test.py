#!/usr/bin/env python3
"""
Simple test for StandardScaler transformer without pytest dependency.
"""

import sys
import os
import numpy as np

# Add current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.sql import Row

from eeg_spark_etl.features.transformers.standard_scaler_transformer import StandardScalerTransformer
from eeg_spark_etl.features.transformers.pipeline_transformer import TrainTestSplitManager


def test_standard_scaler():
    """Simple test for StandardScaler functionality."""
    print("🧪 Testing StandardScaler Transformer...")
    
    # Create Spark session
    print("🚀 Creating Spark session...")
    spark = SparkSession.builder \
        .appName("StandardScalerTest") \
        .master("local[2]") \
        .config("spark.sql.adaptive.enabled", "false") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "false") \
        .getOrCreate()
    
    try:
        # Create test configuration
        print("⚙️ Setting up test configuration...")
        config = {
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
        
        # Create sample data with known statistical properties
        print("📊 Creating test data...")
        schema = StructType([
            StructField("SubjectID", StringType(), False),
            StructField("EpochID", StringType(), False),
            StructField("Group", StringType(), True),
            StructField("features", VectorUDT(), False)
        ])
        
        # Train data: sub-001, sub-002, sub-004 (3 subjects)
        # Test data: sub-003 (1 subject)
        sample_rows = [
            # Train subjects
            Row(SubjectID="sub-001", EpochID="0", Group="control", 
                features=Vectors.dense([1.0, 2.0, 3.0])),
            Row(SubjectID="sub-001", EpochID="1", Group="control", 
                features=Vectors.dense([2.0, 3.0, 4.0])),
            Row(SubjectID="sub-002", EpochID="0", Group="control", 
                features=Vectors.dense([3.0, 4.0, 5.0])),
            Row(SubjectID="sub-002", EpochID="1", Group="control", 
                features=Vectors.dense([4.0, 5.0, 6.0])),
            Row(SubjectID="sub-004", EpochID="0", Group="patient", 
                features=Vectors.dense([5.0, 6.0, 7.0])),
            Row(SubjectID="sub-004", EpochID="1", Group="patient", 
                features=Vectors.dense([6.0, 7.0, 8.0])),
            
            # Test subject (should remain unchanged)
            Row(SubjectID="sub-003", EpochID="0", Group="control", 
                features=Vectors.dense([10.0, 11.0, 12.0])),
            Row(SubjectID="sub-003", EpochID="1", Group="control", 
                features=Vectors.dense([11.0, 12.0, 13.0])),
        ]
        
        data = spark.createDataFrame(sample_rows, schema)
        
        print("📋 Original Data:")
        data.show(truncate=False)
        
        # Test 1: Initialize transformer
        print("\n🔧 Test 1: Initializing StandardScaler...")
        transformer = StandardScalerTransformer(config)
        assert transformer.with_mean == True
        assert transformer.with_std == True
        assert not transformer.is_fitted
        print("   ✅ Initialization successful")
        
        # Test 2: Set up split manager
        print("\n🔧 Test 2: Setting up train/test split...")
        split_manager = TrainTestSplitManager(config)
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
        print("\n🔧 Test 3: Fitting StandardScaler...")
        transformer.fit(data)
        assert transformer.is_fitted
        assert transformer.scaler_model is not None
        assert len(transformer.train_subjects_used_in_fit) == 3  # sub-001, sub-002, sub-004
        print(f"   Train subjects used in fit: {transformer.train_subjects_used_in_fit}")
        print("   ✅ Fitting successful")
        
        # Test 4: Transform data
        print("\n🔧 Test 4: Transforming data...")
        transformed_data = transformer.transform(data)
        assert transformed_data.count() == data.count()
        print("   ✅ Transformation successful")
        
        print("\n📈 Transformed Data:")
        transformed_data.show(truncate=False)
        
        # Test 5: Verify statistical properties
        print("\n🔧 Test 5: Verifying statistical properties...")
        
        # Extract train data features for analysis
        train_data = transformed_data.filter(
            transformed_data.SubjectID.isin(list(transformer.train_subjects_used_in_fit))
        )
        
        train_features = [row.features.toArray() for row in train_data.collect()]
        train_array = np.array(train_features)
        
        # Calculate statistics
        means = np.mean(train_array, axis=0)
        stds = np.std(train_array, axis=0, ddof=1)  # Sample standard deviation
        
        print(f"   Feature means: {means}")
        print(f"   Feature stds: {stds}")
        
        # Verify standardization (mean ≈ 0, std ≈ 1)
        mean_check = np.allclose(means, 0.0, atol=1e-10)
        std_check = np.allclose(stds, 1.0, atol=1e-10)
        
        print(f"   Means ≈ 0? {mean_check}")
        print(f"   Stds ≈ 1? {std_check}")
        
        assert mean_check, f"Means should be ~0, got {means}"
        assert std_check, f"Stds should be ~1, got {stds}"
        print("   ✅ Statistical properties verified")
        
        # Test 6: Verify test subjects unchanged
        print("\n🔧 Test 6: Verifying test subjects remain unchanged...")
        
        original_data = data.collect()
        transformed_results = transformed_data.collect()
        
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
                else:
                    print(f"   ❌ Test subject {trans.SubjectID} was changed!")
                    print(f"      Original: {orig_features}")
                    print(f"      Transformed: {trans_features}")
        
        print(f"   Test subjects unchanged: {test_unchanged_count} rows")
        assert test_unchanged_count > 0, "Test subjects should remain unchanged"
        print("   ✅ Test subjects preserved")
        
        print("\n🎉 All tests passed! StandardScaler is working correctly.")
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        spark.stop()


if __name__ == "__main__":
    print("🚀 Starting StandardScaler Transformer Test...")
    print("=" * 60)
    
    success = test_standard_scaler()
    
    print("\n" + "=" * 60)
    if success:
        print("🎉 StandardScaler test completed successfully!")
        sys.exit(0)
    else:
        print("❌ StandardScaler test failed!")
        sys.exit(1)
