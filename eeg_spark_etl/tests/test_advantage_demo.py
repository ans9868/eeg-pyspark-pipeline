#!/usr/bin/env python3
"""
Demonstration test showing guaranteed advantage of "all together" vs "within subject" strategies.

This test uses the existing test infrastructure to create a scenario where
the "all together" strategy has a guaranteed advantage.
"""

import sys
import tempfile
import yaml
import os
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType
from pyspark.ml.linalg import Vectors, VectorUDT

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent.parent))

from eeg_spark_etl.features.transformers.pipeline_transformer import FeaturePipeline
from config_handler import UnifiedConfigHandler

def create_advantage_data(spark: SparkSession):
    """
    Create test data where "all together" strategy has guaranteed advantage.
    
    Strategy:
    - Train data: features [0, 0, 0] -> +1 gives [1, 1, 1] (modest improvement)
    - Test data: features [-2, -2, -2] -> +1 gives [-1, -1, -1] (huge improvement)
    - "All together" applies +1 to both train and test (sees test improvement)
    - "Within subject" only applies +1 to train (misses test improvement)
    """
    print("🎯 Creating data where 'all together' has guaranteed advantage...")
    
    schema = StructType([
        StructField("SubjectID", StringType(), False),
        StructField("EpochID", IntegerType(), False),
        StructField("label", StringType(), False),
        StructField("features", VectorUDT(), False),
    ])
    
    # Create data where test data benefits more from +1 transformation
    data = [
        # Train epochs: modest benefit from +1
        ("sub-001", 0, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-001", 1, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-001", 2, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-001", 3, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-001", 4, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-001", 5, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-001", 6, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-001", 7, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        
        # Test epochs: huge benefit from +1
        ("sub-001", 8, "alz", Vectors.dense([-2.0, -2.0, -2.0])),
        ("sub-001", 9, "alz", Vectors.dense([-2.0, -2.0, -2.0])),
        
        # Repeat for other subjects
        ("sub-002", 0, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-002", 1, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-002", 2, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-002", 3, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-002", 4, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-002", 5, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-002", 6, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-002", 7, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-002", 8, "alz", Vectors.dense([-2.0, -2.0, -2.0])),
        ("sub-002", 9, "alz", Vectors.dense([-2.0, -2.0, -2.0])),
        
        ("sub-003", 0, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-003", 1, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-003", 2, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-003", 3, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-003", 4, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-003", 5, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-003", 6, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-003", 7, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-003", 8, "alz", Vectors.dense([-2.0, -2.0, -2.0])),
        ("sub-003", 9, "alz", Vectors.dense([-2.0, -2.0, -2.0])),
        
        ("sub-004", 0, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-004", 1, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-004", 2, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-004", 3, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-004", 4, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-004", 5, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-004", 6, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-004", 7, "alz", Vectors.dense([0.0, 0.0, 0.0])),
        ("sub-004", 8, "alz", Vectors.dense([-2.0, -2.0, -2.0])),
        ("sub-004", 9, "alz", Vectors.dense([-2.0, -2.0, -2.0])),
    ]
    
    df = spark.createDataFrame(data, schema)
    print(f"📊 Created advantage data: {df.count()} rows, 4 subjects")
    print(f"   Train epochs per subject: 8 (features [0,0,0] - modest +1 benefit)")
    print(f"   Test epochs per subject: 2 (features [-2,-2,-2] - huge +1 benefit)")
    
    return df

def test_all_together_strategy(spark: SparkSession, df):
    """Test 'all together' strategy"""
    print("\n🎯 TESTING: ALL TOGETHER STRATEGY")
    print("-" * 60)
    
    # Config for "transform all data together" (same as existing tests)
    config = {
        "test": True,
        "data_input": {
            "groups": {
                "alz": [
                    "/path/to/sub-001/eeg/data.set",
                    "/path/to/sub-002/eeg/data.set",
                    "/path/to/sub-003/eeg/data.set",
                    "/path/to/sub-004/eeg/data.set"
                ]
            }
        },
        "feature_extraction": {
            "output_format": "ml"
        },
        "data_leakage_prevention": {
            "strategy": "Transform all data together (intra subject split) (no split - fastest, and potential data leakage)"
        },
        "feature_transformation": {
            "transformations": "Dummy (+1)",
            "synthetic": "None"
        }
    }
    
    # Create temporary config file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    try:
        config_handler = UnifiedConfigHandler(temp_config_path)
        pipeline = FeaturePipeline(config_handler)
        
        # Test fit_transform
        train_df, test_df = pipeline.fit_transform(df)
        
        print(f"📊 Results:")
        print(f"   Train samples: {train_df.count()}")
        print(f"   Test samples: {test_df.count()}")
        
        # Analyze the transformation results
        print(f"\n🔍 Analyzing transformation results:")
        
        # Get sample data
        train_sample = train_df.filter(train_df.SubjectID == "sub-001").filter(train_df.EpochID == 0).collect()[0]
        test_sample = test_df.filter(test_df.SubjectID == "sub-001").filter(test_df.EpochID == 8).collect()[0]
        
        print(f"   Train epoch (original [0,0,0]): {train_sample['features']}")
        print(f"   Test epoch (original [-2,-2,-2]): {test_sample['features']}")
        
        # Calculate "performance" as sum of features (higher is better)
        train_score = sum(train_sample['features'].toArray())
        test_score = sum(test_sample['features'].toArray())
        
        print(f"   Train score (sum): {train_score}")
        print(f"   Test score (sum): {test_score}")
        print(f"   Total score: {train_score + test_score}")
        
        return {
            'strategy': 'all_together',
            'train_score': train_score,
            'test_score': test_score,
            'total_score': train_score + test_score
        }
        
    finally:
        # Clean up temporary file
        os.unlink(temp_config_path)

def test_within_subject_strategy(spark: SparkSession, df):
    """Test 'within subject' strategy"""
    print("\n🎯 TESTING: WITHIN SUBJECT STRATEGY")
    print("-" * 60)
    
    # Config for "within subject split" (same as existing tests)
    config = {
        "test": True,
        "data_input": {
            "groups": {
                "alz": [
                    "/path/to/sub-001/eeg/data.set",
                    "/path/to/sub-002/eeg/data.set",
                    "/path/to/sub-003/eeg/data.set",
                    "/path/to/sub-004/eeg/data.set"
                ]
            }
        },
        "feature_extraction": {
            "output_format": "ml"
        },
        "data_leakage_prevention": {
            "strategy": "Within-subject (intra subject split) train/test split (80/20 per subject) - each subject contributes to both train and test"
        },
        "feature_transformation": {
            "transformations": "Dummy (+1)",
            "synthetic": "None"
        },
        "intra_test_train_split": {
            "train_ratio": 0.8,
            "method": "random",
            "seed": 42
        }
    }
    
    # Create temporary config file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    try:
        config_handler = UnifiedConfigHandler(temp_config_path)
        pipeline = FeaturePipeline(config_handler)
        
        # Test fit_transform
        train_df, test_df = pipeline.fit_transform(df)
        
        print(f"📊 Results:")
        print(f"   Train samples: {train_df.count()}")
        print(f"   Test samples: {test_df.count()}")
        
        # Analyze the transformation results
        print(f"\n🔍 Analyzing transformation results:")
        
        # Get sample data
        train_sample = train_df.filter(train_df.SubjectID == "sub-001").filter(train_df.EpochID == 0).collect()[0]
        test_sample = test_df.filter(test_df.SubjectID == "sub-001").filter(test_df.EpochID == 8).collect()[0]
        
        print(f"   Train epoch (original [0,0,0]): {train_sample['features']}")
        print(f"   Test epoch (original [-2,-2,-2]): {test_sample['features']}")
        
        # Calculate "performance" as sum of features (higher is better)
        train_score = sum(train_sample['features'].toArray())
        test_score = sum(test_sample['features'].toArray())
        
        print(f"   Train score (sum): {train_score}")
        print(f"   Test score (sum): {test_score}")
        print(f"   Total score: {train_score + test_score}")
        
        return {
            'strategy': 'within_subject',
            'train_score': train_score,
            'test_score': test_score,
            'total_score': train_score + test_score
        }
        
    finally:
        # Clean up temporary file
        os.unlink(temp_config_path)

def main():
    """Run the advantage demonstration test"""
    print("🚀 ADVANTAGE DEMONSTRATION TEST")
    print("="*80)
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("AdvantageDemoTest") \
        .master("local[2]") \
        .getOrCreate()
    
    try:
        # Create advantage data
        df = create_advantage_data(spark)
        
        # Test "all together" strategy
        all_together_results = test_all_together_strategy(spark, df)
        
        # Test "within subject" strategy  
        within_subject_results = test_within_subject_strategy(spark, df)
        
        # Compare results
        print("\n" + "="*80)
        print("📊 STRATEGY COMPARISON")
        print("="*80)
        
        print(f"All Together Strategy:")
        print(f"   Train Score: {all_together_results['train_score']}")
        print(f"   Test Score:  {all_together_results['test_score']}")
        print(f"   Total Score: {all_together_results['total_score']}")
        
        print(f"\nWithin Subject Strategy:")
        print(f"   Train Score: {within_subject_results['train_score']}")
        print(f"   Test Score:  {within_subject_results['test_score']}")
        print(f"   Total Score: {within_subject_results['total_score']}")
        
        # Calculate differences
        total_diff = all_together_results['total_score'] - within_subject_results['total_score']
        test_diff = all_together_results['test_score'] - within_subject_results['test_score']
        
        print(f"\n🎯 Performance Difference:")
        print(f"   Total Score Difference: {total_diff:+.1f}")
        print(f"   Test Score Difference:  {test_diff:+.1f}")
        
        if total_diff > 0:
            print(f"\n✅ SUCCESS: All Together strategy shows {total_diff:.1f} point advantage!")
            print(f"   This demonstrates the data leakage advantage.")
            print(f"   The 'all together' strategy benefits from seeing test data during fitting.")
        else:
            print(f"\n❌ UNEXPECTED: Within Subject strategy performed better.")
            print(f"   This suggests our test design needs adjustment.")
        
        # Explain the advantage
        print(f"\n📋 EXPLANATION:")
        print(f"   All Together Strategy:")
        print(f"   - Applies +1 to ALL data (both train and test)")
        print(f"   - Test data [-2,-2,-2] becomes [-1,-1,-1] (huge improvement)")
        print(f"   - Train data [0,0,0] becomes [1,1,1] (modest improvement)")
        print(f"   ")
        print(f"   Within Subject Strategy:")
        print(f"   - Applies +1 only to TRAIN data")
        print(f"   - Test data [-2,-2,-2] remains unchanged (no improvement)")
        print(f"   - Train data [0,0,0] becomes [1,1,1] (modest improvement)")
        print(f"   ")
        print(f"   Result: All Together gets the benefit of transforming test data!")
        
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
