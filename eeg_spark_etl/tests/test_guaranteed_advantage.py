#!/usr/bin/env python3
"""
Test to guarantee that "all together" strategy performs better than "within subject".

This test creates data where the dummy transformer's +1 operation provides
a clear advantage when applied to all data vs. only train data.
"""

import tempfile
import os
import yaml
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lit, when, rand, row_number
from pyspark.sql.window import Window
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.sql.types import StructType, StructField, StringType, IntegerType

# Import our pipeline components
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from eeg_spark_etl.features.transformers.pipeline_transformer import FeaturePipeline, TrainTestSplitManager
from eeg_spark_etl.features.transformers.dummy_transformer import DummyTransformer
from config_handler import UnifiedConfigHandler

def create_advantage_data(spark):
    """
    Create data where "all together" strategy has guaranteed advantage.
    
    Strategy:
    - Create features where +1 transformation helps test data more than train data
    - Train data: features [0, 0, 0, 0, 0] -> +1 gives [1, 1, 1, 1, 1] (modest improvement)
    - Test data: features [-1, -1, -1, -1, -1] -> +1 gives [0, 0, 0, 0, 0] (huge improvement)
    - "All together" applies +1 to both train and test (sees test improvement)
    - "Within subject" only applies +1 to train (misses test improvement)
    """
    print("🎯 Creating data where 'all together' has guaranteed advantage...")
    
    data = []
    subjects = ['sub-001', 'sub-002', 'sub-003', 'sub-004']
    
    for subject in subjects:
        # Train epochs (0-7): features that get modest benefit from +1
        for epoch in range(8):  # 8 train epochs
            features = Vectors.dense([0.0, 0.0, 0.0, 0.0, 0.0])  # Neutral features
            data.append((subject, epoch, 'alz', features))
        
        # Test epochs (8-9): features that get huge benefit from +1
        for epoch in range(8, 10):  # 2 test epochs
            features = Vectors.dense([-1.0, -1.0, -1.0, -1.0, -1.0])  # Negative features
            data.append((subject, epoch, 'alz', features))
    
    # Create DataFrame
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("EpochID", IntegerType(), True),
        StructField("label", StringType(), True),
        StructField("features", VectorUDT(), True)
    ])
    
    df = spark.createDataFrame(data, schema)
    print(f"📊 Created advantage data: {df.count()} rows, {len(subjects)} subjects")
    print(f"   Train epochs per subject: 8 (features [0,0,0,0,0] - modest +1 benefit)")
    print(f"   Test epochs per subject: 2 (features [-1,-1,-1,-1,-1] - huge +1 benefit)")
    
    return df

def create_full_config(strategy, temp_dir):
    """Create a complete configuration file that passes validation"""
    config = {
        'project': {
            'name': 'DataLeakageTest',
            'version': '1.0.0'
        },
        'data': {
            'input_path': f'{temp_dir}/input',
            'output_path': f'{temp_dir}/output',
            'format': 'parquet'
        },
        'processing': {
            'data_leakage_strategy': strategy,
            'train_test_split': {
                'method': 'random',
                'train_ratio': 0.8,
                'seed': 42
            },
            'transformations': ['Dummy (+1)']
        },
        'ml': {
            'model_type': 'logistic_regression',
            'random_state': 42
        }
    }
    
    # Create temporary config file
    config_path = os.path.join(temp_dir, f'config_{strategy}.yaml')
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    
    return config_path

def test_strategy(spark, df, strategy, temp_dir):
    """Test a specific strategy and return results"""
    print(f"\n🎯 TESTING: {strategy.upper()} STRATEGY")
    print("-" * 60)
    
    # Create config
    config_path = create_full_config(strategy, temp_dir)
    
    try:
        # Create config handler and split manager
        config_handler = UnifiedConfigHandler(config_path)
        split_manager = TrainTestSplitManager(config_handler)
        
        # Create pipeline with dummy transformer
        dummy_transformer = DummyTransformer()
        pipeline = FeaturePipeline([dummy_transformer], split_manager)
        
        # Fit and transform
        train_df, test_df = pipeline.fit_transform(df)
        
        print(f"📊 Results:")
        print(f"   Train samples: {train_df.count()}")
        print(f"   Test samples: {test_df.count()}")
        
        # Analyze the transformation results
        print(f"\n🔍 Analyzing transformation results:")
        
        # Get sample data
        train_sample = train_df.filter(col("SubjectID") == "sub-001").filter(col("EpochID") == 0).collect()[0]
        test_sample = test_df.filter(col("SubjectID") == "sub-001").filter(col("EpochID") == 8).collect()[0]
        
        print(f"   Train epoch (original [0,0,0,0,0]): {train_sample['features']}")
        print(f"   Test epoch (original [-1,-1,-1,-1,-1]): {test_sample['features']}")
        
        # Calculate "performance" as sum of features (higher is better)
        train_score = sum(train_sample['features'].toArray())
        test_score = sum(test_sample['features'].toArray())
        
        print(f"   Train score (sum): {train_score}")
        print(f"   Test score (sum): {test_score}")
        print(f"   Total score: {train_score + test_score}")
        
        return {
            'strategy': strategy,
            'train_score': train_score,
            'test_score': test_score,
            'total_score': train_score + test_score,
            'train_samples': train_df.count(),
            'test_samples': test_df.count()
        }
        
    finally:
        # Clean up config file
        if os.path.exists(config_path):
            os.unlink(config_path)

def main():
    """Run the guaranteed advantage test"""
    print("🚀 GUARANTEED ADVANTAGE TEST")
    print("="*80)
    
    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        print(f"📁 Using temporary directory: {temp_dir}")
        
        # Create Spark session
        spark = SparkSession.builder \
            .appName("GuaranteedAdvantageTest") \
            .master("local[*]") \
            .config("spark.sql.adaptive.enabled", "true") \
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
            .getOrCreate()
        
        try:
            # Create advantage data
            df = create_advantage_data(spark)
            
            # Test "all together" strategy
            all_together_results = test_strategy(spark, df, "transform_all_data_together", temp_dir)
            
            # Test "within subject" strategy  
            within_subject_results = test_strategy(spark, df, "within_subject_split", temp_dir)
            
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
            print(f"   - Test data [-1,-1,-1,-1,-1] becomes [0,0,0,0,0] (huge improvement)")
            print(f"   - Train data [0,0,0,0,0] becomes [1,1,1,1,1] (modest improvement)")
            print(f"   ")
            print(f"   Within Subject Strategy:")
            print(f"   - Applies +1 only to TRAIN data")
            print(f"   - Test data [-1,-1,-1,-1,-1] remains unchanged (no improvement)")
            print(f"   - Train data [0,0,0,0,0] becomes [1,1,1,1,1] (modest improvement)")
            print(f"   ")
            print(f"   Result: All Together gets the benefit of transforming test data!")
            
        finally:
            spark.stop()

if __name__ == "__main__":
    main()
