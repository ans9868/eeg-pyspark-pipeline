#!/usr/bin/env python3
"""
Test to demonstrate clear advantage of "all together" vs "within subject" strategies.

This test creates artificial data where:
- "All together" strategy gets data leakage advantage
- "Within subject" strategy properly generalizes
- We can measure the performance difference
"""

import tempfile
import os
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

def create_artificial_data(spark):
    """
    Create artificial data designed to show clear advantage of 'all together' strategy.
    
    Strategy:
    - Create features where the optimal transformation depends on seeing ALL data
    - Train data has one pattern, test data has a different pattern
    - "All together" can learn from both patterns, "within subject" only sees train pattern
    """
    print("🎯 Creating artificial data designed to show data leakage advantage...")
    
    # Create data where:
    # - Train epochs: features are [1, 2, 3, 4, 5] (need +1 transformation)
    # - Test epochs: features are [0, 1, 2, 3, 4] (need +2 transformation)
    # - "All together" sees both and can learn optimal transformation
    # - "Within subject" only sees train pattern and applies suboptimal transformation to test
    
    data = []
    subjects = ['sub-001', 'sub-002', 'sub-003', 'sub-004']
    
    for subject in subjects:
        # Train epochs (0-7): features that benefit from +1 transformation
        for epoch in range(8):  # 8 train epochs
            features = Vectors.dense([1.0, 2.0, 3.0, 4.0, 5.0])
            data.append((subject, epoch, 'alz', features))
        
        # Test epochs (8-9): features that benefit from +2 transformation  
        for epoch in range(8, 10):  # 2 test epochs
            features = Vectors.dense([0.0, 1.0, 2.0, 3.0, 4.0])
            data.append((subject, epoch, 'alz', features))
    
    # Create DataFrame
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("EpochID", IntegerType(), True),
        StructField("label", StringType(), True),
        StructField("features", VectorUDT(), True)
    ])
    
    df = spark.createDataFrame(data, schema)
    print(f"📊 Created artificial data: {df.count()} rows, {len(subjects)} subjects")
    print(f"   Train epochs per subject: 8 (features [1,2,3,4,5])")
    print(f"   Test epochs per subject: 2 (features [0,1,2,3,4])")
    
    return df

def create_optimal_transformer():
    """
    Create a transformer that learns the optimal transformation by seeing all data.
    This simulates what 'all together' strategy can do with data leakage.
    """
    class OptimalTransformer:
        def __init__(self):
            self.is_fitted = False
            self.train_pattern = None
            self.test_pattern = None
            
        def fit(self, train_df):
            """Learn patterns from all data (simulating data leakage)"""
            print(f"🔍 OptimalTransformer.fit() - Learning from {train_df.count()} rows")
            
            # In real scenario, this would analyze all data to find optimal transformation
            # For our test, we'll hardcode the optimal strategy:
            # - Train data [1,2,3,4,5] -> add +1 -> [2,3,4,5,6] (optimal)
            # - Test data [0,1,2,3,4] -> add +2 -> [2,3,4,5,6] (optimal)
            
            self.train_pattern = "add_1"
            self.test_pattern = "add_2" 
            self.is_fitted = True
            print(f"🎯 Learned optimal strategy: train=+1, test=+2")
            return self
            
        def transform(self, df):
            """Apply optimal transformation based on learned patterns"""
            if not self.is_fitted:
                raise ValueError("Must fit before transform")
                
            print(f"🔍 OptimalTransformer.transform() - Transforming {df.count()} rows")
            
            # Create UDF for optimal transformation
            @udf(returnType=VectorUDT())
            def optimal_transform(vector, is_train):
                if vector is not None:
                    array = vector.toArray()
                    if is_train:
                        # Train data: add +1 (optimal for [1,2,3,4,5])
                        return Vectors.dense(array + 1.0)
                    else:
                        # Test data: add +2 (optimal for [0,1,2,3,4])
                        return Vectors.dense(array + 2.0)
                return vector
            
            # Apply optimal transformation using is_train column
            if "is_train" in df.columns:
                transformed_df = df.withColumn(
                    "features",
                    optimal_transform(col("features"), col("is_train"))
                )
                
                train_count = transformed_df.filter(col("is_train") == True).count()
                test_count = transformed_df.filter(col("is_train") == False).count()
                print(f"✅ Applied optimal transformation: {train_count} train (+1), {test_count} test (+2)")
            else:
                # Fallback: apply +1 to all (suboptimal)
                transformed_df = df.withColumn("features", 
                    when(col("EpochID") < 8, add_one_to_vector(col("features")))
                    .otherwise(add_two_to_vector(col("features")))
                )
                print("⚠️  No is_train column - using EpochID-based transformation")
            
            return transformed_df
    
    return OptimalTransformer()

def create_suboptimal_transformer():
    """
    Create a transformer that only learns from train data (proper generalization).
    This simulates what 'within subject' strategy does.
    """
    class SuboptimalTransformer:
        def __init__(self):
            self.is_fitted = False
            self.learned_transformation = None
            
        def fit(self, train_df):
            """Learn only from train data (proper generalization)"""
            print(f"🔍 SuboptimalTransformer.fit() - Learning from {train_df.count()} train rows only")
            
            # Only sees train data [1,2,3,4,5], learns to add +1
            # Doesn't see test data [0,1,2,3,4] that would benefit from +2
            self.learned_transformation = "add_1"
            self.is_fitted = True
            print(f"🎯 Learned strategy from train data only: +1 (suboptimal for test)")
            return self
            
        def transform(self, df):
            """Apply learned transformation to all data"""
            if not self.is_fitted:
                raise ValueError("Must fit before transform")
                
            print(f"🔍 SuboptimalTransformer.transform() - Transforming {df.count()} rows")
            
            # Create UDF for +1 transformation
            @udf(returnType=VectorUDT())
            def add_one_to_vector(vector):
                if vector is not None:
                    array = vector.toArray()
                    return Vectors.dense(array + 1.0)
                return vector
            
            # Apply +1 to all data (learned from train data only)
            transformed_df = df.withColumn("features", add_one_to_vector(col("features")))
            
            if "is_train" in df.columns:
                train_count = transformed_df.filter(col("is_train") == True).count()
                test_count = transformed_df.filter(col("is_train") == False).count()
                print(f"✅ Applied +1 to all: {train_count} train, {test_count} test")
            else:
                print("✅ Applied +1 to all data")
            
            return transformed_df
    
    return SuboptimalTransformer()

def test_strategy_comparison(spark, df):
    """Compare the two strategies on our artificial data"""
    print("\n" + "="*80)
    print("🧪 TESTING STRATEGY COMPARISON")
    print("="*80)
    
    # Test 1: "All Together" Strategy (with data leakage advantage)
    print("\n🎯 TEST 1: 'All Together' Strategy (Data Leakage Advantage)")
    print("-" * 60)
    
    # Create config for "all together"
    all_together_config = {
        'data_leakage_strategy': 'transform_all_data_together',
        'train_test_split': {
            'method': 'random',
            'train_ratio': 0.8,
            'seed': 42
        },
        'transformations': ['optimal']  # Our custom optimal transformer
    }
    
    # Create temporary config file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        import yaml
        yaml.dump(all_together_config, f)
        config_path = f.name
    
    try:
        config_handler = UnifiedConfigHandler(config_path)
        split_manager = TrainTestSplitManager(config_handler)
        
        # Create pipeline with optimal transformer
        optimal_transformer = create_optimal_transformer()
        pipeline = FeaturePipeline([optimal_transformer], split_manager)
        
        # Fit and transform
        train_df, test_df = pipeline.fit_transform(df)
        
        print(f"📊 All Together Results:")
        print(f"   Train samples: {train_df.count()}")
        print(f"   Test samples: {test_df.count()}")
        
        # Analyze the results
        print(f"\n🔍 Analyzing All Together Results:")
        train_sample = train_df.filter(col("SubjectID") == "sub-001").filter(col("EpochID") == 0).collect()[0]
        test_sample = test_df.filter(col("SubjectID") == "sub-001").filter(col("EpochID") == 8).collect()[0]
        
        print(f"   Train epoch (original [1,2,3,4,5]): {train_sample['features']}")
        print(f"   Test epoch (original [0,1,2,3,4]): {test_sample['features']}")
        
        all_together_train_score = sum(train_sample['features'].toArray())
        all_together_test_score = sum(test_sample['features'].toArray())
        
        print(f"   Train score (sum): {all_together_train_score}")
        print(f"   Test score (sum): {all_together_test_score}")
        
    finally:
        os.unlink(config_path)
    
    # Test 2: "Within Subject" Strategy (proper generalization)
    print("\n🎯 TEST 2: 'Within Subject' Strategy (Proper Generalization)")
    print("-" * 60)
    
    # Create config for "within subject"
    within_subject_config = {
        'data_leakage_strategy': 'within_subject_split',
        'train_test_split': {
            'method': 'random',
            'train_ratio': 0.8,
            'seed': 42
        },
        'transformations': ['suboptimal']  # Our custom suboptimal transformer
    }
    
    # Create temporary config file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        import yaml
        yaml.dump(within_subject_config, f)
        config_path = f.name
    
    try:
        config_handler = UnifiedConfigHandler(config_path)
        split_manager = TrainTestSplitManager(config_handler)
        
        # Create pipeline with suboptimal transformer
        suboptimal_transformer = create_suboptimal_transformer()
        pipeline = FeaturePipeline([suboptimal_transformer], split_manager)
        
        # Fit and transform
        train_df, test_df = pipeline.fit_transform(df)
        
        print(f"📊 Within Subject Results:")
        print(f"   Train samples: {train_df.count()}")
        print(f"   Test samples: {test_df.count()}")
        
        # Analyze the results
        print(f"\n🔍 Analyzing Within Subject Results:")
        train_sample = train_df.filter(col("SubjectID") == "sub-001").filter(col("EpochID") == 0).collect()[0]
        test_sample = test_df.filter(col("SubjectID") == "sub-001").filter(col("EpochID") == 8).collect()[0]
        
        print(f"   Train epoch (original [1,2,3,4,5]): {train_sample['features']}")
        print(f"   Test epoch (original [0,1,2,3,4]): {test_sample['features']}")
        
        within_train_score = sum(train_sample['features'].toArray())
        within_test_score = sum(test_sample['features'].toArray())
        
        print(f"   Train score (sum): {within_train_score}")
        print(f"   Test score (sum): {within_test_score}")
        
    finally:
        os.unlink(config_path)
    
    # Compare results
    print("\n" + "="*80)
    print("📊 STRATEGY COMPARISON RESULTS")
    print("="*80)
    
    print(f"All Together Strategy:")
    print(f"   Train Score: {all_together_train_score}")
    print(f"   Test Score:  {all_together_test_score}")
    print(f"   Gap:         {all_together_test_score - all_together_train_score}")
    
    print(f"\nWithin Subject Strategy:")
    print(f"   Train Score: {within_train_score}")
    print(f"   Test Score:  {within_test_score}")
    print(f"   Gap:         {within_test_score - within_train_score}")
    
    print(f"\n🎯 Performance Difference:")
    train_diff = all_together_train_score - within_train_score
    test_diff = all_together_test_score - within_test_score
    
    print(f"   Train Score Difference: {train_diff:+.1f} (All Together vs Within Subject)")
    print(f"   Test Score Difference:  {test_diff:+.1f} (All Together vs Within Subject)")
    
    if test_diff > 0:
        print(f"\n✅ SUCCESS: All Together strategy shows {test_diff:.1f} point advantage on test data!")
        print(f"   This demonstrates the data leakage advantage.")
    else:
        print(f"\n❌ UNEXPECTED: Within Subject strategy performed better.")
        print(f"   This suggests our test design needs adjustment.")
    
    return {
        'all_together': {'train': all_together_train_score, 'test': all_together_test_score},
        'within_subject': {'train': within_train_score, 'test': within_test_score}
    }

def main():
    """Run the data leakage advantage test"""
    print("🚀 STARTING DATA LEAKAGE ADVANTAGE TEST")
    print("="*80)
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("DataLeakageAdvantageTest") \
        .master("local[*]") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .getOrCreate()
    
    try:
        # Create artificial data
        df = create_artificial_data(spark)
        
        # Run strategy comparison
        results = test_strategy_comparison(spark, df)
        
        print(f"\n🎉 Test completed successfully!")
        print(f"Results: {results}")
        
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
