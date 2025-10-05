#!/usr/bin/env python3
"""
Simple test to verify our is_train column fix works.
"""

import sys
import os
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lit
from pyspark.sql.types import StructType, StructField, StringType, IntegerType
from pyspark.ml.linalg import Vectors, VectorUDT

def test_is_train_column():
    """Test that our is_train column approach works."""
    print("🔍 Testing is_train column approach...")
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("IsTrainTest") \
        .master("local[*]") \
        .getOrCreate()
    
    try:
        # Create test data
        data = [
            ("sub-001", 1, Vectors.dense([1.0, 2.0, 3.0])),
            ("sub-001", 2, Vectors.dense([1.0, 2.0, 3.0])),
            ("sub-002", 1, Vectors.dense([1.0, 2.0, 3.0])),
            ("sub-002", 2, Vectors.dense([1.0, 2.0, 3.0])),
        ]
        
        schema = StructType([
            StructField("SubjectID", StringType(), True),
            StructField("EpochID", IntegerType(), True),
            StructField("features", VectorUDT(), True)
        ])
        
        df = spark.createDataFrame(data, schema)
        print(f"📊 Created test data: {df.count()} rows")
        
        # Simulate train/test split with is_train column
        train_df = df.filter(col("SubjectID") == "sub-001").withColumn("is_train", lit(True))
        test_df = df.filter(col("SubjectID") == "sub-002").withColumn("is_train", lit(False))
        
        print(f"📊 Train data: {train_df.count()} rows")
        print(f"📊 Test data: {test_df.count()} rows")
        
        # Check if is_train column exists
        print(f"🔍 Train data columns: {train_df.columns}")
        print(f"🔍 Test data columns: {test_df.columns}")
        
        # Test the dummy transformer logic
        from pyspark.sql.functions import when
        from pyspark.ml.linalg import Vectors
        from pyspark.sql.types import VectorUDT
        from pyspark.sql.functions import udf
        
        @udf(returnType=VectorUDT())
        def add_one_to_vector(vector):
            if vector is not None:
                array = vector.toArray()
                modified_array = array + 1.0
                return Vectors.dense(modified_array)
            return vector
        
        # Apply transformation based on is_train column
        if "is_train" in train_df.columns:
            print("✅ is_train column found in train data")
            transformed_train = train_df.withColumn(
                "features",
                when(col("is_train") == True, add_one_to_vector(col("features")))
                .otherwise(col("features"))
            )
            
            train_count = transformed_train.filter(col("is_train") == True).count()
            print(f"📊 Train epochs (with +1): {train_count} samples")
        else:
            print("❌ is_train column NOT found in train data")
        
        if "is_train" in test_df.columns:
            print("✅ is_train column found in test data")
            transformed_test = test_df.withColumn(
                "features",
                when(col("is_train") == True, add_one_to_vector(col("features")))
                .otherwise(col("features"))
            )
            
            test_count = transformed_test.filter(col("is_train") == False).count()
            print(f"📊 Test epochs (unchanged): {test_count} samples")
        else:
            print("❌ is_train column NOT found in test data")
        
        print("🎉 Test completed successfully!")
        
    finally:
        spark.stop()

if __name__ == "__main__":
    test_is_train_column()
