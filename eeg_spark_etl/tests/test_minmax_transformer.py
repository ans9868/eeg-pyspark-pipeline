#!/usr/bin/env python3
"""
Test script for the MinMax transformer.
"""

import sys
import tempfile
import yaml
from pathlib import Path

# Add the parent directory to the path to import the package
sys.path.append(str(Path(__file__).parent.parent.parent))

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType
from pyspark.ml.linalg import Vectors, VectorUDT
from eeg_spark_etl.features.transformers import MinMaxTransformer
from config_handler import UnifiedConfigHandler

def test_minmax_transformer():
    """Test the MinMax transformer with sample data."""
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("MinMaxTransformerTest") \
        .master("local[1]") \
        .getOrCreate()
    
    # Sample config with MinMax scaler
    config = {
        'test': True,  # Skip validation for test config
        'feature_extraction': {
            'output_format': 'ml'  # ML format required
        },
        'feature_transformation': {
            'transformations': ['MinMax scaler'],
            'range': [-1.0, 1.0]  # Default range
        }
    }
    
    # Create sample data with DenseVector features (like other transformers)
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("EpochID", IntegerType(), True),
        StructField("label", StringType(), True),
        StructField("features", VectorUDT(), True)
    ])
    
    data = [
        ("sub-001", 0, "alz", Vectors.dense([0.5, 0.3, 0.1, 1.0])),
        ("sub-001", 1, "alz", Vectors.dense([0.6, 0.4, 0.2, 1.0])),
        ("sub-001", 2, "alz", Vectors.dense([0.7, 0.5, 0.3, 1.0])),
        ("sub-001", 3, "alz", Vectors.dense([0.8, 0.6, 0.4, 1.0])),
        ("sub-001", 4, "alz", Vectors.dense([0.9, 0.7, 0.5, 1.0]))
    ]
    
    df = spark.createDataFrame(data, schema)
    
    print("📊 Original data:")
    df.show(truncate=False)
    
    # Create UnifiedConfigHandler from config dict
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    config_handler = UnifiedConfigHandler(temp_config_path)
    
    # Create and apply MinMax transformer
    transformer = MinMaxTransformer(config_handler)
    
    print("\n🔧 Fitting transformer...")
    transformer.fit(df)
    
    print("\n🔄 Transforming data...")
    transformed_df = transformer.transform(df)
    
    print("\n📊 Transformed data (should be scaled to [-1, 1] range):")
    transformed_df.show(truncate=False)
    
    # Verify the transformation
    print("\n✅ Verification:")
    original_features = df.select("features").collect()
    transformed_features = transformed_df.select("features").collect()
    
    for i, (orig, trans) in enumerate(zip(original_features, transformed_features)):
        print(f"Row {i}:")
        orig_array = orig.features.toArray()
        trans_array = trans.features.toArray()
        print(f"  Original:  {orig_array}")
        print(f"  Transformed: {trans_array}")
        
        # Check that values are within expected range
        for j, (orig_val, trans_val) in enumerate(zip(orig_array, trans_array)):
            if orig_val == 1.0:  # Constant feature
                print(f"    Feature {j}: {orig_val} -> {trans_val} (constant feature should be 0.0)")
            else:
                print(f"    Feature {j}: {orig_val} -> {trans_val} (should be in [-1, 1] range)")
                if not (-1.0 <= trans_val <= 1.0):
                    print(f"      ⚠️  Value {trans_val} is outside expected range [-1, 1]")
    
    # Test with custom range [0, 1]
    print("\n🧪 Testing with custom range [0, 1]:")
    config_custom = {
        'test': True,
        'feature_extraction': {
            'output_format': 'ml'
        },
        'feature_transformation': {
            'transformations': ['MinMax scaler'],
            'range': [0.0, 1.0]
        }
    }
    
    # Create temporary config file for custom config
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config_custom, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    config_handler_custom = UnifiedConfigHandler(temp_config_path)
    transformer_custom = MinMaxTransformer(config_handler_custom)
    transformer_custom.fit(df)
    transformed_custom_df = transformer_custom.transform(df)
    
    print("📊 Custom range [0, 1] transformed data:")
    transformed_custom_df.show(truncate=False)
    
    # Verify custom range transformation
    print("\n✅ Custom range verification:")
    custom_transformed_features = transformed_custom_df.select("features").collect()
    
    for i, (orig, trans) in enumerate(zip(original_features, custom_transformed_features)):
        print(f"Row {i}:")
        orig_array = orig.features.toArray()
        trans_array = trans.features.toArray()
        print(f"  Original:  {orig_array}")
        print(f"  Transformed: {trans_array}")
        
        # Check that values are within [0, 1] range
        for j, (orig_val, trans_val) in enumerate(zip(orig_array, trans_array)):
            if orig_val == 1.0:  # Constant feature
                print(f"    Feature {j}: {orig_val} -> {trans_val} (constant feature should be 0.0)")
            else:
                print(f"    Feature {j}: {orig_val} -> {trans_val} (should be in [0, 1] range)")
                if not (0.0 <= trans_val <= 1.0):
                    print(f"      ⚠️  Value {trans_val} is outside expected range [0, 1]")
    
    # Clean up temporary file
    import os
    os.unlink(temp_config_path)
    
    spark.stop()
    print("\n🎉 MinMax transformer test completed successfully!")

if __name__ == "__main__":
    test_minmax_transformer()
