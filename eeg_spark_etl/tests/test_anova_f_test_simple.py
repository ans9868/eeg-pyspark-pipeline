#!/usr/bin/env python3
"""
Simple test script for the ANOVA F-test transformer.
Quick validation of core functionality.
"""

import sys
import tempfile
import yaml
import numpy as np
from pathlib import Path

# Add the parent directory to the path to import the package
sys.path.append(str(Path(__file__).parent.parent.parent))

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.ml.feature import UnivariateFeatureSelector
from eeg_spark_etl.features.transformers import ANOVA_FTestTransformer
from config_handler import UnifiedConfigHandler


def test_anova_simple():
    """Simple test of ANOVA F-test transformer."""
    
    print("🧪 Simple ANOVA F-test Transformer Test")
    print("=" * 50)
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("ANOVA_FTestSimpleTest") \
        .master("local[1]") \
        .getOrCreate()
    
    # Create test data with clear group differences
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("label", IntegerType(), True),
        StructField("features", VectorUDT(), True)
    ])
    
    # Create data where:
    # - Feature 0: High for alz, low for control (should be selected)
    # - Feature 1: High for alz, low for control (should be selected)  
    # - Feature 2: Same for both groups (should not be selected)
    # - Feature 3: Same for both groups (should not be selected)
    # Labels: 0 = control, 1 = alz (one-hot encoded)
    data = [
        # Control group - low values for first 2 features, label = 0
        ("sub-001", 0, Vectors.dense([0.5, 0.3, 1.0, 1.0])),
        ("sub-002", 0, Vectors.dense([0.4, 0.2, 1.0, 1.0])),
        ("sub-003", 0, Vectors.dense([0.6, 0.4, 1.0, 1.0])),
        ("sub-004", 0, Vectors.dense([0.3, 0.1, 1.0, 1.0])),
        ("sub-005", 0, Vectors.dense([0.7, 0.5, 1.0, 1.0])),
        
        # Alzheimer's group - high values for first 2 features, label = 1
        ("sub-006", 1, Vectors.dense([1.5, 1.7, 1.0, 1.0])),
        ("sub-007", 1, Vectors.dense([1.4, 1.6, 1.0, 1.0])),
        ("sub-008", 1, Vectors.dense([1.6, 1.8, 1.0, 1.0])),
        ("sub-009", 1, Vectors.dense([1.3, 1.5, 1.0, 1.0])),
        ("sub-010", 1, Vectors.dense([1.7, 1.9, 1.0, 1.0]))
    ]
    
    df = spark.createDataFrame(data, schema)
    
    print("📊 Test data:")
    df.show(truncate=False)
    
    # Test our transformer
    print("\n🔧 Testing our ANOVA_FTestTransformer...")
    
    config = {
        'test': True,
        'feature_extraction': {'output_format': 'ml'},
        'feature_transformation': {
            'transformations': ['ANOVA F-test'],
            'anova_selection_mode': 'numTopFeatures',
            'anova_selection_threshold': 2,  # Select top 2 features
            'anova_label_type': 'categorical',
            'anova_use_case': 'Group classification (control vs patient)'
        }
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    config_handler = UnifiedConfigHandler(temp_config_path)
    transformer = ANOVA_FTestTransformer(config_handler)
    
    # Fit and transform
    transformer.fit(df)
    transformed_df = transformer.transform(df)
    
    print(f"✅ Selected features: {transformer.selector_model.selectedFeatures}")
    print("📊 Transformed data:")
    transformed_df.show(truncate=False)
    
    # Test direct PySpark implementation
    print("\n🔧 Testing direct PySpark UnivariateFeatureSelector...")
    
    selector = UnivariateFeatureSelector(
        featuresCol="features",
        outputCol="selected_features",
        labelCol="label",
        selectionMode="numTopFeatures"
    ).setFeatureType("continuous").setLabelType("categorical").setSelectionThreshold(2)
    
    selector_model = selector.fit(df)
    direct_transformed_df = selector_model.transform(df)
    
    print(f"✅ Selected features: {selector_model.selectedFeatures}")
    print("📊 Direct PySpark transformed data:")
    direct_transformed_df.select("label", "selected_features").show(truncate=False)
    
    # Compare results
    print("\n✅ Comparison:")
    our_selected = transformer.selector_model.selectedFeatures
    direct_selected = selector_model.selectedFeatures
    
    print(f"Our transformer selected: {our_selected}")
    print(f"Direct PySpark selected:  {direct_selected}")
    print(f"Results match: {'✅' if our_selected == direct_selected else '❌'}")
    
    # Verify that the most discriminative features were selected
    expected_features = [0, 1]  # First two features should be most discriminative
    print(f"Expected features [0, 1] (most discriminative): {'✅' if set(our_selected) == set(expected_features) else '❌'}")
    
    # Clean up
    import os
    os.unlink(temp_config_path)
    spark.stop()
    
    print("\n🎉 Simple ANOVA F-test test completed successfully!")


if __name__ == "__main__":
    test_anova_simple()
