#!/usr/bin/env python3
"""
Test script for the ANOVA F-test transformer.
Tests both our custom transformer and direct PySpark ML implementation for comparison.
"""

import sys
import tempfile
import yaml
import numpy as np
from pathlib import Path

# Add the parent directory to the path to import the package
sys.path.append(str(Path(__file__).parent.parent.parent))

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.ml.feature import UnivariateFeatureSelector
from eeg_spark_etl.features.transformers import ANOVA_FTestTransformer
from config_handler import UnifiedConfigHandler


def create_test_data(spark, num_groups=2, samples_per_group=10, num_features=5):
    """
    Create synthetic test data for ANOVA F-test.
    
    Args:
        spark: SparkSession
        num_groups: Number of groups (2 or 3)
        samples_per_group: Number of samples per group
        num_features: Number of features
        
    Returns:
        DataFrame with features and labels
    """
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("EpochID", IntegerType(), True),
        StructField("label", IntegerType(), True),
        StructField("features", VectorUDT(), True)
    ])
    
    data = []
    np.random.seed(42)  # For reproducible results
    
    if num_groups == 2:
        groups = ["control", "alz"]
    else:  # num_groups == 3
        groups = ["control", "mci", "alz"]
    
    for group_idx, group in enumerate(groups):
        for sample_idx in range(samples_per_group):
            # Create features with group-specific patterns
            if group == "control":
                # Control group: lower values for first 2 features, higher for last 2
                features = np.random.normal([0.5, 0.3, 1.0, 1.2, 1.0], 0.1, num_features)
            elif group == "mci":
                # MCI group: medium values
                features = np.random.normal([1.0, 1.0, 1.0, 1.0, 1.0], 0.1, num_features)
            else:  # alz
                # Alzheimer's group: higher values for first 2 features, lower for last 2
                features = np.random.normal([1.5, 1.7, 1.0, 0.8, 1.0], 0.1, num_features)
            
            # Ensure non-negative values
            features = np.maximum(features, 0.0)
            
            data.append((
                f"sub-{group_idx:03d}-{sample_idx:03d}",
                sample_idx,
                group_idx,  # Use numeric label instead of string
                Vectors.dense(features.tolist())
            ))
    
    return spark.createDataFrame(data, schema)


def test_anova_f_test_transformer():
    """Test the ANOVA F-test transformer with different configurations."""
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("ANOVA_FTestTransformerTest") \
        .master("local[2]") \
        .getOrCreate()
    
    print("🧪 Testing ANOVA F-test Transformer")
    print("=" * 60)
    
    # Test configurations
    test_configs = [
        {
            "name": "2 Groups - numTopFeatures",
            "num_groups": 2,
            "selection_mode": "numTopFeatures",
            "selection_threshold": 3,
            "use_case": "Group classification (control vs patient)"
        },
        {
            "name": "2 Groups - percentile",
            "num_groups": 2,
            "selection_mode": "percentile",
            "selection_threshold": 0.6,
            "use_case": "Group classification (control vs patient)"
        },
        {
            "name": "2 Groups - fpr",
            "num_groups": 2,
            "selection_mode": "fpr",
            "selection_threshold": 0.05,
            "use_case": "Group classification (control vs patient)"
        },
        {
            "name": "3 Groups - numTopFeatures",
            "num_groups": 3,
            "selection_mode": "numTopFeatures",
            "selection_threshold": 2,
            "use_case": "Group classification (control vs patient)"
        },
        {
            "name": "3 Groups - fdr",
            "num_groups": 3,
            "selection_mode": "fdr",
            "selection_threshold": 0.1,
            "use_case": "Group classification (control vs patient)"
        }
    ]
    
    for config in test_configs:
        print(f"\n🔬 Testing: {config['name']}")
        print("-" * 40)
        
        # Create test data
        df = create_test_data(
            spark, 
            num_groups=config['num_groups'], 
            samples_per_group=15, 
            num_features=5
        )
        
        print(f"📊 Created test data: {config['num_groups']} groups, {df.count()} samples, 5 features")
        print("Sample data:")
        df.select("label", "features").show(5, truncate=False)
        
        # Test our custom transformer
        print(f"\n🔧 Testing our ANOVA_FTestTransformer...")
        our_results = test_our_transformer(df, config)
        
        # Test direct PySpark ML implementation
        print(f"\n🔧 Testing direct PySpark UnivariateFeatureSelector...")
        direct_results = test_direct_pyspark(df, config)
        
        # Compare results
        print(f"\n✅ Comparing results...")
        compare_results(our_results, direct_results, config)
    
    spark.stop()
    print("\n🎉 All ANOVA F-test transformer tests completed successfully!")


def test_our_transformer(df, config):
    """Test our custom ANOVA_FTestTransformer."""
    
    # Create config for our transformer
    transformer_config = {
        'test': True,  # Skip validation for test config
        'feature_extraction': {
            'output_format': 'ml'  # ML format required
        },
        'feature_transformation': {
            'transformations': ['ANOVA F-test'],
            'anova_selection_mode': config['selection_mode'],
            'anova_selection_threshold': config['selection_threshold'],
            'anova_label_type': 'categorical',
            'anova_use_case': config['use_case']
        }
    }
    
    # Create temporary config file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(transformer_config, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    config_handler = UnifiedConfigHandler(temp_config_path)
    
    # Create and test our transformer
    transformer = ANOVA_FTestTransformer(config_handler)
    
    print(f"   Selection mode: {config['selection_mode']}")
    print(f"   Selection threshold: {config['selection_threshold']}")
    
    # Fit the transformer
    transformer.fit(df)
    
    # Transform the data
    transformed_df = transformer.transform(df)
    
    # Get results
    selected_features = transformer.selector_model.selectedFeatures
    output_dimension = len(selected_features)
    
    print(f"   Selected {output_dimension} features: {selected_features}")
    
    # Show sample transformed data
    print("   Sample transformed data:")
    transformed_df.select("label", "features").show(3, truncate=False)
    
    # Clean up
    import os
    os.unlink(temp_config_path)
    
    return {
        'selected_features': selected_features,
        'output_dimension': output_dimension,
        'transformed_df': transformed_df,
        'selector_model': transformer.selector_model
    }


def test_direct_pyspark(df, config):
    """Test direct PySpark ML UnivariateFeatureSelector."""
    
    # Create direct PySpark selector
    selector = UnivariateFeatureSelector(
        featuresCol="features",
        outputCol="selected_features",
        labelCol="label",
        selectionMode=config['selection_mode']
    ).setFeatureType("continuous").setLabelType("categorical").setSelectionThreshold(config['selection_threshold'])
    
    print(f"   Selection mode: {config['selection_mode']}")
    print(f"   Selection threshold: {config['selection_threshold']}")
    
    # Fit the selector
    selector_model = selector.fit(df)
    
    # Transform the data
    transformed_df = selector_model.transform(df)
    
    # Get results
    selected_features = selector_model.selectedFeatures
    output_dimension = len(selected_features)
    
    print(f"   Selected {output_dimension} features: {selected_features}")
    
    # Show sample transformed data
    print("   Sample transformed data:")
    transformed_df.select("label", "selected_features").show(3, truncate=False)
    
    return {
        'selected_features': selected_features,
        'output_dimension': output_dimension,
        'transformed_df': transformed_df,
        'selector_model': selector_model
    }


def compare_results(our_results, direct_results, config):
    """Compare results from our transformer and direct PySpark implementation."""
    
    print(f"   📊 Feature selection comparison:")
    print(f"      Our transformer: {our_results['selected_features']}")
    print(f"      Direct PySpark:  {direct_results['selected_features']}")
    
    # Check if selected features are the same
    features_match = our_results['selected_features'] == direct_results['selected_features']
    print(f"      Features match: {'✅' if features_match else '❌'}")
    
    # Check output dimensions
    dim_match = our_results['output_dimension'] == direct_results['output_dimension']
    print(f"      Dimensions match: {'✅' if dim_match else '❌'}")
    
    # Compare transformed data (first few rows)
    print(f"   📊 Transformed data comparison:")
    
    # Get first few rows from both results
    our_sample = our_results['transformed_df'].select("features").collect()[:3]
    direct_sample = direct_results['transformed_df'].select("selected_features").collect()[:3]
    
    data_matches = True
    for i, (our_row, direct_row) in enumerate(zip(our_sample, direct_sample)):
        our_features = our_row.features.toArray()
        direct_features = direct_row.selected_features.toArray()
        
        # Check if arrays are approximately equal
        arrays_match = np.allclose(our_features, direct_features, rtol=1e-10)
        data_matches = data_matches and arrays_match
        
        print(f"      Row {i}: {'✅' if arrays_match else '❌'}")
        if not arrays_match:
            print(f"         Our:      {our_features}")
            print(f"         Direct:   {direct_features}")
            print(f"         Diff:     {our_features - direct_features}")
    
    print(f"      Data matches: {'✅' if data_matches else '❌'}")
    
    # Overall test result
    overall_success = features_match and dim_match and data_matches
    print(f"   🎯 Overall test result: {'✅ PASS' if overall_success else '❌ FAIL'}")
    
    if not overall_success:
        print(f"   ⚠️  Test failed for configuration: {config['name']}")
        raise AssertionError(f"ANOVA F-test transformer test failed for {config['name']}")
    
    return overall_success


def test_edge_cases():
    """Test edge cases for ANOVA F-test transformer."""
    
    print("\n🧪 Testing Edge Cases")
    print("=" * 60)
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("ANOVA_FTestTransformerEdgeCases") \
        .master("local[1]") \
        .getOrCreate()
    
    # Test 1: All features are identical (should handle gracefully)
    print("\n🔬 Test 1: Identical features")
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("label", IntegerType(), True),
        StructField("features", VectorUDT(), True)
    ])
    
    # Create data where all features are identical
    data = [
        ("sub-001", 0, Vectors.dense([1.0, 1.0, 1.0, 1.0])),
        ("sub-002", 0, Vectors.dense([1.0, 1.0, 1.0, 1.0])),
        ("sub-003", 1, Vectors.dense([1.0, 1.0, 1.0, 1.0])),
        ("sub-004", 1, Vectors.dense([1.0, 1.0, 1.0, 1.0]))
    ]
    
    df_identical = spark.createDataFrame(data, schema)
    
    try:
        # Test with numTopFeatures
        config = {
            'test': True,
            'feature_extraction': {'output_format': 'ml'},
            'feature_transformation': {
                'transformations': ['ANOVA F-test'],
                'anova_selection_mode': 'numTopFeatures',
                'anova_selection_threshold': 2,
                'anova_label_type': 'categorical',
                'anova_use_case': 'Group classification (control vs patient)'
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            yaml.dump(config, temp_file, default_flow_style=False)
            temp_config_path = temp_file.name
        
        config_handler = UnifiedConfigHandler(temp_config_path)
        transformer = ANOVA_FTestTransformer(config_handler)
        
        transformer.fit(df_identical)
        transformed_df = transformer.transform(df_identical)
        
        print(f"   ✅ Handled identical features gracefully")
        print(f"   Selected features: {transformer.selector_model.selectedFeatures}")
        
        import os
        os.unlink(temp_config_path)
        
    except Exception as e:
        print(f"   ❌ Failed to handle identical features: {e}")
        raise
    
    # Test 2: Minimum viable samples (4 samples total, 2 per group)
    print("\n🔬 Test 2: Minimum viable samples")
    data_minimal = [
        ("sub-001", 0, Vectors.dense([1.0, 2.0, 3.0])),
        ("sub-002", 0, Vectors.dense([1.1, 2.1, 3.1])),
        ("sub-003", 1, Vectors.dense([2.0, 1.0, 3.0])),
        ("sub-004", 1, Vectors.dense([2.1, 1.1, 3.1]))
    ]
    
    df_minimal = spark.createDataFrame(data_minimal, schema)
    
    try:
        transformer.fit(df_minimal)
        transformed_df = transformer.transform(df_minimal)
        
        print(f"   ✅ Handled minimal samples gracefully")
        print(f"   Selected features: {transformer.selector_model.selectedFeatures}")
        
    except Exception as e:
        print(f"   ❌ Failed to handle minimal samples: {e}")
        raise
    
    # Test 3: Insufficient samples (should fail gracefully)
    print("\n🔬 Test 3: Insufficient samples (expected to fail)")
    data_insufficient = [
        ("sub-001", 0, Vectors.dense([1.0, 2.0, 3.0])),
        ("sub-002", 1, Vectors.dense([2.0, 1.0, 3.0]))
    ]
    
    df_insufficient = spark.createDataFrame(data_insufficient, schema)
    
    try:
        transformer.fit(df_insufficient)
        print(f"   ⚠️  Unexpectedly succeeded with insufficient samples")
        
    except Exception as e:
        print(f"   ✅ Correctly failed with insufficient samples: {str(e)[:100]}...")
        # This is expected behavior - ANOVA F-test requires sufficient degrees of freedom
    
    spark.stop()
    print("\n🎉 Edge case tests completed successfully!")


if __name__ == "__main__":
    test_anova_f_test_transformer()
    test_edge_cases()
