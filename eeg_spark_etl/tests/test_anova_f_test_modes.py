#!/usr/bin/env python3
"""
Test script for ANOVA F-test transformer with different selection modes.
Tests all 5 selection modes: numTopFeatures, percentile, fpr, fdr, fwe.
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


def create_discriminative_data(spark, num_features=10):
    """
    Create data with clear feature discriminability.
    Features 0-2: Highly discriminative (should be selected)
    Features 3-6: Moderately discriminative 
    Features 7-9: Not discriminative (should not be selected)
    """
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("label", IntegerType(), True),
        StructField("features", VectorUDT(), True)
    ])
    
    data = []
    np.random.seed(42)
    
    # Control group (20 samples)
    for i in range(20):
        features = np.zeros(num_features)
        # Highly discriminative features (0-2): low values
        features[0:3] = np.random.normal([0.5, 0.3, 0.4], 0.1, 3)
        # Moderately discriminative features (3-6): medium values
        features[3:7] = np.random.normal([1.0, 1.0, 1.0, 1.0], 0.1, 4)
        # Non-discriminative features (7-9): same values
        features[7:10] = np.random.normal([1.0, 1.0, 1.0], 0.1, 3)
        
        features = np.maximum(features, 0.0)  # Ensure non-negative
        data.append((f"control-{i:03d}", 0, Vectors.dense(features.tolist())))
    
    # Alzheimer's group (20 samples)
    for i in range(20):
        features = np.zeros(num_features)
        # Highly discriminative features (0-2): high values
        features[0:3] = np.random.normal([1.5, 1.7, 1.6], 0.1, 3)
        # Moderately discriminative features (3-6): medium values
        features[3:7] = np.random.normal([1.0, 1.0, 1.0, 1.0], 0.1, 4)
        # Non-discriminative features (7-9): same values
        features[7:10] = np.random.normal([1.0, 1.0, 1.0], 0.1, 3)
        
        features = np.maximum(features, 0.0)  # Ensure non-negative
        data.append((f"alz-{i:03d}", 1, Vectors.dense(features.tolist())))
    
    return spark.createDataFrame(data, schema)


def test_selection_mode(spark, df, mode, threshold, expected_min_features=None, expected_max_features=None):
    """Test a specific selection mode."""
    
    print(f"\n🔬 Testing {mode} with threshold {threshold}")
    print("-" * 40)
    
    # Test our transformer
    config = {
        'test': True,
        'feature_extraction': {'output_format': 'ml'},
        'feature_transformation': {
            'transformations': ['ANOVA F-test'],
            'anova_selection_mode': mode,
            'anova_selection_threshold': threshold,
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
    
    our_selected = transformer.selector_model.selectedFeatures
    our_count = len(our_selected)
    
    print(f"   Our transformer selected {our_count} features: {our_selected}")
    
    # Test direct PySpark implementation
    selector = UnivariateFeatureSelector(
        featuresCol="features",
        outputCol="selected_features",
        labelCol="label",
        selectionMode=mode
    ).setFeatureType("continuous").setLabelType("categorical").setSelectionThreshold(threshold)
    
    selector_model = selector.fit(df)
    direct_selected = selector_model.selectedFeatures
    direct_count = len(direct_selected)
    
    print(f"   Direct PySpark selected {direct_count} features: {direct_selected}")
    
    # Compare results
    results_match = our_selected == direct_selected
    print(f"   Results match: {'✅' if results_match else '❌'}")
    
    # Check expected feature count
    if expected_min_features is not None:
        count_valid = our_count >= expected_min_features
        print(f"   Feature count >= {expected_min_features}: {'✅' if count_valid else '❌'}")
    
    if expected_max_features is not None:
        count_valid = our_count <= expected_max_features
        print(f"   Feature count <= {expected_max_features}: {'✅' if count_valid else '❌'}")
    
    # Verify that discriminative features are selected
    discriminative_features = [0, 1, 2]  # Should be selected
    selected_discriminative = set(our_selected) & set(discriminative_features)
    print(f"   Selected discriminative features: {selected_discriminative}")
    
    # Clean up
    import os
    os.unlink(temp_config_path)
    
    return {
        'our_selected': our_selected,
        'direct_selected': direct_selected,
        'results_match': results_match,
        'count': our_count
    }


def test_all_selection_modes():
    """Test all ANOVA F-test selection modes."""
    
    print("🧪 Testing All ANOVA F-test Selection Modes")
    print("=" * 60)
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("ANOVA_FTestModesTest") \
        .master("local[2]") \
        .getOrCreate()
    
    # Create test data
    df = create_discriminative_data(spark, num_features=10)
    
    print("📊 Test data created:")
    print(f"   Total samples: {df.count()}")
    print(f"   Features: 10 (0-2: highly discriminative, 3-6: moderate, 7-9: non-discriminative)")
    print(f"   Groups: control (20), alz (20)")
    
    # Test different selection modes
    test_results = {}
    
    # 1. numTopFeatures
    test_results['numTopFeatures'] = test_selection_mode(
        spark, df, 'numTopFeatures', 3, 
        expected_min_features=3, expected_max_features=3
    )
    
    # 2. percentile
    test_results['percentile'] = test_selection_mode(
        spark, df, 'percentile', 0.3,  # 30% of 10 features = 3 features
        expected_min_features=2, expected_max_features=4
    )
    
    # 3. fpr (False Positive Rate)
    test_results['fpr'] = test_selection_mode(
        spark, df, 'fpr', 0.05,  # p-value threshold 0.05
        expected_min_features=1, expected_max_features=10
    )
    
    # 4. fdr (False Discovery Rate)
    test_results['fdr'] = test_selection_mode(
        spark, df, 'fdr', 0.1,  # FDR threshold 0.1
        expected_min_features=1, expected_max_features=10
    )
    
    # 5. fwe (Family-wise Error Rate)
    test_results['fwe'] = test_selection_mode(
        spark, df, 'fwe', 0.05,  # FWE threshold 0.05
        expected_min_features=1, expected_max_features=10
    )
    
    # Summary
    print(f"\n📊 Test Summary:")
    print("=" * 40)
    
    all_passed = True
    for mode, results in test_results.items():
        status = "✅ PASS" if results['results_match'] else "❌ FAIL"
        print(f"   {mode:15}: {status} ({results['count']} features)")
        if not results['results_match']:
            all_passed = False
    
    print(f"\n🎯 Overall result: {'✅ ALL TESTS PASSED' if all_passed else '❌ SOME TESTS FAILED'}")
    
    spark.stop()
    
    if not all_passed:
        raise AssertionError("Some ANOVA F-test selection mode tests failed")
    
    print("\n🎉 All selection mode tests completed successfully!")


def test_three_groups():
    """Test ANOVA F-test with 3 groups."""
    
    print("\n🧪 Testing ANOVA F-test with 3 Groups")
    print("=" * 50)
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("ANOVA_FTestThreeGroups") \
        .master("local[1]") \
        .getOrCreate()
    
    # Create 3-group data
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("label", IntegerType(), True),
        StructField("features", VectorUDT(), True)
    ])
    
    data = []
    np.random.seed(42)
    
    # Control group
    for i in range(15):
        features = np.random.normal([0.5, 0.3, 1.0, 1.0], 0.1, 4)
        features = np.maximum(features, 0.0)
        data.append((f"control-{i:03d}", 0, Vectors.dense(features.tolist())))
    
    # MCI group
    for i in range(15):
        features = np.random.normal([1.0, 1.0, 1.0, 1.0], 0.1, 4)
        features = np.maximum(features, 0.0)
        data.append((f"mci-{i:03d}", 1, Vectors.dense(features.tolist())))
    
    # Alzheimer's group
    for i in range(15):
        features = np.random.normal([1.5, 1.7, 1.0, 1.0], 0.1, 4)
        features = np.maximum(features, 0.0)
        data.append((f"alz-{i:03d}", 2, Vectors.dense(features.tolist())))
    
    df = spark.createDataFrame(data, schema)
    
    print("📊 3-group test data created:")
    print(f"   Total samples: {df.count()}")
    print(f"   Groups: control (15), mci (15), alz (15)")
    print(f"   Features: 4 (0-1: discriminative, 2-3: non-discriminative)")
    
    # Test with numTopFeatures
    result = test_selection_mode(
        spark, df, 'numTopFeatures', 2,
        expected_min_features=2, expected_max_features=2
    )
    
    # Verify discriminative features are selected
    discriminative_features = [0, 1]
    selected_discriminative = set(result['our_selected']) & set(discriminative_features)
    print(f"   Selected discriminative features: {selected_discriminative}")
    
    spark.stop()
    
    if result['results_match']:
        print("✅ 3-group test passed!")
    else:
        raise AssertionError("3-group ANOVA F-test test failed")
    
    print("🎉 3-group test completed successfully!")


if __name__ == "__main__":
    test_all_selection_modes()
    test_three_groups()
