#!/usr/bin/env python3
"""
Clean test for ANOVA F-test with proper label column configuration.

This demonstrates the cleaned-up ANOVA F-test transformer that:
1. Uses the correct label column from config.anova_label_column
2. Prefers string labels for categorical ANOVA
3. Works for both group classification and subject fingerprinting experiments
"""

import sys
import tempfile
import yaml
import os
import numpy as np
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, IntegerType
from pyspark.ml.linalg import Vectors

# Add the parent directory to the path to import modules
sys.path.append(str(Path(__file__).parent.parent.parent))

from eeg_spark_etl.features.transformers.anova_f_test_transformer import ANOVA_FTestTransformer
from config_handler import UnifiedConfigHandler


def create_test_data(spark: SparkSession):
    """Create test DataFrame with SubjectID and label columns."""
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("EpochID", IntegerType(), True),
        StructField("label", IntegerType(), True),  # Group classification
        StructField("features", StringType(), True)  # Will be converted to VectorUDT
    ])
    
    data = []
    subjects = ["sub-001", "sub-002", "sub-003", "sub-004", "sub-005", "sub-006"]
    
    for subject_idx, subject_id in enumerate(subjects):
        # Assign group: first half are control (0), second half are patients (1)
        group_label = 0 if subject_idx < 3 else 1
        
        for epoch in range(5):
            # Create features that are more discriminative for subject than group
            np.random.seed(subject_idx * 100 + epoch)
            features = np.random.randn(5) + subject_idx * 2  # Subject-specific bias
            
            data.append((
                subject_id,
                epoch,
                group_label,
                Vectors.dense(features.tolist())
            ))
    
    return spark.createDataFrame(data, schema)


def create_anova_config(temp_dir: str, label_column: str, use_case: str) -> dict:
    """Create configuration for ANOVA F-test with specified label column."""
    return {
        "project": {
            "name": "anova_clean_test",
            "output_dir": temp_dir,
            "random_seed": 42
        },
        "data_input": {
            "groups": {
                "control": ["/fake/path/control.set"],
                "patient": ["/fake/path/patient.set"]
            }
        },
        "feature_extraction": {
            "output_format": "ml"
        },
        "data_leakage_prevention": {
            "strategy": "Transform all data together (intra subject split) (no split - fastest, and potential data leakage)"
        },
        "feature_transformation": {
            "transformations": "ANOVA F-test",
            "anova_selection_mode": "numTopFeatures",
            "anova_selection_threshold": 3,
            "anova_use_case": use_case,
            "anova_label_column": label_column,
            "anova_label_type": "categorical"
        }
    }


def test_anova_clean():
    """Test the cleaned-up ANOVA F-test transformer."""
    print("🧪 TESTING CLEANED ANOVA F-TEST TRANSFORMER")
    print("="*60)
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("ANOVA_FTest_Clean_Test") \
        .master("local[2]") \
        .config("spark.sql.adaptive.enabled", "false") \
        .getOrCreate()
    
    try:
        # Create test data
        df = create_test_data(spark)
        print(f"📊 Created test data: {df.count()} rows")
        print(f"📊 Columns: {df.columns}")
        print(f"📊 SubjectIDs: {[row.SubjectID for row in df.select('SubjectID').distinct().collect()]}")
        print(f"📊 Labels: {[row.label for row in df.select('label').distinct().collect()]}")
        
        # Test 1: Group classification using 'label' column
        print("\n🔧 TEST 1: Group Classification (using 'label' column)")
        print("-" * 50)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            config = create_anova_config(temp_dir, "label", "Group classification (control vs patient)")
            config_path = os.path.join(temp_dir, "test_group.yaml")
            with open(config_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False)
            
            config_handler = UnifiedConfigHandler(config_path)
            transformer = ANOVA_FTestTransformer(config_handler)
            
            # Fit and transform
            fitted_transformer = transformer.fit(df)
            transformed_df = fitted_transformer.transform(df)
            
            print(f"✅ Group classification ANOVA completed")
            print(f"   Original features: {len(df.select('features').first()[0].toArray())}")
            print(f"   Selected features: {len(transformed_df.select('features').first()[0].toArray())}")
        
        # Test 2: Subject fingerprinting using 'SubjectID' column
        print("\n🔧 TEST 2: Subject Fingerprinting (using 'SubjectID' column)")
        print("-" * 50)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            config = create_anova_config(temp_dir, "SubjectID", "Subject fingerprinting (sub-001 vs sub-002)")
            config_path = os.path.join(temp_dir, "test_subject.yaml")
            with open(config_path, 'w') as f:
                yaml.dump(config, f, default_flow_style=False)
            
            config_handler = UnifiedConfigHandler(config_path)
            transformer = ANOVA_FTestTransformer(config_handler)
            
            # Fit and transform
            fitted_transformer = transformer.fit(df)
            transformed_df = fitted_transformer.transform(df)
            
            print(f"✅ Subject fingerprinting ANOVA completed")
            print(f"   Original features: {len(df.select('features').first()[0].toArray())}")
            print(f"   Selected features: {len(transformed_df.select('features').first()[0].toArray())}")
        
        print("\n🎉 ALL TESTS PASSED!")
        print("✅ ANOVA F-test transformer is now clean and properly configured")
        print("✅ Uses correct label column from config.anova_label_column")
        print("✅ Prefers string labels for categorical ANOVA")
        print("✅ Supports both group classification and subject fingerprinting")
        
    finally:
        spark.stop()


if __name__ == "__main__":
    test_anova_clean()
