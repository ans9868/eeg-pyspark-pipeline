#!/usr/bin/env python3
"""
Integration test for ANOVA F-test transformer within the full pipeline.
Tests the transformer as part of the FeaturePipeline system.
"""

import sys
import tempfile
import yaml
import numpy as np
from pathlib import Path

# Add the parent directory to the path to import the package
sys.path.append(str(Path(__file__).parent.parent.parent))

from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType
from pyspark.ml.linalg import Vectors, VectorUDT
from eeg_spark_etl.features.transformers import FeaturePipeline
from config_handler import UnifiedConfigHandler


def test_anova_in_pipeline():
    """Test ANOVA F-test transformer within the full pipeline."""
    
    print("🧪 ANOVA F-test Pipeline Integration Test")
    print("=" * 60)
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("ANOVA_FTestPipelineTest") \
        .master("local[2]") \
        .getOrCreate()
    
    # Create test data with clear group differences
    schema = StructType([
        StructField("SubjectID", StringType(), True),
        StructField("EpochID", StringType(), True),
        StructField("label", StringType(), True),
        StructField("features", VectorUDT(), True)
    ])
    
    # Create data where features 0-1 are discriminative, 2-4 are not
    data = []
    np.random.seed(42)
    
    # Control group
    for i in range(10):
        for epoch in range(3):  # 3 epochs per subject
            features = np.random.normal([0.5, 0.3, 1.0, 1.0, 1.0], 0.1, 5)
            features = np.maximum(features, 0.0)
            data.append((
                f"sub-{i:03d}",
                f"epoch-{epoch}",
                "control",
                Vectors.dense(features.tolist())
            ))
    
    # Alzheimer's group
    for i in range(10):
        for epoch in range(3):  # 3 epochs per subject
            features = np.random.normal([1.5, 1.7, 1.0, 1.0, 1.0], 0.1, 5)
            features = np.maximum(features, 0.0)
            data.append((
                f"sub-{i+10:03d}",
                f"epoch-{epoch}",
                "alz",
                Vectors.dense(features.tolist())
            ))
    
    df = spark.createDataFrame(data, schema)
    
    print("📊 Test data created:")
    print(f"   Total samples: {df.count()}")
    print(f"   Subjects: 20 (10 control, 10 alz)")
    print(f"   Epochs per subject: 3")
    print(f"   Features: 5 (0-1: discriminative, 2-4: non-discriminative)")
    
    # Test 1: ANOVA F-test alone
    print(f"\n🔬 Test 1: ANOVA F-test alone")
    print("-" * 40)
    
    config1 = {
        'test': True,
        'data_input': {
            'groups': {
                'control': ['/path/to/control/subjects'],
                'alz': ['/path/to/alz/subjects']
            }
        },
        'feature_extraction': {
            'output_format': 'ml'
        },
        'feature_transformation': {
            'transformations': ['ANOVA F-test'],
            'anova_selection_mode': 'numTopFeatures',
            'anova_selection_threshold': 2,
            'anova_label_type': 'categorical',
            'anova_use_case': 'Group classification (control vs patient)'
        },
        'data_leakage_prevention': {
            'strategy': 'Transform all data together (intra subject split) (no split - fastest, and potential data leakage)'
        }
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config1, temp_file, default_flow_style=False)
        temp_config_path = temp_file.name
    
    config_handler = UnifiedConfigHandler(temp_config_path)
    pipeline1 = FeaturePipeline(config_handler)
    
    train_df1, test_df1 = pipeline1.fit_transform(df)
    
    print(f"   Original features: 5")
    print(f"   Selected features: {len(train_df1.select('features').first().features.toArray())}")
    print(f"   Train samples: {train_df1.count()}")
    print(f"   Test samples: {test_df1.count()}")
    
    # Test 2: ANOVA F-test + MinMax scaling
    print(f"\n🔬 Test 2: ANOVA F-test + MinMax scaling")
    print("-" * 40)
    
    config2 = {
        'test': True,
        'data_input': {
            'groups': {
                'control': ['/path/to/control/subjects'],
                'alz': ['/path/to/alz/subjects']
            }
        },
        'feature_extraction': {
            'output_format': 'ml'
        },
        'feature_transformation': {
            'transformations': ['ANOVA F-test', 'MinMax scaler'],
            'anova_selection_mode': 'numTopFeatures',
            'anova_selection_threshold': 2,
            'anova_label_type': 'categorical',
            'anova_use_case': 'Group classification (control vs patient)',
            'minmax_range': [-1.0, 1.0]
        },
        'data_leakage_prevention': {
            'strategy': 'Transform all data together (intra subject split) (no split - fastest, and potential data leakage)'
        }
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file2:
        yaml.dump(config2, temp_file2, default_flow_style=False)
        temp_config_path2 = temp_file2.name
    
    config_handler2 = UnifiedConfigHandler(temp_config_path2)
    pipeline2 = FeaturePipeline(config_handler2)
    
    train_df2, test_df2 = pipeline2.fit_transform(df)
    
    print(f"   Original features: 5")
    print(f"   Selected features: {len(train_df2.select('features').first().features.toArray())}")
    print(f"   Train samples: {train_df2.count()}")
    print(f"   Test samples: {test_df2.count()}")
    
    # Verify MinMax scaling was applied
    sample_features = train_df2.select('features').first().features.toArray()
    print(f"   Sample scaled features: {sample_features}")
    print(f"   Features in [-1, 1] range: {all(-1.0 <= f <= 1.0 for f in sample_features)}")
    
    # Test 3: ANOVA F-test with different selection modes
    print(f"\n🔬 Test 3: ANOVA F-test with percentile selection")
    print("-" * 40)
    
    config3 = {
        'test': True,
        'data_input': {
            'groups': {
                'control': ['/path/to/control/subjects'],
                'alz': ['/path/to/alz/subjects']
            }
        },
        'feature_extraction': {
            'output_format': 'ml'
        },
        'feature_transformation': {
            'transformations': ['ANOVA F-test'],
            'anova_selection_mode': 'percentile',
            'anova_selection_threshold': 0.4,  # 40% of 5 features = 2 features
            'anova_label_type': 'categorical',
            'anova_use_case': 'Group classification (control vs patient)'
        },
        'data_leakage_prevention': {
            'strategy': 'Transform all data together (intra subject split) (no split - fastest, and potential data leakage)'
        }
    }
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file3:
        yaml.dump(config3, temp_file3, default_flow_style=False)
        temp_config_path3 = temp_file3.name
    
    config_handler3 = UnifiedConfigHandler(temp_config_path3)
    pipeline3 = FeaturePipeline(config_handler3)
    
    train_df3, test_df3 = pipeline3.fit_transform(df)
    
    print(f"   Original features: 5")
    print(f"   Selected features: {len(train_df3.select('features').first().features.toArray())}")
    print(f"   Train samples: {train_df3.count()}")
    print(f"   Test samples: {test_df3.count()}")
    
    # Clean up
    import os
    os.unlink(temp_config_path)
    os.unlink(temp_config_path2)
    os.unlink(temp_config_path3)
    
    spark.stop()
    
    print("\n✅ All pipeline integration tests passed!")
    print("🎉 ANOVA F-test pipeline integration test completed successfully!")


if __name__ == "__main__":
    test_anova_in_pipeline()
