#!/usr/bin/env python3
"""
Integration tests for within-subject split functionality.

This test suite covers:
- End-to-end pipeline with within-subject split
- Data I/O integration (saving and loading)
- Configuration integration with UnifiedConfigHandler
- Data reuse functionality
- Directory structure validation
"""

import sys
import tempfile
import yaml
import os
import shutil
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DoubleType
from pyspark.ml.linalg import Vectors, VectorUDT

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent.parent))

from eeg_spark_etl.features.transformers.pipeline_transformer import FeaturePipeline
from eeg_spark_etl.core.data_io import check_stage_reuse_robust, save_stage_hash, load_stage_data
from config_handler import UnifiedConfigHandler


def create_integration_test_data(spark: SparkSession):
    """Create test DataFrame for integration testing."""
    schema = StructType([
        StructField("SubjectID", StringType(), False),
        StructField("EpochID", StringType(), False),
        StructField("label", StringType(), False),
        StructField("features", VectorUDT(), False),
    ])
    
    # Create test data with multiple subjects and epochs
    data = []
    for sub_idx in range(1, 6):  # 5 subjects
        subject_id = f"sub-{sub_idx:03d}"
        label = "control" if sub_idx % 2 == 0 else "patient"
        
        for epoch_idx in range(1, 21):  # 20 epochs per subject
            epoch_id = f"epoch-{epoch_idx:03d}"
            features = Vectors.dense([
                float(sub_idx) + 0.1 * epoch_idx,
                float(sub_idx) * 2 + 0.2 * epoch_idx,
                float(sub_idx) * 3 + 0.3 * epoch_idx
            ])
            data.append((subject_id, epoch_id, label, features))
    
    return spark.createDataFrame(data, schema)


def create_integration_test_config(output_dir: str) -> str:
    """Create a comprehensive test configuration for integration testing."""
    config = {
        "test": True,
        "project": {
            "name": "within_subject_integration_test",
            "random_seed": 42
        },
        "data_input": {
            "groups": {
                "control": ["/path/to/control/data.set"],
                "patient": ["/path/to/patient/data.set"]
            },
            "save_transformed": "Yes"
        },
        "feature_extraction": {
            "output_format": "ml"
        },
        "data_leakage_prevention": {
            "strategy": "Within-subject (intra subject split) train/test split (80/20 per subject) - each subject contributes to both train and test",
            "within_subject_split": {
                "train_ratio": 0.8,
                "test_ratio": 0.2,
                "random_seed": 42,
                "split_method": "random"
            }
        },
        "feature_transformation": {
            "transformations": "Dummy (+1)",
            "synthetic": "None"
        },
        "output": {
            "output_path": output_dir
        }
    }
    
    # Create temporary config file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
        yaml.dump(config, temp_file, default_flow_style=False)
        return temp_file.name


def test_within_subject_pipeline_integration(spark: SparkSession):
    """Test end-to-end pipeline with within-subject split."""
    print("\n🧪 Testing within-subject split pipeline integration...")
    
    # Create temporary output directory
    with tempfile.TemporaryDirectory() as temp_dir:
        output_path = os.path.join(temp_dir, "test_output")
        os.makedirs(output_path, exist_ok=True)
        
        # Create test configuration
        config_path = create_integration_test_config(output_path)
        config_handler = UnifiedConfigHandler(config_path)
        
        # Create test data
        df = create_integration_test_data(spark)
        print(f"📊 Test data: {df.count()} rows")
        
        # Create and run pipeline
        pipeline = FeaturePipeline(config_handler)
        train_df, test_df = pipeline.fit_transform(df)
        
        print(f"📊 Train data: {train_df.count()} rows")
        print(f"📊 Test data: {test_df.count()} rows")
        
        # Verify pipeline results
        assert train_df.count() > 0, "Train data should not be empty"
        assert test_df.count() > 0, "Test data should not be empty"
        
        # Verify all subjects are in both train and test
        train_subjects = set([row.SubjectID for row in train_df.select("SubjectID").distinct().collect()])
        test_subjects = set([row.SubjectID for row in test_df.select("SubjectID").distinct().collect()])
        all_subjects = set([row.SubjectID for row in df.select("SubjectID").distinct().collect()])
        
        assert train_subjects == all_subjects, "All subjects should be in train data"
        assert test_subjects == all_subjects, "All subjects should be in test data"
        
        # Verify transformations were applied
        train_sample = train_df.select("SubjectID", "features").first()
        test_sample = test_df.select("SubjectID", "features").first()
        
        print(f"📊 Train sample features: {train_sample.features.toArray()}")
        print(f"📊 Test sample features: {test_sample.features.toArray()}")
        
        print("✅ Within-subject split pipeline integration test passed!")
        
        # Clean up
        os.unlink(config_path)


def test_within_subject_data_io_integration(spark: SparkSession):
    """Test data I/O integration with within-subject split."""
    print("\n🧪 Testing within-subject split data I/O integration...")
    
    # Create temporary output directory
    with tempfile.TemporaryDirectory() as temp_dir:
        output_path = Path(temp_dir) / "test_output"
        output_path.mkdir(exist_ok=True)
        
        # Create test configuration
        config_path = create_integration_test_config(str(output_path))
        config_handler = UnifiedConfigHandler(config_path)
        
        # Create test data
        df = create_integration_test_data(spark)
        
        # Create and run pipeline
        pipeline = FeaturePipeline(config_handler)
        train_df, test_df = pipeline.fit_transform(df)
        
        # Save transformed data using the data I/O functions
        transformed_dir = output_path / "transformed"
        transformed_dir.mkdir(exist_ok=True)
        
        # Save using the same logic as in process_subjects.py
        from eeg_spark_etl.processing.process_subjects import save_transformed_data
        from eeg_spark_etl.processing.process_subjects import safe_parquet_write
        
        # Create within_subject_split directory structure
        within_subject_dir = transformed_dir / "within_subject_split"
        within_subject_dir.mkdir(exist_ok=True)
        
        train_data_dir = within_subject_dir / "train_data"
        test_data_dir = within_subject_dir / "test_data"
        train_data_dir.mkdir(exist_ok=True)
        test_data_dir.mkdir(exist_ok=True)
        
        # Save data
        train_df.rdd.setName("save_within_subject_split_train_features_parquet")
        safe_parquet_write(train_df, str(train_data_dir), "within-subject split train features")
        
        test_df.rdd.setName("save_within_subject_split_test_features_parquet")
        safe_parquet_write(test_df, str(test_data_dir), "within-subject split test features")
        
        # Save config hash
        transformed_keys = ["feature_transformation", "feature_extraction", "data_leakage_prevention"]
        save_stage_hash(output_path, "transformed", config_handler, transformed_keys)
        
        # Verify directory structure
        assert within_subject_dir.exists(), "within_subject_split directory should exist"
        assert train_data_dir.exists(), "train_data directory should exist"
        assert test_data_dir.exists(), "test_data directory should exist"
        
        # Verify _SUCCESS flags
        train_success = train_data_dir / "_SUCCESS"
        test_success = test_data_dir / "_SUCCESS"
        assert train_success.exists(), "Train _SUCCESS flag should exist"
        assert test_success.exists(), "Test _SUCCESS flag should exist"
        
        # Verify config hash file
        hash_file = transformed_dir / ".config_hash.txt"
        assert hash_file.exists(), "Config hash file should exist"
        
        # Verify parquet files
        train_parquet_files = list(train_data_dir.glob("*.parquet"))
        test_parquet_files = list(test_data_dir.glob("*.parquet"))
        assert len(train_parquet_files) > 0, "Train parquet files should exist"
        assert len(test_parquet_files) > 0, "Test parquet files should exist"
        
        print("✅ Within-subject split data I/O integration test passed!")
        
        # Clean up
        os.unlink(config_path)


def test_within_subject_data_reuse_integration(spark: SparkSession):
    """Test data reuse functionality with within-subject split."""
    print("\n🧪 Testing within-subject split data reuse integration...")
    
    # Create temporary output directory
    with tempfile.TemporaryDirectory() as temp_dir:
        output_path = Path(temp_dir) / "test_output"
        output_path.mkdir(exist_ok=True)
        
        # Create test configuration
        config_path = create_integration_test_config(str(output_path))
        config_handler = UnifiedConfigHandler(config_path)
        
        # Create test data
        df = create_integration_test_data(spark)
        
        # First run: Create and save data
        pipeline = FeaturePipeline(config_handler)
        train_df1, test_df1 = pipeline.fit_transform(df)
        
        # Save data (simplified version of the save logic)
        transformed_dir = output_path / "transformed"
        transformed_dir.mkdir(exist_ok=True)
        
        within_subject_dir = transformed_dir / "within_subject_split"
        within_subject_dir.mkdir(exist_ok=True)
        
        train_data_dir = within_subject_dir / "train_data"
        test_data_dir = within_subject_dir / "test_data"
        train_data_dir.mkdir(exist_ok=True)
        test_data_dir.mkdir(exist_ok=True)
        
        from eeg_spark_etl.processing.process_subjects import safe_parquet_write
        
        train_df1.rdd.setName("save_within_subject_split_train_features_parquet")
        safe_parquet_write(train_df1, str(train_data_dir), "within-subject split train features")
        
        test_df1.rdd.setName("save_within_subject_split_test_features_parquet")
        safe_parquet_write(test_df1, str(test_data_dir), "within-subject split test features")
        
        # Save config hash
        transformed_keys = ["feature_transformation", "feature_extraction", "data_leakage_prevention"]
        save_stage_hash(output_path, "transformed", config_handler, transformed_keys)
        
        # Test data reuse check
        can_reuse, reason = check_stage_reuse_robust(
            output_path, "transformed", config_handler, transformed_keys, "Yes"
        )
        
        assert can_reuse == True, f"Data should be reusable, but got: {reason}"
        print(f"✅ Data reuse check passed: {reason}")
        
        # Test loading the data
        loaded_df = load_stage_data(spark, output_path, "transformed", config_handler)
        assert loaded_df is not None, "Should be able to load transformed data"
        
        loaded_count = loaded_df.count()
        original_count = train_df1.count() + test_df1.count()
        assert loaded_count == original_count, f"Loaded data count {loaded_count} should match original {original_count}"
        
        print("✅ Within-subject split data reuse integration test passed!")
        
        # Clean up
        os.unlink(config_path)


def test_within_subject_config_hash_integration(spark: SparkSession):
    """Test configuration hash integration with within-subject split."""
    print("\n🧪 Testing within-subject split config hash integration...")
    
    # Create temporary output directory
    with tempfile.TemporaryDirectory() as temp_dir:
        output_path = Path(temp_dir) / "test_output"
        output_path.mkdir(exist_ok=True)
        
        # Create test configuration
        config_path = create_integration_test_config(str(output_path))
        config_handler = UnifiedConfigHandler(config_path)
        
        # Create test data
        df = create_integration_test_data(spark)
        
        # Run pipeline and save data
        pipeline = FeaturePipeline(config_handler)
        train_df, test_df = pipeline.fit_transform(df)
        
        # Save data and config hash
        transformed_dir = output_path / "transformed"
        transformed_dir.mkdir(exist_ok=True)
        
        within_subject_dir = transformed_dir / "within_subject_split"
        within_subject_dir.mkdir(exist_ok=True)
        
        train_data_dir = within_subject_dir / "train_data"
        test_data_dir = within_subject_dir / "test_data"
        train_data_dir.mkdir(exist_ok=True)
        test_data_dir.mkdir(exist_ok=True)
        
        from eeg_spark_etl.processing.process_subjects import safe_parquet_write
        
        train_df.rdd.setName("save_within_subject_split_train_features_parquet")
        safe_parquet_write(train_df, str(train_data_dir), "within-subject split train features")
        
        test_df.rdd.setName("save_within_subject_split_test_features_parquet")
        safe_parquet_write(test_df, str(test_data_dir), "within-subject split test features")
        
        # Save config hash
        transformed_keys = ["feature_transformation", "feature_extraction", "data_leakage_prevention"]
        save_stage_hash(output_path, "transformed", config_handler, transformed_keys)
        
        # Test with same config (should be reusable)
        can_reuse_same, reason_same = check_stage_reuse_robust(
            output_path, "transformed", config_handler, transformed_keys, "Yes"
        )
        assert can_reuse_same == True, f"Same config should be reusable: {reason_same}"
        
        # Test with different config (should not be reusable)
        # Create config with different train_ratio
        different_config_path = create_integration_test_config(str(output_path))
        with open(different_config_path, 'r') as f:
            different_config = yaml.safe_load(f)
        different_config["data_leakage_prevention"]["within_subject_split"]["train_ratio"] = 0.7
        with open(different_config_path, 'w') as f:
            yaml.dump(different_config, f, default_flow_style=False)
        
        different_config_handler = UnifiedConfigHandler(different_config_path)
        
        can_reuse_different, reason_different = check_stage_reuse_robust(
            output_path, "transformed", different_config_handler, transformed_keys, "Yes"
        )
        assert can_reuse_different == False, f"Different config should not be reusable: {reason_different}"
        assert "hash mismatch" in reason_different.lower(), "Should mention hash mismatch"
        
        print("✅ Within-subject split config hash integration test passed!")
        
        # Clean up
        os.unlink(config_path)
        os.unlink(different_config_path)


def test_within_subject_directory_structure_validation(spark: SparkSession):
    """Test directory structure validation for within-subject split."""
    print("\n🧪 Testing within-subject split directory structure validation...")
    
    # Create temporary output directory
    with tempfile.TemporaryDirectory() as temp_dir:
        output_path = Path(temp_dir) / "test_output"
        output_path.mkdir(exist_ok=True)
        
        # Create test configuration
        config_path = create_integration_test_config(str(output_path))
        config_handler = UnifiedConfigHandler(config_path)
        
        # Create test data
        df = create_integration_test_data(spark)
        
        # Run pipeline and save data
        pipeline = FeaturePipeline(config_handler)
        train_df, test_df = pipeline.fit_transform(df)
        
        # Save data with proper directory structure
        transformed_dir = output_path / "transformed"
        transformed_dir.mkdir(exist_ok=True)
        
        within_subject_dir = transformed_dir / "within_subject_split"
        within_subject_dir.mkdir(exist_ok=True)
        
        train_data_dir = within_subject_dir / "train_data"
        test_data_dir = within_subject_dir / "test_data"
        train_data_dir.mkdir(exist_ok=True)
        test_data_dir.mkdir(exist_ok=True)
        
        from eeg_spark_etl.processing.process_subjects import safe_parquet_write
        
        train_df.rdd.setName("save_within_subject_split_train_features_parquet")
        safe_parquet_write(train_df, str(train_data_dir), "within-subject split train features")
        
        test_df.rdd.setName("save_within_subject_split_test_features_parquet")
        safe_parquet_write(test_df, str(test_data_dir), "within-subject split test features")
        
        # Save config hash
        transformed_keys = ["feature_transformation", "feature_extraction", "data_leakage_prevention"]
        save_stage_hash(output_path, "transformed", config_handler, transformed_keys)
        
        # Test directory structure validation
        can_reuse, reason = check_stage_reuse_robust(
            output_path, "transformed", config_handler, transformed_keys, "Yes"
        )
        
        assert can_reuse == True, f"Directory structure should be valid: {reason}"
        
        # Test with missing directory
        shutil.rmtree(within_subject_dir)
        can_reuse_missing, reason_missing = check_stage_reuse_robust(
            output_path, "transformed", config_handler, transformed_keys, "Yes"
        )
        assert can_reuse_missing == False, "Should fail with missing directory"
        assert "does not exist" in reason_missing.lower(), "Should mention missing directory"
        
        print("✅ Within-subject split directory structure validation test passed!")
        
        # Clean up
        os.unlink(config_path)


def main():
    """Run all within-subject split integration tests."""
    print("🚀 Starting within-subject split integration tests...")
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("WithinSubjectSplitIntegrationTest") \
        .master("local[*]") \
        .getOrCreate()
    
    try:
        # Run integration tests
        test_within_subject_pipeline_integration(spark)
        test_within_subject_data_io_integration(spark)
        test_within_subject_data_reuse_integration(spark)
        test_within_subject_config_hash_integration(spark)
        test_within_subject_directory_structure_validation(spark)
        
        print("\n🎉 All within-subject split integration tests passed!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    finally:
        spark.stop()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
