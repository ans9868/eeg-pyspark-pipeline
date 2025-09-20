"""
Test suite for data I/O functionality in EEG PySpark pipeline.
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType
import pandas as pd


class TestDataIO:
    """Test suite for data input/output operations."""
    
    @pytest.fixture
    def temp_data_dir(self):
        """Create a temporary directory for test data files."""
        temp_dir = tempfile.mkdtemp(prefix="eeg_test_data_")
        yield Path(temp_dir)
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def sample_eeg_schema(self):
        """Sample EEG data schema."""
        return StructType([
            StructField("subject_id", StringType(), True),
            StructField("trial_id", StringType(), True),
            StructField("channel", StringType(), True),
            StructField("timepoint", IntegerType(), True),
            StructField("value", DoubleType(), True),
            StructField("group", StringType(), True)
        ])
    
    @pytest.mark.spark
    def test_dataframe_creation(self, spark_session, sample_eeg_schema):
        """Test creating DataFrames with EEG data structure."""
        # Create sample data
        data = []
        for subject in range(1, 3):  # 2 subjects
            for trial in range(1, 2):  # 1 trial per subject
                for channel in range(1, 3):  # 2 channels
                    for timepoint in range(10):  # 10 timepoints
                        data.append({
                            'subject_id': f'subject_{subject:03d}',
                            'trial_id': f'trial_{trial:03d}',
                            'channel': f'ch_{channel:02d}',
                            'timepoint': timepoint,
                            'value': 1.0 + timepoint * 0.1,
                            'group': 'alz' if subject % 2 == 0 else 'cntrl'
                        })
        
        df = spark_session.createDataFrame(data, sample_eeg_schema)
        
        # Verify DataFrame structure
        assert df.count() == 40  # 2 subjects * 1 trial * 2 channels * 10 timepoints
        assert set(df.columns) == {'subject_id', 'trial_id', 'channel', 'timepoint', 'value', 'group'}
        
        # Verify data integrity
        unique_subjects = df.select('subject_id').distinct().collect()
        assert len(unique_subjects) == 2
        
        unique_groups = df.select('group').distinct().collect()
        assert len(unique_groups) == 2
        assert set([row.group for row in unique_groups]) == {'alz', 'cntrl'}
    
    @pytest.mark.spark
    def test_data_filtering(self, spark_session, sample_eeg_schema):
        """Test filtering EEG data by various criteria."""
        # Create sample data
        data = []
        for subject in range(1, 4):  # 3 subjects
            for trial in range(1, 3):  # 2 trials per subject
                for channel in range(1, 4):  # 3 channels
                    for timepoint in range(5):  # 5 timepoints
                        data.append({
                            'subject_id': f'subject_{subject:03d}',
                            'trial_id': f'trial_{trial:03d}',
                            'channel': f'ch_{channel:02d}',
                            'timepoint': timepoint,
                            'value': 1.0 + timepoint * 0.1,
                            'group': 'alz' if subject % 2 == 0 else 'cntrl'
                        })
        
        df = spark_session.createDataFrame(data, sample_eeg_schema)
        
        # Test filtering by group
        alz_data = df.filter(df.group == 'alz')
        cntrl_data = df.filter(df.group == 'cntrl')
        
        assert alz_data.count() == 30  # 2 alz subjects * 2 trials * 3 channels * 5 timepoints
        assert cntrl_data.count() == 15  # 1 cntrl subject * 2 trials * 3 channels * 5 timepoints
        
        # Test filtering by subject
        subject_001_data = df.filter(df.subject_id == 'subject_001')
        assert subject_001_data.count() == 30  # 1 subject * 2 trials * 3 channels * 5 timepoints
        
        # Test filtering by channel
        ch_01_data = df.filter(df.channel == 'ch_01')
        assert ch_01_data.count() == 30  # 3 subjects * 2 trials * 1 channel * 5 timepoints
    
    @pytest.mark.spark
    def test_data_aggregation(self, spark_session, sample_eeg_schema):
        """Test aggregating EEG data."""
        # Create sample data
        data = []
        for subject in range(1, 3):  # 2 subjects
            for trial in range(1, 2):  # 1 trial per subject
                for channel in range(1, 3):  # 2 channels
                    for timepoint in range(10):  # 10 timepoints
                        data.append({
                            'subject_id': f'subject_{subject:03d}',
                            'trial_id': f'trial_{trial:03d}',
                            'channel': f'ch_{channel:02d}',
                            'timepoint': timepoint,
                            'value': 1.0 + timepoint * 0.1,
                            'group': 'alz' if subject % 2 == 0 else 'cntrl'
                        })
        
        df = spark_session.createDataFrame(data, sample_eeg_schema)
        
        # Test aggregation by subject and channel
        from pyspark.sql.functions import avg, max, min, count
        
        aggregated = df.groupBy('subject_id', 'channel').agg(
            avg('value').alias('mean_value'),
            max('value').alias('max_value'),
            min('value').alias('min_value'),
            count('value').alias('count')
        )
        
        results = aggregated.collect()
        assert len(results) == 4  # 2 subjects * 2 channels
        
        # Verify aggregation results
        for row in results:
            assert row.count == 10  # 10 timepoints per subject/channel
            assert row.min_value == 1.0  # First timepoint value
            assert row.max_value == 1.9  # Last timepoint value (1.0 + 9*0.1)
    
    @pytest.mark.spark
    def test_data_join_operations(self, spark_session, sample_eeg_schema):
        """Test joining EEG data with metadata."""
        # Create main EEG data
        eeg_data = []
        for subject in range(1, 3):  # 2 subjects
            for trial in range(1, 2):  # 1 trial per subject
                for channel in range(1, 2):  # 1 channel
                    for timepoint in range(5):  # 5 timepoints
                        eeg_data.append({
                            'subject_id': f'subject_{subject:03d}',
                            'trial_id': f'trial_{trial:03d}',
                            'channel': f'ch_{channel:02d}',
                            'timepoint': timepoint,
                            'value': 1.0 + timepoint * 0.1,
                            'group': 'alz' if subject % 2 == 0 else 'cntrl'
                        })
        
        eeg_df = spark_session.createDataFrame(eeg_data, sample_eeg_schema)
        
        # Create metadata DataFrame
        metadata_schema = StructType([
            StructField("subject_id", StringType(), True),
            StructField("age", IntegerType(), True),
            StructField("gender", StringType(), True),
            StructField("diagnosis", StringType(), True)
        ])
        
        metadata_data = [
            {'subject_id': 'subject_001', 'age': 65, 'gender': 'M', 'diagnosis': 'control'},
            {'subject_id': 'subject_002', 'age': 70, 'gender': 'F', 'diagnosis': 'alzheimer'}
        ]
        
        metadata_df = spark_session.createDataFrame(metadata_data, metadata_schema)
        
        # Join the DataFrames
        joined_df = eeg_df.join(metadata_df, on='subject_id', how='inner')
        
        # Verify join results
        assert joined_df.count() == 10  # 2 subjects * 1 trial * 1 channel * 5 timepoints
        assert 'age' in joined_df.columns
        assert 'gender' in joined_df.columns
        assert 'diagnosis' in joined_df.columns
        
        # Verify data integrity
        results = joined_df.collect()
        for row in results:
            if row.subject_id == 'subject_001':
                assert row.age == 65
                assert row.gender == 'M'
                assert row.diagnosis == 'control'
            elif row.subject_id == 'subject_002':
                assert row.age == 70
                assert row.gender == 'F'
                assert row.diagnosis == 'alzheimer'
    
    @pytest.mark.spark
    def test_data_persistence(self, spark_session, sample_eeg_schema, temp_data_dir):
        """Test saving and loading EEG data."""
        # Create sample data
        data = []
        for subject in range(1, 2):  # 1 subject
            for trial in range(1, 2):  # 1 trial
                for channel in range(1, 2):  # 1 channel
                    for timepoint in range(5):  # 5 timepoints
                        data.append({
                            'subject_id': f'subject_{subject:03d}',
                            'trial_id': f'trial_{trial:03d}',
                            'channel': f'ch_{channel:02d}',
                            'timepoint': timepoint,
                            'value': 1.0 + timepoint * 0.1,
                            'group': 'cntrl'
                        })
        
        df = spark_session.createDataFrame(data, sample_eeg_schema)
        
        # Save as Parquet
        parquet_path = temp_data_dir / "test_data.parquet"
        df.write.mode("overwrite").parquet(str(parquet_path))
        
        # Load from Parquet
        loaded_df = spark_session.read.parquet(str(parquet_path))
        
        # Verify data integrity
        assert loaded_df.count() == df.count()
        assert set(loaded_df.columns) == set(df.columns)
        
        # Compare data
        original_data = df.collect()
        loaded_data = loaded_df.collect()
        
        for orig, loaded in zip(original_data, loaded_data):
            assert orig.subject_id == loaded.subject_id
            assert orig.trial_id == loaded.trial_id
            assert orig.channel == loaded.channel
            assert orig.timepoint == loaded.timepoint
            assert orig.value == loaded.value
            assert orig.group == loaded.group
    
    @pytest.mark.unit
    def test_config_handler_integration(self, sample_config_handler):
        """Test integration with UnifiedConfigHandler."""
        # Test that config handler provides necessary data input configuration
        assert sample_config_handler.groups is not None
        assert isinstance(sample_config_handler.groups, dict)
        assert len(sample_config_handler.groups) > 0
        
        # Test data input validation
        sample_config_handler.dataInputPart1_validate()
        
        # Test that we can get raw config for data processing
        raw_config = sample_config_handler.get_raw_config()
        assert 'data_input' in raw_config
        assert 'groups' in raw_config['data_input']
