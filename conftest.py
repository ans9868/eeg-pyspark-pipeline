"""
Pytest configuration and fixtures for EEG PySpark Pipeline tests.
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.sql import Row
import numpy as np
import pandas as pd
import sys
import os
import mne
from mne.datasets import sample

# Add the current directory to Python path for imports
sys.path.insert(0, str(Path(__file__).parent))

from config_handler import UnifiedConfigHandler


@pytest.fixture(scope="session")
def spark_session():
    """
    Create a Spark session for testing.
    This fixture is session-scoped to avoid recreating Spark for each test.
    """
    spark = SparkSession.builder \
        .appName("EEG-PySpark-Tests") \
        .master("local[2]") \
        .config("spark.sql.adaptive.enabled", "false") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "false") \
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
        .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
        .config("spark.driver.memory", "2g") \
        .config("spark.executor.memory", "2g") \
        .getOrCreate()
    
    # Set log level to WARN to reduce noise
    spark.sparkContext.setLogLevel("WARN")
    
    yield spark
    
    spark.stop()


@pytest.fixture(scope="session")
def mne_sample_data():
    """
    Load MNE sample dataset for testing.
    This fixture is session-scoped to avoid reloading data for each test.
    """
    # Download sample data if not already present
    data_path = sample.data_path()
    
    # Load the sample raw data
    raw_fname = data_path / 'MEG' / 'sample' / 'sample_audvis_raw.fif'
    raw = mne.io.read_raw_fif(raw_fname, preload=True)
    
    # Create epochs for testing
    events = mne.find_events(raw, stim_channel='STI 014')
    event_id = {'auditory/left': 1, 'auditory/right': 2, 'visual/left': 3, 'visual/right': 4}
    tmin, tmax = -0.2, 0.5
    epochs = mne.Epochs(raw, events, event_id, tmin, tmax, preload=True)
    
    return {
        'raw': raw,
        'epochs': epochs,
        'events': events,
        'data_path': data_path
    }


@pytest.fixture
def sample_eeg_data(spark_session, mne_sample_data):
    """
    Create sample EEG data for testing using MNE sample data.
    Returns a Spark DataFrame with typical EEG structure.
    """
    epochs = mne_sample_data['epochs']
    
    # Extract data and create realistic structure
    data = []
    for i, epoch in enumerate(epochs):
        # Get channel data for this epoch
        epoch_data = epoch.get_data()[0]  # Shape: (n_channels, n_times)
        
        # Create features vector (flattened channel data)
        features = epoch_data.flatten()
        
        # Create sample data
        data.append({
            'SubjectID': f'sub-{i//2+1:03d}',  # 2 epochs per subject
            'EpochID': str(i % 2),
            'Group': 'control' if i % 2 == 0 else 'patient',
            'features': Vectors.dense(features.tolist())
        })
    
    # Convert to Spark DataFrame
    schema = StructType([
        StructField("SubjectID", StringType(), False),
        StructField("EpochID", StringType(), False),
        StructField("Group", StringType(), True),
        StructField("features", VectorUDT(), False)
    ])
    
    df = spark_session.createDataFrame(data, schema)
    return df


@pytest.fixture
def sample_config_handler():
    """
    Create a sample UnifiedConfigHandler for testing.
    Uses a minimal test configuration with actual test data files.
    """
    # Get the project root directory
    project_root = Path(__file__).parent.parent
    
    # Create a temporary config file
    test_config = {
        'project': {
            'name': 'test_project',
            'experiment_type': 'ML (Classification)',
            'deployment_method': 'Docker'
        },
        'data_input': {
            'groups': {
                'control': [
                    str(project_root / 'tests' / 'test_data' / 'sub-001_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_data' / 'sub-002_task-eyesclosed_eeg.set')
                ],
                'patient': [
                    str(project_root / 'tests' / 'test_data' / 'sub-003_task-eyesclosed_eeg.set'),
                    str(project_root / 'tests' / 'test_data' / 'sub-004_task-eyesclosed_eeg.set')
                ]
            },
            'reuse_processed_subjects': 'Yes'
        },
        'preprocessing': {
            'window_size': 6.0,
            'sliding_window': 0.0,
            'normalize_psd': 'Yes',
            'reject_by_annotation': 'Yes'
        },
        'feature_extraction': {
            'method': 'welch',
            'output_format': 'ml',
            'features': {
                'per_channel_across_bands': ['band_power'],
                'per_channel_per_band': ['band_power']
            }
        },
        'feature_transformation': {
            'transformations': ['Standard scaler'],
            'synthetic': 'None',
            'minmax_range': [-1.0, 1.0]
        },
        'ray': {
            'models': ['KNN'],
            'metric': 'accuracy'
        },
        'pyspark': {
            'master': 'local[2]',
            'driver_memory': '2g',
            'executor_memory': '2g',
            'executor_cores': 2,
            'shuffle_partitions': 200
        }
    }
    
    # Write to temporary file
    import yaml
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(test_config, f)
        temp_config_path = f.name
    
    try:
        config_handler = UnifiedConfigHandler(temp_config_path)
        yield config_handler
    finally:
        # Clean up temporary file
        os.unlink(temp_config_path)


@pytest.fixture
def temp_dir():
    """
    Create a temporary directory for test files.
    Automatically cleaned up after test.
    """
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_transformer_data(spark_session):
    """
    Create simple sample data for transformer testing without MNE dependencies.
    Returns a DataFrame with small, predictable features for fast testing.
    """
    # Create simple, predictable test data
    data = []
    
    # Create 8 samples (4 subjects, 2 epochs each) with small feature vectors
    for i in range(8):
        # Create small feature vector (4 features) with predictable values
        features = [float(i + j) for j in range(4)]  # [i, i+1, i+2, i+3]
        
        data.append({
            'SubjectID': f'sub-{i//2+1:03d}',  # 2 epochs per subject
            'EpochID': str(i % 2),
            'Group': 'control' if i % 2 == 0 else 'patient',
            'features': Vectors.dense(features)
        })
    
    # Convert to Spark DataFrame
    schema = StructType([
        StructField("SubjectID", StringType(), False),
        StructField("EpochID", StringType(), False),
        StructField("Group", StringType(), True),
        StructField("features", VectorUDT(), False)
    ])
    
    df = spark_session.createDataFrame(data, schema)
    return df


@pytest.fixture
def sample_transformer_data_mne(spark_session, mne_sample_data):
    """
    Create sample data specifically for transformer testing using MNE sample data.
    Returns a DataFrame with features that can be transformed.
    This fixture is slower but provides more realistic data.
    """
    epochs = mne_sample_data['epochs']
    
    # Extract data and create realistic structure
    data = []
    for i, epoch in enumerate(epochs):
        # Get channel data for this epoch
        epoch_data = epoch.get_data()[0]  # Shape: (n_channels, n_times)
        
        # Create features vector (flattened channel data)
        features = epoch_data.flatten()
        
        # Create sample data
        data.append({
            'SubjectID': f'sub-{i//2+1:03d}',  # 2 epochs per subject
            'EpochID': str(i % 2),
            'Group': 'control' if i % 2 == 0 else 'patient',
            'features': Vectors.dense(features.tolist())
        })
    
    # Convert to Spark DataFrame
    schema = StructType([
        StructField("SubjectID", StringType(), False),
        StructField("EpochID", StringType(), False),
        StructField("Group", StringType(), True),
        StructField("features", VectorUDT(), False)
    ])
    
    df = spark_session.createDataFrame(data, schema)
    return df


@pytest.fixture(scope="session")
def test_data_dir():
    """
    Create a temporary directory for test data files.
    Session-scoped to persist across tests.
    """
    temp_dir = tempfile.mkdtemp(prefix="eeg_test_data_")
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


# Pytest configuration
def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "unit: mark test as a unit test"
    )
    config.addinivalue_line(
        "markers", "integration: mark test as an integration test"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )
    config.addinivalue_line(
        "markers", "spark: mark test as requiring Spark session"
    )


def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers based on test names."""
    for item in items:
        # Add spark marker to tests that use spark_session fixture
        if "spark_session" in item.fixturenames:
            item.add_marker(pytest.mark.spark)
        
        # Add slow marker to tests that might be slow
        if any(keyword in item.name.lower() for keyword in ['slow', 'integration', 'e2e']):
            item.add_marker(pytest.mark.slow)
        
        # Add unit marker to tests that don't require spark
        if "spark_session" not in item.fixturenames and "integration" not in item.name.lower():
            item.add_marker(pytest.mark.unit)
