from typing import Any, Dict, List
from pathlib import Path
import numpy as np
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import Row

from eeg_spark_etl.processing.process_epoch import process_epoch
from eeg_spark_etl.core.data_io import check_stage_reuse_robust, save_stage_hash, load_stage_data
try:
    import mne
except ImportError:
    print("❌ MNE not found in process_subject.py! Docker container is not properly configured. Please check the Dockerfile and start-pipelines.py.")
    raise ImportError("MNE not found process_subject.py. Please install it using 'pip install mne'.")


def check_config(subject_id: str, config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validates and extracts configuration parameters for subject processing.
    
    Args:
        subject_id: ID of the subject being processed
        config: Configuration dictionary
        
    Returns:
        Dictionary containing validated config parameters
        
    Raises:
        ValueError: If required config parameters are missing or invalid
    """
    try:
        # Data input settings
        data_input_config = config.get('data_input', {})
        groups = data_input_config.get('groups', {})
        
        # Find the file path for this subject
        subject_file_path = None
        for group_name, file_paths in groups.items():
            for file_path in file_paths:
                if subject_id in file_path:
                    subject_file_path = file_path
                    break
            if subject_file_path:
                break
        
        if not subject_file_path:
            raise ValueError(f"Subject {subject_id} not found in any group file paths")
        
        # Preprocessing settings
        preprocessing_config = config.get('preprocessing', {})
        window_size = preprocessing_config.get('window_size', 3.0)
        sliding_window = preprocessing_config.get('sliding_window', 0.5)
        reject_by_annotation_str = preprocessing_config.get('reject_by_annotation', 'Yes')
        reject_by_annotation = reject_by_annotation_str == 'Yes'
        
        # Feature extraction settings
        feature_config = config.get('feature_extraction', {})
        method = feature_config.get('method', 'Welch (default)')
        
        # Get display settings from config
        show_intermediate_results = feature_config.get('show_intermediate_results', 'No') == 'Yes'
        show_intermediate_counts = feature_config.get('show_intermediate_counts', 'No') == 'Yes'
        
        # Output settings
        project_config = config.get('project', {})
        project_name = project_config.get('name', 'eeg_pipeline')
        base_output_dir = project_config.get('output_dir', './data')
        output_dir = Path(base_output_dir) / project_name
        
        # Return validated config parameters
        return {
            'subject_file_path': subject_file_path,
            'window_size': window_size,
            'sliding_window': sliding_window,
            'reject_by_annotation': reject_by_annotation,
            'method': method,
            'show_intermediate_results': show_intermediate_results,
            'show_intermediate_counts': show_intermediate_counts,
            'project_name': project_name,
            'output_dir': output_dir
        }
        
    except KeyError as e:
        raise ValueError(f"Missing required config parameter: {e}")
    except Exception as e:
        raise ValueError(f"Error parsing config: {e}")


def process_subject(subject_id: str, spark: SparkSession, config: Dict[str, Any]) -> DataFrame:
    """
    Processes a single subject by loading EEG data, creating epochs, and extracting features.
    Uses config parameters for preprocessing settings and handles raw data reuse/saving.
    """
    
    print(f"🔄 Processing subject: {subject_id}")
    
    # Validate and extract config parameters
    config_params = check_config(subject_id, config)
    
    # ========================================
    # LOAD AND PROCESS RAW EEG DATA
    # ========================================
    # TODO: Implement raw data reuse functionality
    # - Check for existing raw data with hash validation
    # - Load existing raw data if hash matches
    # - Process raw data if no reuse possible
    print(f"📥 Loading EEG data from: {config_params['subject_file_path']}")
    
    try:
        
        # Load raw EEG data
        raw = mne.io.read_raw_eeglab(config_params['subject_file_path'], preload=True)
        
        # Get sampling frequency
        sfreq = raw.info['sfreq']
        
        # Remove boundary events by marking them as BAD_boundary
        if config_params['reject_by_annotation']:
            for i, desc in enumerate(raw.annotations.description):
                if 'boundary' in desc:
                    raw.annotations.description[i] = 'BAD_boundary'
        
        
        # Create epochs with sliding window # TODO: review and make sure this is correct
        step_size = config_params['window_size'] - (config_params['sliding_window'] * config_params['window_size']) # example: stepsize = 3 seconds - (0.5 * 3 seconds) = 1.5 seconds
        start_times = np.arange(0, raw.times[-1] - config_params['window_size'], step_size)
        events = np.array([[int(t * sfreq), 0, 1] for t in start_times])
        
        # Create epochs
        epochs = mne.Epochs(
            raw, events, event_id=1, tmin=0, tmax=config_params['window_size'],
            baseline=None, detrend=1, preload=True, verbose=False,
            reject_by_annotation=config_params['reject_by_annotation']
        )
        
        print(f"   ✅ Created {len(epochs)} epochs for subject {subject_id}")
        
    except Exception as e:
        raise RuntimeError(f"Error creating mne.raw and/or mne.Epochs for EEG data for subject {subject_id}: {e}")
    
    # ========================================
    # PROCESS EACH EPOCH AND EXTRACT FEATURES
    # ========================================
    print(f"🔄 Processing {len(epochs)} epochs for subject {subject_id}...")
    
    # Initialize empty DataFrame with proper schema
    from eeg_spark_etl.core.schema_definition import get_feature_schema
    schema = get_feature_schema()
    subject_features_df = spark.createDataFrame([], schema)
    subject_features_df.rdd.setName(f"subject_features_{subject_id}")
    
    for epoch_id in range(len(epochs)):
        epoch = epochs[epoch_id]
        
        # Process epoch and get features
        try:
            epoch_features = process_epoch(epoch_id, subject_id, epoch, config)
            if epoch_features:
                # Create DataFrame for this epoch's features
                epoch_df = spark.createDataFrame(epoch_features, schema)
                epoch_df.rdd.setName(f"epoch_{epoch_id}_subject_{subject_id}")
                # Union with the subject features DataFrame
                subject_features_df = subject_features_df.union(epoch_df)
        except Exception as e:
            print(f"⚠️  Error processing epoch {epoch_id} for subject {subject_id}: {e}")
            continue
    
    if config_params['show_intermediate_counts']:
        print(f"   ✅ Extracted {subject_features_df.rdd.setName(f'subject_features_{subject_id}').count()} features from {len(epochs)} epochs")
    
    # ========================================
    # RETURN FINAL DATAFRAME
    # ========================================
    if subject_features_df.rdd.setName(f'subject_features_{subject_id}').count() > 0:
        if config_params['show_intermediate_counts']:
            print(f"   📊 Returning DataFrame with {subject_features_df.rdd.setName(f'subject_features_{subject_id}').count()} rows")
        return subject_features_df
    else:
        print(f"   ⚠️  No features extracted, returning empty DataFrame")
        return subject_features_df