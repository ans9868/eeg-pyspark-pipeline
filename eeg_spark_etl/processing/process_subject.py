from typing import Any, Dict, List, Iterator, Optional, Union
from pathlib import Path
import numpy as np
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import Row, StructType
from pyspark.sql.functions import udtf
from eeg_spark_etl.core.schema_definition import get_feature_schema
import os

from eeg_spark_etl.processing.process_epoch import process_epoch
from eeg_spark_etl.utils.raw_loader import load_raw_eeg

# Import UnifiedConfigHandler for type hints
try:
    from config_handler import UnifiedConfigHandler
except ImportError:
    # Fallback for when config_handler is not available
    UnifiedConfigHandler = None
from eeg_spark_etl.core.data_io import check_stage_reuse_robust, save_stage_hash, load_stage_data




# Factory function that returns a UDTF class with config
def make_process_subject_udtf(config: 'UnifiedConfigHandler', schema: StructType, expected_electrodes: Optional[List[str]] = None):
    """
    Factory function that creates a ProcessSubjectUDTF class with the given config and schema.
    This allows us to pass config via closure pattern and schema as parameter.

    A UDTF is a user defined table function in spark. It is used to create a dataframe in a distributed manner.

    This function executes on the spark worker.
    It is in a wrapper function to allow the creation of the UDTF class which needs to be registered with spark.

    __init__: Initializes the UDTF class with the given config and schema.
    eval: Evaluates the UDTF class with the given row.

    """
    @udtf(returnType=schema)
    class ProcessSubjectUDTF:
        def __init__(self):
            import threading
            import os
            self.config = config  # ✔️ accessed via closure
            self.expected_electrodes = expected_electrodes  # Pass expected electrodes
            thread_id = threading.get_ident()
            process_id = os.getpid()
            print(f"✅ ProcessSubjectUDTF: Using config from closure [PID: {process_id}, Thread: {thread_id}]")
            print(f"   📋 Config project: {self.config.project_name}")
            if expected_electrodes:
                print(f"   🧠 Expected electrodes: {len(expected_electrodes)} channels")
        
        def eval(self, row: Row) -> Iterator[Row]:
            """
            Process a single subject and yield feature rows.
            Uses config from closure pattern.
            Row contains: SubjectID, Group, Path
            """
            # Extract subject info from row (no config column needed)
            subject_id = row["SubjectID"]
            group = row["Group"]
            file_path = row["Path"]
            
            # Get config from closure
            config = self.config
            
            # Process the subject and yield features (config already validated in main.py)
            yield from self._process_single_subject(subject_id, group, file_path, config)
        
        def _process_single_subject(self, subject_id: str, group: str, file_path: str, config: 'UnifiedConfigHandler') -> Iterator[Row]:
            """Helper method to process a single subject"""
            show_intermediate_results = config.show_intermediate_results
            show_intermediate_counts = config.show_intermediate_counts
            
            print(f"🔄 Processing subject: {subject_id}")
            
            # Load and process EEG data
            try:
                import mne
                # Load raw EEG data
                raw = load_raw_eeg(file_path, preload=True, verbose=False)

                downsampling = config.downsampling
                if downsampling is not None and float(downsampling) > 0:
                    original_sfreq = float(raw.info["sfreq"])
                    if abs(original_sfreq - float(downsampling)) > 1e-6:
                        print(f"   🔄 Downsampling {subject_id}: {original_sfreq} Hz -> {float(downsampling)} Hz")
                        raw.resample(float(downsampling), verbose=False)
                
                
                # Validate electrode consistency for ML format
                output_format = config.output_format
                if output_format == "ml" and self.expected_electrodes is not None:
                    current_electrodes = raw.info['ch_names']
                    if current_electrodes != self.expected_electrodes:
                        raise ValueError(f"❌ Electrode mismatch for subject {subject_id}. Expected: {self.expected_electrodes}, Got: {current_electrodes}")
                    print(f"   ✅ Electrode validation passed for {subject_id}")
                
                # Get sampling frequency
                sfreq = raw.info['sfreq']
                
                # Remove boundary events by marking them as BAD_boundary
                reject_by_annotation = config.reject_by_annotation
                if reject_by_annotation:
                    for i, desc in enumerate(raw.annotations.description):
                        if 'boundary' in desc:
                            raw.annotations.description[i] = 'BAD_boundary'
                

                # Create epochs with sliding window
                try:
                    window_size = config.window_size
                    sliding_window = config.sliding_window
                except Exception as e:
                    raise ValueError(f"❌ Error getting window size or sliding window for subject {subject_id}: {e}")
                
                step_size = window_size - (sliding_window * window_size)
                if step_size <= 0:
                    raise ValueError(
                        f"❌ sliding_window must be less than 1.0 as a fraction of window_size; "
                        f"got window_size={window_size}, sliding_window={sliding_window}"
                    )
                start_times = np.arange(0, raw.times[-1] - window_size, step_size)
                events = np.array([[int(t * sfreq), 0, 1] for t in start_times])
                
                # Prepare epoch rejection parameters if enabled
                reject_dict = None
                flat_dict = None
                
                # Check if epoch rejection is enabled
                preprocessing_config = config.get_preprocessing_config()
                use_epoch_rejection = preprocessing_config.get('use_epoch_rejection', 'No') == 'Yes'
                if use_epoch_rejection:
                    print(f"   🔍 Configuring epoch rejection for {subject_id}...")
                    epoch_rejection_config = preprocessing_config.get('epoch_rejection', {})
                    try:
                        reject_threshold = epoch_rejection_config.get('reject', 800.0)  # Default 800 μV
                    except Exception as e:
                        raise ValueError(f"❌ Error getting reject threshold for subject {subject_id}: {e}")
                    try:
                        flat_threshold = epoch_rejection_config.get('flat', 0.1)  # Default 0.1 μV
                    except Exception as e:
                        raise ValueError(f"❌ Error getting flat threshold for subject {subject_id}: {e}")
                    
                    # Convert to MNE format (microvolts to volts)
                    reject_dict = {'eeg': reject_threshold * 1e-6}  # Convert μV to V
                    flat_dict = {'eeg': flat_threshold * 1e-6}  # Convert μV to V
                    
                    print(f"   📊 Reject threshold: {reject_threshold}μV, Flat threshold: {flat_threshold}μV")
                else:
                    print(f"   ℹ️  Epoch rejection disabled for {subject_id}")
                
                # Create epochs
                # TODO allow baseline, detrend and preload = false as options in config-maker.py
                epochs = mne.Epochs(
                    raw, events, event_id=1, tmin=0, tmax=window_size,
                    baseline=None, detrend=None, preload=True, verbose=False,
                    reject_by_annotation=reject_by_annotation,
                    reject=reject_dict,
                    flat=flat_dict
                )
                
                print(f"   ✅ Created {len(epochs)} epochs for subject {subject_id}")
                
            except Exception as e:
                raise RuntimeError(f"Error creating mne.raw and/or mne.Epochs for EEG data for subject {subject_id}: {e}")
            
            # Process each epoch
            print(f"🔄 Processing {len(epochs)} epochs for subject {subject_id}...")
            
            # Developer notes: Performance optimization for large datasets
            # - Add batch processing (e.g., process 100 epochs at a time) to reduce memory pressure
                # -  this would require splititng up the raw .set files into smaller files.
            # - Add memory-efficient epoch creation (preload=False for large datasets)
            # - Add configurable performance settings (batch_size, large_dataset_threshold, memory_efficient)
            # - Consider vectorized feature computation to reduce per-epoch overhead
            # - Performance issue: 1,990 epochs took 119s vs 390 epochs took 15s (7.9x slower for 5.1x more data)
            # ✅ Good News:
            # 1.2x real-time processing is actually quite fast
            # Linear scaling would be 5.1x slower, you got 7.9x (only 1.5x worse)
            # Memory usage is reasonable (~900MB)
            # Results are correct (no errors, proper feature extraction)
            # ⚠️ Areas for Improvement:
            # Per-epoch time increased by 1.6x (could be optimized)
            # Memory efficiency could be better
            # Batch processing would help with large datasets
            
            feature_count = 0
            
            for epoch_id in range(len(epochs)):
                epoch = epochs[epoch_id]
                
                # Process epoch and get features
                try:
                    epoch_features = process_epoch(epoch_id, subject_id, epoch, config, group)
                    if show_intermediate_results:
                        for feature in epoch_features: 
                            feature_count += 1
                            yield feature
                    else:
                        yield from epoch_features
                except Exception as e:
                    print(f"⚠️  Error processing epoch {epoch_id} for subject {subject_id}: {e}")
                    continue
            
            # UDTF completes when all epochs have been processed for a subject.


            if show_intermediate_counts:
                if feature_count > 0:
                    print(f"   ✅ Extracted {feature_count} features from {len(epochs)} epochs")
                    print(f"   📊 UDTF yielded {feature_count} rows")
                else:
                    print(f"   ⚠️  No features extracted from UDTF")
            elif show_intermediate_results:
                if feature_count > 0:
                    print(f"   ✅ Processed {len(epochs)} epochs for subject {subject_id}")
                else:
                    print(f"   ⚠️  No features extracted from UDTF")
    
    return ProcessSubjectUDTF


# DEPRECATED: check_config function - config validation now happens upfront in main.py
# All config parameters are accessed directly from the validated config dict
"""
def check_config(subject_id: str, config: Dict[str, Any], file_path: str) -> Dict[str, Any]:
    '''
    Check and extract configuration parameters for a subject.
    
    Args:
        subject_id: Subject identifier
        config: Configuration dictionary (already validated in main.py)
        file_path: Path to the subject's EEG file
        
    Returns:
        Dictionary containing configuration parameters
    '''
    # Get preprocessing settings from config
    preprocessing_config = config.get('preprocessing', {})
    window_size = preprocessing_config.get('window_size', 3.0)
    sliding_window = preprocessing_config.get('sliding_window', 0.5)
    reject_by_annotation = preprocessing_config.get('reject_by_annotation', 'Yes') == 'Yes'
    downsampling = preprocessing_config.get('downsampling', None)
    normalize_psd = preprocessing_config.get('normalize_psd', 'Yes') == 'Yes'
    
    # Get epoch rejection settings from config
    use_epoch_rejection = preprocessing_config.get('use_epoch_rejection', 'No') == 'Yes'
    epoch_rejection_config = preprocessing_config.get('epoch_rejection', {})
    
    # Get frequency bands from config
    bands = preprocessing_config.get('bands', {})
    
    # Get feature extraction method from config
    feature_config = config.get('feature_extraction', {})
    method = feature_config.get('method', 'welch')
    
    # Get selected features from config
    features = feature_config.get('features', {})
    
    # Get output format from config
    output_format = feature_config.get('output_format', 'analysis')
    
    # Validate file exists
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"EEG file not found: {file_path}")
    
    # Return configuration parameters
    return {
        'window_size': window_size,
        'sliding_window': sliding_window,
        'reject_by_annotation': reject_by_annotation,
        'downsampling': downsampling,
        'normalize_psd': normalize_psd,
        'use_epoch_rejection': use_epoch_rejection,
        'epoch_rejection_config': epoch_rejection_config,
        'bands': bands,
        'method': method,
        'features': features,
        'output_format': output_format
    }
"""
