from typing import Any, Dict, List, Iterator
from pathlib import Path
import numpy as np
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import Row
from pyspark.sql.functions import udtf
from eeg_spark_etl.core.schema_definition import get_feature_schema

from eeg_spark_etl.processing.process_epoch import process_epoch
from eeg_spark_etl.core.data_io import check_stage_reuse_robust, save_stage_hash, load_stage_data




def check_config(subject_id: str, config: Dict[str, Any], file_path: str) -> Dict[str, Any]:
    """
    Validates and extracts configuration parameters for subject processing.
    
    Args:
        subject_id: ID of the subject being processed
        config: Configuration dictionary
        file_path: Path to the EEG file for this subject
        
    Returns:
        Dictionary containing validated config parameters
        
    Raises:
        ValueError: If required config parameters are missing or invalid
    """
    try:
        # Use the provided file path directly
        subject_file_path = file_path
        
        # Validate that the file exists
        if not Path(subject_file_path).exists():
            raise ValueError(f"File not found: {subject_file_path}")
        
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


@udtf(returnType=get_feature_schema())
class ProcessSubjectUDTF:
    """
    UDTF class that processes a single subject by loading EEG data, creating epochs, and extracting features.
    Uses config parameters for preprocessing settings and handles raw data reuse/saving.
    """
    
    def __init__(self) -> None:
        """Initialize UDTF - config will be accessed in eval method"""
        # UDTF initialization - config will be accessed when needed
        pass
    
    def eval(self, row: Row) -> Iterator[Row]:
        """
        UDTF evaluation method that processes a single subject.
        
        Args:
            row: Row containing subject_id, config, group, and path information
        """
        
        # Extract parameters from row
        subject_id = row["SubjectID"]
        config_json = row["config"]
        group = row["Group"]
        path = row["Path"]
        
        print(f"🔄 Processing subject: {subject_id}")
        
        # Try to access broadcast config, fall back to JSON config
        try:
            from eeg_spark_etl.core.global_config import get_global_broadcast_config
            global_broadcast_config = get_global_broadcast_config()
            print(f"🔍 Debug: global_broadcast_config = {global_broadcast_config}")
            print(f"🔍 Debug: type = {type(global_broadcast_config)}")
            
            if global_broadcast_config is not None:
                print(f"🌐 ProcessSubjectUDTF eval: Using global broadcast ConfigManager")
                config_manager = global_broadcast_config.value
                config = config_manager.get_raw_config()
            else:
                print(f"ℹ️  ProcessSubjectUDTF eval: Using JSON config from row")
                import json
                config = json.loads(config_json)
        except Exception as e:
            print(f"ℹ️  ProcessSubjectUDTF eval: Using JSON config (broadcast error: {e})")
            import json
            config = json.loads(config_json)
        
        # Validate and extract config parameters
        config_params = check_config(subject_id, config, path)
        
        # Extract display settings from config for local use
        feature_config = config.get('feature_extraction', {})
        show_intermediate_results = feature_config.get('show_intermediate_results', 'No') == 'Yes'
        show_intermediate_counts = feature_config.get('show_intermediate_counts', 'No') == 'Yes'
        
        # Debug: Print config settings for troubleshooting
        if show_intermediate_counts:
            print(f"   🔧 Config: show_intermediate_counts={show_intermediate_counts}, show_intermediate_results={show_intermediate_results}")
        elif show_intermediate_results:
            print(f"   🔧 Config: show_intermediate_results={show_intermediate_results}")

        # ========================================
        # LOAD AND PROCESS RAW EEG DATA
        # ========================================
        # TODO: Implement raw data reuse functionality
        # - Check for existing raw data with hash validation
        # - Load existing raw data if hash matches
        # - Process raw data if no reuse possible
        print(f"📥 Loading EEG data from: {config_params['subject_file_path']}")
        
        try:
            # Import mne in the worker context
            import mne
            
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
        
        feature_count = 0
        
        for epoch_id in range(len(epochs)):
            epoch = epochs[epoch_id]
            
            # Process epoch and get features
            try:
                epoch_features = process_epoch(epoch_id, subject_id, epoch, config)
                if config_params['show_intermediate_results']: # verbose output
                    for feature in epoch_features: 
                        feature_count += 1
                        yield feature
                else:
                    yield from epoch_features #slightly more efficient
            except Exception as e:
                print(f"⚠️  Error processing epoch {epoch_id} for subject {subject_id}: {e}")
                continue
        
        # ========================================
        # UDTF COMPLETE
        # ========================================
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


# def test_process_subject_udtf(spark):
#     """
#     Test function to demonstrate the new row-based ProcessSubjectUDTF pattern.
#     This matches the FilterUDTF example structure.
#     """
#     spark.udtf.register("ProcessSubjectUDTF", ProcessSubjectUDTF)

#     # Define config to pass
#     config_dict = {
#         "preprocessing": {
#             "window_size": 3.0,
#             "sliding_window": 0.5,
#             "reject_by_annotation": "Yes"
#         },
#         "feature_extraction": {
#             "method": "Welch (default)",
#             "show_intermediate_results": "No",
#             "show_intermediate_counts": "Yes"
#         },
#         "project": {
#             "name": "test_pipeline",
#             "output_dir": "./data"
#         }
#     }
#     config_json = json.dumps(config_dict)

#     # Create input DataFrame with subject data (matching the schema)
#     from pyspark.sql.types import StructType, StructField, StringType
#     from pyspark.sql.functions import lit
    
#     subject_schema = StructType([
#         StructField("SubjectID", StringType(), False),
#         StructField("Group", StringType(), False),
#         StructField("Path", StringType(), False),
#     ])
    
#     # Create test data
#     test_data = [
#         ("sub-001", "control", "/path/to/sub-001/eeg/sub-001.set"),
#         ("sub-002", "control", "/path/to/sub-002/eeg/sub-002.set"),
#     ]
    
#     df = spark.createDataFrame(test_data, subject_schema)
#     df_with_config = df.withColumn("config", lit(config_json))
#     df_with_config.createOrReplaceTempView("test_subjects")

#     # Run SQL with TABLE pattern
#     print("Testing ProcessSubjectUDTF with row-based parameters:")
#     spark.sql("SELECT * FROM ProcessSubjectUDTF(TABLE(test_subjects))").show()


# # Uncomment to test:
# # test_process_subject_udtf(spark)