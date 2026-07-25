from pyspark.sql.types import ArrayType, StructType, StructField, StringType, FloatType, IntegerType
from pyspark.ml.linalg import VectorUDT

# Subject table schema, - not used but its good for reference -
def get_subject_schema() -> StructType:
    return StructType([
        StructField("SubjectID", IntegerType(), False),  # SubjectID should be integer for consistency
        StructField("Group", StringType(), False),
        StructField("Path", StringType(), False),
    ])

from typing import Optional, Dict, Any, List
import mne

# Import UnifiedConfigHandler for type hints
try:
    from config_handler import UnifiedConfigHandler
except ImportError:
    # Fallback for when config_handler is not available
    UnifiedConfigHandler = None

# KEEP - Deprecated but may bring back in the future. Features table schema  where each row is a feature for a subject and epoch 
def get_feature_schema(schema_type: str, channel_names: Optional[List[str]] = None, config: Optional['UnifiedConfigHandler'] = None) -> StructType:
    if schema_type == "analysis":
        return StructType([
            StructField("SubjectID", IntegerType(), False),  # SubjectID should be integer for categorical ANOVA
            StructField("EpochID", IntegerType(), False),
            StructField("Group", StringType(), True),
            StructField("Electrode", StringType(), True),
            StructField("WaveBand", StringType(), True), # is waveband needed ? since we can use table_type
            StructField("FeatureName", StringType(), True), 
            StructField("FeatureValue", FloatType(), True), # can make into doubleType but doubletypes don't 'playnice' with most ML systems, decreasing accuracy significantly. *This was a tough lessong to learn*
            StructField("table_type", StringType(), True) # table type's are epoch, electrode and waveband in current setup
        ])
    elif schema_type == "ml":
        if channel_names is None or config is None:
            raise ValueError("Channel names and config required for ML schema generation")
        
        return generate_ml_schema(channel_names, config)
    elif schema_type == "raw-waveform":
        return get_raw_waveform_schema()
    else:
        raise ValueError(f"Unknown schema type: {schema_type}. Valid types are 'analysis', 'ml', and 'raw-waveform'")


def get_raw_waveform_schema() -> StructType:
    return StructType([
        StructField("SubjectID", IntegerType(), False),
        StructField("EpochID", IntegerType(), False),
        StructField("Group", StringType(), True),
        StructField("waveform", ArrayType(FloatType()), False),
        StructField("n_channels", IntegerType(), False),
        StructField("n_times", IntegerType(), False),
        StructField("sfreq", FloatType(), False),
        StructField("channel_names", ArrayType(StringType()), False),
    ])

def generate_ml_schema(channel_names: List[str], config: 'UnifiedConfigHandler') -> StructType:
    """
    Generate ML schema using DenseVector format for features.
    
    Args:
        channel_names: List of channel names from the EEG data
        config: UnifiedConfigHandler containing frequency bands and features
        
    Returns:
        StructType: ML-optimized schema with DenseVector for features
    """
    # Schema with DenseVector for all features
    return StructType([
        StructField("SubjectID", IntegerType(), False),  # SubjectID should be integer for categorical ANOVA
        StructField("EpochID", IntegerType(), False), 
        StructField("Group", StringType(), True),
        StructField("features", VectorUDT(), False)  # DenseVector containing all features
    ])


# DEPRECATED - may bring back in the future. 

'''
This here creates the name for the columns for the features table.
 This was implemented before using Spark dense vector for feature transformations.
'''


# def generate_ml_schema(channel_names: List[str], config: Dict[str, Any]) -> StructType:
#     """
#     Generate ML schema based on electrodes, frequency bands, and selected features.
    
#     Args:
#         channel_names: List of channel names from the EEG data
#         config: Configuration dictionary containing frequency bands and features
        
#     Returns:
#         StructType: ML-optimized schema with one column per feature
#     """
#     # Base fields
#     base_fields = [
#         StructField("SubjectID", StringType(), False),
#         StructField("EpochID", StringType(), False)
#     ]
    
#     # Use provided channel names
#     electrodes = channel_names
    
#     # Get frequency bands and features from config
#     freq_bands = config.get('preprocessing', {}).get('bands', {})
#     feature_config = config.get('feature_extraction', {})
#     selected_features = feature_config.get('features', {})
    
#     # Generate per channel per band features
#     per_channel_per_band_features = selected_features.get('per_channel_per_band', [])
#     for electrode in electrodes:
#         for band_name in freq_bands.keys():
#             for feature_name in per_channel_per_band_features:
#                 if feature_name == 'none':
#                     continue
#                 column_name = f"{electrode}_{band_name}_{feature_name}"
#                 base_fields.append(StructField(column_name, FloatType(), True))
    
#     # Generate per channel across all bands features
#     per_channel_across_bands_features = selected_features.get('per_channel_across_bands', [])
#     for electrode in electrodes:
#         for feature_name in per_channel_across_bands_features:
#             if feature_name == 'none':
#                 continue
#             column_name = f"{electrode}_all_bands_{feature_name}"
#             base_fields.append(StructField(column_name, FloatType(), True))
    
#     return StructType(base_fields)
