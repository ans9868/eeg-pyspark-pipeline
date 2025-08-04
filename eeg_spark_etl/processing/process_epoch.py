import random
import string
from typing import Any, Dict, List

from pyspark.sql.types import Row

# should make into UDTF? 
def process_epoch(epoch_id: int, subject_id: str, epoch, config: Dict[str, Any], sfreq: float) -> List[Row]:
    """
    Processes a single epoch and returns feature data matching the schema.
    
    Args:
        epoch_id: ID of the epoch being processed
        subject_id: ID of the subject
        epoch: MNE Epochs object containing the epoch data
        config: Configuration dictionary
        sfreq: Sampling frequency of the EEG data
        
    Returns:
        List of Row objects that match the feature schema
    """
    # TODO: Consider switching to DataFrame return type
    # With ~170 rows per epoch, DataFrame approach would be more efficient:
    # 1. Scale: 170 rows is substantial enough that DataFrame overhead is justified
    # 2. Performance: DataFrame operations are optimized for this size
    # 3. Consistency: Everything stays as DataFrames throughout the pipeline
    # 4. Type Safety: No List → DataFrame conversions needed
    # 5. Memory: DataFrame's Tungsten format is more efficient for 170+ rows
    # 
    # Current: List[Row] → DataFrame conversion per epoch
    # Alternative: DataFrame from start, direct union operations
    
    
    features: List[Row] = []
    
    # Generate features for different electrodes and wavebands
    electrodes: List[str] = ["Fp1", "Fp2", "F3", "F4", "C3", "C4"]
    wavebands: List[str] = ["alpha", "beta", "theta", "delta"]
    feature_names: List[str] = ["power", "frequency", "amplitude"]
    
    for electrode in electrodes:
        for waveband in wavebands:
            for feature_name in feature_names:
                # Generate dummy feature value
                feature_value: float = random.uniform(0.1, 10.0)
                
                # Create Row matching the feature schema
                feature_row: Row = Row(
                    SubjectID=subject_id,
                    EpochID=str(epoch_id),
                    Electrode=electrode,
                    WaveBand=waveband,
                    FeatureName=feature_name,
                    FeatureValue=feature_value,
                    table_type="epoch"  # This epoch's features
                )
                features.append(feature_row)
    
    return features
