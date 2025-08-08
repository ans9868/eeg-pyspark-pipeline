import random
import string
from typing import Any, Dict, List, Iterator

from pyspark.sql.types import Row

# should make into UDTF? 
def process_epoch(epoch_id: int, subject_id: str, epoch: Any, config: Dict[str, Any] = None) -> Iterator[Row]:
    # Use the config passed from the UDTF (which already has the broadcast config resolved)
    if config is None:
        # Fallback to global broadcast config if no config passed
        try:
            from eeg_spark_etl.core.global_config import global_broadcast_config
            if global_broadcast_config is not None:
                print("🌐 process_epoch: Using global broadcast ConfigManager")
                try:
                    config_manager = global_broadcast_config.value
                    print(f"   📋 ConfigManager project: {config_manager.project_name}")
                    config = config_manager.get_raw_config()
                except Exception as e:
                    print(f"❌ Error accessing global broadcast config: {e}")
                    raise ValueError("Global broadcast config failed - cannot proceed")
            else:
                print("❌ Global broadcast config not available")
                raise ValueError("Global broadcast config not initialized - cannot proceed")
        except ImportError:
            print("❌ Global broadcast config module not found")
            raise ValueError("Global broadcast config module not available")
    else:
        print(f"ℹ️  process_epoch - {epoch_id}: Using config passed from UDTF (config type: {type(config)})")
        # Config is already resolved by the UDTF, so we can use it directly
    """
    Processes a single epoch and yields feature data matching the schema.
    
    Args:
        epoch_id: ID of the epoch being processed
        subject_id: ID of the subject
        epoch: MNE Epochs object containing the epoch data
        config: Configuration dictionary
        
    Yields:
        Row objects that match the feature schema
    """
    
    # Get frequency bands from config
    preprocessing_config = config.get('preprocessing', {})
    freq_bands = preprocessing_config.get('bands', {})
    
    if not freq_bands:
        raise ValueError("❌ No frequency bands found in config. Please add 'bands' section to 'preprocessing' config.")
    
    # Validate frequency bands structure
    for band_name, band_range in freq_bands.items():
        if not isinstance(band_range, list) or len(band_range) != 2:
            raise ValueError(f"❌ Invalid frequency band format for '{band_name}'. Expected [low, high] but got {band_range}")
        if band_range[0] >= band_range[1]:
            raise ValueError(f"❌ Invalid frequency range for '{band_name}': low ({band_range[0]}) must be less than high ({band_range[1]})")
    
    # Calculate min and max frequencies from all bands
    fmin = min(band_range[0] for band_range in freq_bands.values())
    fmax = max(band_range[1] for band_range in freq_bands.values())
    
    # Get channel names from the epoch
    channel_names = epoch.info['ch_names']
    
    # Get feature extraction method from config
    feature_config = config.get('feature_extraction', {})
    method = feature_config.get('method', 'welch')

    
    
    # Get selected features from config
    selected_features = feature_config.get('features', [])

    # Get display settings from config
    show_intermediate_results = feature_config.get('show_intermediate_results', 'No') == 'Yes'
    show_intermediate_counts = feature_config.get('show_intermediate_counts', 'No') == 'Yes'

    # need ensure that the method is valid, and that the fmin and fmax are within the range of the epoch
    if method.lower() not in ['welch', 'multitaper']:
        raise ValueError(f"❌ Invalid method: {method}. Valid methods are 'welch', 'multitaper'.")

    # Compute PSD for the epoch
    epoch_psd = epoch.compute_psd(fmin=fmin, fmax=fmax, verbose=False, method=method.lower(), n_jobs=-1)

    # Process each channel and frequency band # TODO: parallelize this (better paralize ad channel or band)
    for channel_name in channel_names:
        for band_name, (band_low, band_high) in freq_bands.items():
            # Extract power in the specific frequency band for this channel
            channel_psd = epoch_psd.get_data(picks=channel_name, fmin=band_low, fmax=band_high)
            
            # Calculate band power (mean across frequencies)
            band_power = channel_psd.mean(axis=-1)[0][0]
            
            # Normalize PSD if configured
            if preprocessing_config.get('normalize_psd', False):
                # Normalize by total power across all frequencies
                total_power = epoch_psd.get_data(picks=channel_name).sum(axis=-1)
                if total_power > 0:
                    band_power = band_power / total_power
            
            # Create Row for band power feature
            feature_row: Row = Row(
                SubjectID=subject_id,
                EpochID=str(epoch_id),
                Electrode=channel_name,
                WaveBand=band_name,
                FeatureName="band_power",
                FeatureValue=float(band_power),
                table_type="epoch"
            )
            yield feature_row


'''
# Dummy implementation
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
'''