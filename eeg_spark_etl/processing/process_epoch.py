from typing import Any, Dict, Iterator, Optional, List

from pyspark.sql.types import Row
from pyspark.ml.linalg import Vectors, DenseVector
from eeg_spark_etl.utils.feature_extraction_helper import FEATURE_FUNCTIONS
import numpy as np

# Import UnifiedConfigHandler for type hints
try:
    from config_handler import UnifiedConfigHandler
except ImportError:
    # Fallback for when config_handler is not available
    UnifiedConfigHandler = None

# TODO : less forloops and more numpy vectorization for parallilization and possibly joblib for parallel processing the forloops for features extraction 

def get_band_name_from_freq_range(band_low: float, band_high: float, freq_bands: Dict[str, List[float]]) -> str:
    """Get band name from frequency range."""
    for band_name, (low, high) in freq_bands.items():
        if low == band_low and high == band_high:
            return band_name
    raise ValueError(f"No band found for range [{band_low}, {band_high}]")

def pre_calculate_all_band_powers(
    epoch_psd_data: np.ndarray,
    freqs: np.ndarray,
    freq_bands: Dict[str, List[float]],
    channel_names: List[str]
) -> Dict[str, Dict[str, float]]:
    """
    Pre-calculate all band powers for all channels.
    
    Args:
        epoch_psd_data: PSD data for the epoch (channels, frequencies)
        freqs: Frequency array
        freq_bands: Dictionary of band names to [low, high] ranges
        channel_names: List of channel names
        
    Returns:
        Dictionary: {channel_name: {band_name: power_value}}
    """
    # print("🔄 Pre-calculating band powers for relative power calculation...")
    all_channel_band_powers = {}
    
    for channel_idx, channel_name in enumerate(channel_names):
        all_channel_band_powers[channel_name] = {}
        for band_name, (band_low, band_high) in freq_bands.items():
            band_mask = (freqs >= band_low) & (freqs < band_high)
            psd_band = epoch_psd_data[channel_idx, band_mask]
            all_channel_band_powers[channel_name][band_name] = FEATURE_FUNCTIONS['band_power'](psd_band)
    
    return all_channel_band_powers

def calculate_per_channel_per_band_feature(
    feature_name: str,
    channel_idx: int,
    band_low: float,
    band_high: float,
    epoch_psd_data: np.ndarray,
    freqs: np.ndarray,
    pre_calculated_powers: Optional[Dict[str, Dict[str, float]]] = None,
    channel_name: Optional[str] = None,
    freq_bands: Optional[Dict[str, List[float]]] = None
) -> float:
    """
    Calculate a single feature value for a specific channel-band combination.
    
    Args:
        feature_name: Name of the feature to calculate
        channel_idx: Index of the channel
        band_low: Lower frequency bound
        band_high: Upper frequency bound
        epoch_psd_data: PSD epoch data
        freqs: Frequency array
        pre_calculated_powers: Pre-calculated band powers {channel_name: {band_name: power}}
        channel_name: Channel name (required if using pre_calculated_powers)
        freq_bands: Dictionary of frequency bands (required for relative_band_power)
        
    Returns:
        float: Calculated feature value
    """
    if feature_name == 'band_power':
        if pre_calculated_powers and channel_name:
            # Use pre-calculated power
            band_name = get_band_name_from_freq_range(band_low, band_high, freq_bands)
            return pre_calculated_powers[channel_name][band_name]
        else:
            # Calculate on the fly
            band_mask = (freqs >= band_low) & (freqs < band_high)
            psd_band = epoch_psd_data[channel_idx, band_mask]
            return FEATURE_FUNCTIONS[feature_name](psd_band)
    
    if feature_name == 'spectral_entropy':
        # Always calculate on the fly (doesn't benefit from pre-calculation)
        band_mask = (freqs >= band_low) & (freqs < band_high)
        psd_band = epoch_psd_data[channel_idx, band_mask]
        return FEATURE_FUNCTIONS[feature_name](psd_band)
    
    if feature_name == 'relative_band_power':
        if not pre_calculated_powers or not channel_name or not freq_bands:
            raise ValueError("Pre-calculated powers, channel_name, and freq_bands required for relative_band_power")
        
        # Get band name from frequency range
        band_name = get_band_name_from_freq_range(band_low, band_high, freq_bands)
        current_band_power = pre_calculated_powers[channel_name][band_name]
        total_power = sum(pre_calculated_powers[channel_name].values())
        
        if total_power == 0:
            return 0.0
        
        return current_band_power / total_power
    
    raise ValueError(f"❌ Invalid feature name: {feature_name}. Valid names are: band_power, spectral_entropy, relative_band_power for per_channel_per_band")

def process_epoch(epoch_id: int, subject_id: str, epoch: Any, config: Optional['UnifiedConfigHandler'] = None, group: Optional[str] = None) -> Iterator[Row]:
    """
    Processes a single epoch and yields feature data matching the schema.
    This is done inside a spark worker. This function is called by process_subject which is a UDTF called by process_subjects.

    Data Flow Architecture:
    ┌─────────────────┐     ┌──────────────────┐    ┌──────────────────┐
    │  process_epoch  │ ->  │ process_subject  │ -> │ process_subjects │
    │ (Spark Worker)  │     │ (Spark Worker)   │    │ (Spark Driver)   │
    │returns denseVector    │returns dataFrame |    │ returns dataFrame│
    └─────────────────┘     └──────────────────┘    └──────────────────┘
    
    Each epoch is processed independently, extracting frequency-domain features using PSD computation.
    The function yields feature vectors that are collected by the calling UDTF.

    Args:
        epoch_id: ID of the epoch being processed
        subject_id: ID of the subject
        epoch: MNE Epochs object containing the epoch data
        config: UnifiedConfigHandler (passed from UDTF)
        group: Group label for the subject (optional)
        
    Yields:
        Row objects that match the feature schema
    """
    # Validate config parameter
    if config is None:
        raise ValueError("No config provided to process_epoch - cannot proceed")

    output_format = config.output_format
    if output_format == "raw-waveform":
        epoch_data = epoch.get_data()[0].astype(np.float32)
        yield Row(
            SubjectID=subject_id,
            EpochID=epoch_id,
            Group=group,
            waveform=epoch_data.reshape(-1).tolist(),
            n_channels=int(epoch_data.shape[0]),
            n_times=int(epoch_data.shape[1]),
            sfreq=float(epoch.info["sfreq"]),
            channel_names=[str(name) for name in epoch.info["ch_names"]],
        )
        return
    
    # Get frequency bands from config
    freq_bands = config.get_preprocessing_config().get('bands', {})
    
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
    method = config.method
    
    # Get selected features from config
    selected_features = config.features
    
    # Validate method
    if method.lower() not in ['welch', 'multitaper']:
        raise ValueError(f"❌ Invalid method: {method}. Valid methods are 'welch', 'multitaper'.")
    
    # Get epoch data as numpy arrays
    epoch_data = epoch.get_data()  # Shape: (1, channels, time_points) for single epoch
    epoch_data = epoch_data[0]  # Remove epoch dimension: (channels, time_points)
    
    # Compute PSD for the epoch
    epoch_psd = epoch.compute_psd(fmin=fmin, fmax=fmax, verbose=False, method=method.lower(), n_jobs=-1)
    epoch_psd_data = epoch_psd.get_data()[0]  # Shape: (channels, frequencies)
    freqs = epoch_psd.freqs
    
    # Normalize PSD if configured
    if config.normalize_psd:
        epoch_psd_data = epoch_psd_data / np.sum(epoch_psd_data, axis=-1, keepdims=True)
    
    # Process based on output format
    if output_format == "ml":
        yield from process_epoch_ml(epoch_id, subject_id, epoch_data, epoch_psd_data, freqs, freq_bands, channel_names, selected_features, group)
    else:  # analysis format (long table)
        yield from process_epoch_analysis(epoch_id, subject_id, epoch_data, epoch_psd_data, freqs, freq_bands, channel_names, selected_features, group)

def process_epoch_analysis(epoch_id: int, subject_id: str, epoch_data: np.ndarray, epoch_psd_data: np.ndarray, 
                          freqs: np.ndarray, freq_bands: Dict[str, List[float]], channel_names: List[str], 
                          selected_features: Dict[str, List[str]], group: Optional[str] = None) -> Iterator[Row]:
    """Process epoch in analysis format (long table)"""
    
    # Check if we need to pre-calculate band powers
    needs_relative_power = 'relative_band_power' in selected_features.get('per_channel_per_band', [])
    
    # Pre-calculate all band powers if needed
    all_channel_band_powers = None
    if needs_relative_power:
        all_channel_band_powers = pre_calculate_all_band_powers(
            epoch_psd_data, freqs, freq_bands, channel_names
        )
    
    # Process per channel per band features (if selected)
    if selected_features.get('per_channel_per_band', []):
        for channel_idx, channel_name in enumerate(channel_names):
            for band_name, (band_low, band_high) in freq_bands.items():
                # Get channel time data
                channel_data = epoch_data[channel_idx, :]
                
                # Process each selected feature
                for feature_name in selected_features['per_channel_per_band']:
                    if feature_name == 'none':
                        continue
                    
                    # Calculate feature value using standalone function
                    feature_value = calculate_per_channel_per_band_feature(
                        feature_name=feature_name,
                        channel_idx=channel_idx,
                        band_low=band_low,
                        band_high=band_high,
                        epoch_psd_data=epoch_psd_data,
                        freqs=freqs,
                        pre_calculated_powers=all_channel_band_powers,
                        channel_name=channel_name,
                        freq_bands=freq_bands
                    )
                    
                    # Create Row for this feature
                    band_feature_row: Row = Row(
                        SubjectID=subject_id,
                        EpochID=epoch_id,
                        Group=group,
                        Electrode=channel_name,
                        WaveBand=band_name,
                        FeatureName=feature_name,
                        FeatureValue=float(feature_value),
                        table_type="per_channel_per_band"
                    )
                    yield band_feature_row
    
    # Process per channel across all bands features (if selected)
    if selected_features.get('per_channel_across_bands', []):
        for channel_idx, channel_name in enumerate(channel_names):
            # Get channel time data
            channel_data = epoch_data[channel_idx, :]
            
            # Process each selected feature
            for feature_name in selected_features['per_channel_across_bands']:
                if feature_name == 'none':
                    continue
                
                # Calculate feature value (all features are time-domain for this aggregation)
                feature_value = FEATURE_FUNCTIONS[feature_name](channel_data)
                
                # Create Row for this feature
                channel_feature_row: Row = Row(
                    SubjectID=subject_id,
                    EpochID=epoch_id,
                    Group=group,
                    Electrode=channel_name,
                    WaveBand="all_bands", # this is a placeholder, not used for this feature
                    FeatureName=feature_name,
                    FeatureValue=float(feature_value),
                    table_type="per_channel_across_bands"
                )
                yield channel_feature_row

def process_epoch_ml(epoch_id: int, subject_id: str, epoch_data: np.ndarray, epoch_psd_data: np.ndarray, 
                    freqs: np.ndarray, freq_bands: Dict[str, List[float]], channel_names: List[str], 
                    selected_features: Dict[str, List[str]], group: Optional[str] = None) -> Iterator[Row]:
    """Process epoch in ML format using DenseVector - one row per epoch with all features in a vector"""
    
    # Check if we need to pre-calculate band powers
    needs_relative_power = 'relative_band_power' in selected_features.get('per_channel_per_band', [])
    
    # Pre-calculate all band powers if needed
    all_channel_band_powers = None
    if needs_relative_power:
        all_channel_band_powers = pre_calculate_all_band_powers(
            epoch_psd_data, freqs, freq_bands, channel_names
        )
    
    # Collect all feature values in order
    feature_values: List[float] = []
    
    # Process per channel per band features (if selected) - maintain consistent ordering
    per_channel_per_band_features = selected_features.get('per_channel_per_band', [])
    for channel_idx, channel_name in enumerate(channel_names):
        for band_name, (band_low, band_high) in freq_bands.items():
            # Process each selected feature
            for feature_name in per_channel_per_band_features:
                if feature_name == 'none':
                    continue
                
                # Calculate feature value using standalone function
                feature_value = calculate_per_channel_per_band_feature(
                    feature_name=feature_name,
                    channel_idx=channel_idx,
                    band_low=band_low,
                    band_high=band_high,
                    epoch_psd_data=epoch_psd_data,
                    freqs=freqs,
                    pre_calculated_powers=all_channel_band_powers,
                    channel_name=channel_name,
                    freq_bands=freq_bands
                )
                
                # Add to feature vector
                feature_values.append(float(feature_value))
    
    # Process per channel across all bands features (if selected)
    per_channel_across_bands_features = selected_features.get('per_channel_across_bands', [])
    for channel_idx, channel_name in enumerate(channel_names):
        # Get channel time data
        channel_data = epoch_data[channel_idx, :]
        
        # Process each selected feature
        for feature_name in per_channel_across_bands_features:
            if feature_name == 'none':
                continue
            
            # Calculate feature value (all features are time-domain for this aggregation)
            feature_value = FEATURE_FUNCTIONS[feature_name](channel_data)
            
            # Add to feature vector
            feature_values.append(float(feature_value))
    
    # Create DenseVector from all features
    features_vector = Vectors.dense(feature_values)
    
    # Create Row with DenseVector
    feature_row: Row = Row(
        SubjectID=subject_id,
        EpochID=epoch_id,
        Group=group,
        features=features_vector
    )
    yield feature_row
