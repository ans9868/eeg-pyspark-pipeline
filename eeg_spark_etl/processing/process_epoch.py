from typing import Any, Dict, Iterator

from pyspark.sql.types import Row

def process_epoch(epoch_id: int, subject_id: str, epoch: Any, config: Dict[str, Any] = None) -> Iterator[Row]:
    """
    Processes a single epoch and yields feature data matching the schema.
    
    Args:
        epoch_id: ID of the epoch being processed
        subject_id: ID of the subject
        epoch: MNE Epochs object containing the epoch data
        config: Configuration dictionary (passed from UDTF)
        
    Yields:
        Row objects that match the feature schema
    """
    # Validate config parameter
    if config is None:
        raise ValueError("No config provided to process_epoch - cannot proceed")
    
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

    # Process each channel and frequency band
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

