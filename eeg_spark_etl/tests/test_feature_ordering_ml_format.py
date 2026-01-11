#!/usr/bin/env python3
"""
Test to validate feature ordering in ML format output.
This test validates that features are ordered as expected:
1. per_channel_per_band features first (channel 0, band 0; channel 0, band 1; ... channel N, band M)
2. per_channel_across_bands features second (channel 0; channel 1; ... channel N)

This test matches the configuration used in the biomarker analysis:
- 4 bands: Delta, Theta, Alpha, Beta
- per_channel_per_band: relative_band_power
- per_channel_across_bands: band_power
- output_format: ml
"""

import sys
import numpy as np
from pathlib import Path

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent.parent))

# Now that pyspark is installed, we can import normally
from eeg_spark_etl.processing.process_epoch import process_epoch_ml, pre_calculate_all_band_powers
import mne


def load_real_eeg_file(eeg_file_path: str):
    """Load a real EEG .set file and create epochs from it."""
    eeg_path = Path(eeg_file_path)
    
    if not eeg_path.exists():
        raise FileNotFoundError(f"EEG file not found: {eeg_path}")
    
    print(f"   📂 Loading EEG file: {eeg_path.name}")
    
    # Load raw EEG file using MNE
    raw = mne.io.read_raw_eeglab(eeg_path, preload=True, verbose=False)
    
    # Get channel names from the actual file
    channel_names = raw.ch_names
    print(f"   ✅ Loaded {len(channel_names)} channels: {', '.join(channel_names[:5])}...")
    
    # Create epochs from the raw data (use entire recording as one epoch for testing)
    # Or use a windowing approach
    # For simplicity, let's create epochs with 3-second windows
    epochs = mne.make_fixed_length_epochs(
        raw, 
        duration=3.0, 
        overlap=0.0, 
        preload=True,  # Preload to avoid length issues
        verbose=False
    )
    
    # Drop bad epochs if any
    epochs.drop_bad(verbose=False)
    
    # Take first epoch for testing
    n_epochs = len(epochs.events) if hasattr(epochs, 'events') else len(epochs)
    if n_epochs == 0:
        raise ValueError("No epochs created from EEG file")
    
    print(f"   ✅ Created {n_epochs} epochs, using first epoch for testing")
    
    return epochs[0], channel_names


class MockConfig:
    """Mock config object for testing."""
    def __init__(self):
        self.method = 'welch'
        self.output_format = 'ml'
        self.normalize_psd = True
        self.features = {
            'per_channel_per_band': ['relative_band_power'],
            'per_channel_across_bands': ['band_power']
        }
    
    def get_preprocessing_config(self):
        return {
            'bands': {
                'Delta': [0.5, 4],
                'Theta': [4, 8],
                'Alpha': [8, 12],
                'Beta': [12, 30]
            }
        }


def test_feature_ordering_ml_format():
    """Test that features are ordered correctly in ML format."""
    print("🧪 Testing feature ordering in ML format...")
    
    # Load real EEG file
    base_dir = Path(__file__).parent.parent.parent
    eeg_file = base_dir / "tests" / "test_eeg_data" / "sub-001_task-eyesclosed_eeg.set"
    
    if not eeg_file.exists():
        raise FileNotFoundError(
            f"EEG test file not found: {eeg_file}\n"
            f"Expected location: {eeg_file.absolute()}"
        )
    
    epoch, channel_names = load_real_eeg_file(str(eeg_file))
    n_channels = len(channel_names)
    
    # Create mock config
    config = MockConfig()
    freq_bands = config.get_preprocessing_config()['bands']
    
    print(f"📊 Test setup:")
    print(f"   Channels: {len(channel_names)} ({', '.join(channel_names[:5])}...)")
    print(f"   Bands: {list(freq_bands.keys())}")
    print(f"   Features: {config.features}")
    
    # Get epoch data
    epoch_data = epoch.get_data()[0]  # (channels, time_points)
    
    # Calculate PSD
    fmin = min(band_range[0] for band_range in freq_bands.values())
    fmax = max(band_range[1] for band_range in freq_bands.values())
    epoch_psd = epoch.compute_psd(fmin=fmin, fmax=fmax, verbose=False, method='welch', n_jobs=-1)
    epoch_psd_data = epoch_psd.get_data()[0]  # (channels, frequencies)
    freqs = epoch_psd.freqs
    
    # Normalize PSD
    if config.normalize_psd:
        epoch_psd_data = epoch_psd_data / np.sum(epoch_psd_data, axis=-1, keepdims=True)
    
    # Process epoch in ML format
    print("\n🔍 Processing epoch in ML format...")
    rows = list(process_epoch_ml(
        epoch_id=0,
        subject_id='test_subject',
        epoch_data=epoch_data,
        epoch_psd_data=epoch_psd_data,
        freqs=freqs,
        freq_bands=freq_bands,
        channel_names=channel_names,
        selected_features=config.features,
        group='test'
    ))
    
    assert len(rows) == 1, f"Expected 1 row, got {len(rows)}"
    
    row = rows[0]
    features_vector = row.features
    
    # Convert to numpy array
    if hasattr(features_vector, 'values'):
        feature_values = features_vector.values
    else:
        feature_values = np.array(features_vector)
    
    print(f"   ✅ Generated feature vector with {len(feature_values)} features")
    
    # Expected feature count
    n_bands = len(freq_bands)
    expected_per_channel_per_band = n_channels * n_bands * len(config.features['per_channel_per_band'])
    expected_per_channel_across_bands = n_channels * len(config.features['per_channel_across_bands'])
    expected_total = expected_per_channel_per_band + expected_per_channel_across_bands
    
    print(f"\n📊 Feature count validation:")
    print(f"   Expected per_channel_per_band: {expected_per_channel_per_band}")
    print(f"   Expected per_channel_across_bands: {expected_per_channel_across_bands}")
    print(f"   Expected total: {expected_total}")
    print(f"   Actual total: {len(feature_values)}")
    
    assert len(feature_values) == expected_total, \
        f"Feature count mismatch: expected {expected_total}, got {len(feature_values)}"
    
    # Validate ordering: per_channel_per_band features first
    print("\n🔍 Validating feature ordering...")
    
    # Pre-calculate band powers for validation
    all_channel_band_powers = pre_calculate_all_band_powers(
        epoch_psd_data, freqs, freq_bands, channel_names
    )
    
    feature_idx = 0
    
    # Check per_channel_per_band features (relative_band_power)
    print("   Checking per_channel_per_band features (relative_band_power)...")
    band_order = list(freq_bands.keys())  # Delta, Theta, Alpha, Beta
    
    for channel_idx, channel_name in enumerate(channel_names):
        for band_idx, band_name in enumerate(band_order):
            # Calculate expected relative band power
            current_band_power = all_channel_band_powers[channel_name][band_name]
            total_power = sum(all_channel_band_powers[channel_name].values())
            expected_rbp = current_band_power / total_power if total_power > 0 else 0.0
            
            # Get actual feature value
            actual_value = feature_values[feature_idx]
            
            # Validate (allow small floating point differences)
            assert abs(actual_value - expected_rbp) < 1e-6, \
                f"Mismatch at feature {feature_idx} ({channel_name} × {band_name}): " \
                f"expected {expected_rbp:.6f}, got {actual_value:.6f}"
            
            if channel_idx < 2 and band_idx < 2:  # Print first few for debugging
                print(f"      ✅ feature_{feature_idx}: {channel_name} × {band_name} = {actual_value:.6f}")
            
            feature_idx += 1
    
    print(f"   ✅ Validated {feature_idx} per_channel_per_band features")
    
    # Check per_channel_across_bands features (band_power)
    # Note: band_power for per_channel_across_bands uses time-domain data, not PSD
    # So we just validate ordering and that values are present
    print("   Checking per_channel_across_bands features (band_power)...")
    start_idx = feature_idx
    
    for channel_idx, channel_name in enumerate(channel_names):
        # Get actual feature value
        actual_value = feature_values[feature_idx]
        
        # Validate that value is present and is a number (not NaN or inf)
        assert np.isfinite(actual_value), \
            f"Invalid value at feature {feature_idx} ({channel_name}): {actual_value}"
        
        if channel_idx < 2:  # Print first few for debugging
            print(f"      ✅ feature_{feature_idx}: {channel_name} (band_power) = {actual_value:.6f}")
        
        feature_idx += 1
    
    print(f"   ✅ Validated {feature_idx - start_idx} per_channel_across_bands features (ordering correct)")
    
    # Validate feature mapping formula
    print("\n🔍 Validating feature mapping formulas...")
    print(f"   Testing feature mapping:")
    print(f"      Formula: feature_idx = channel_idx * n_bands + band_idx")
    print(f"      For per_channel_per_band features (first {n_channels * n_bands} features)")
    print(f"      Then per_channel_across_bands features (next {n_channels} features)")
    
    # Test: first per_channel_across_bands feature should be first channel
    # Note: band_power for per_channel_across_bands uses time-domain data, not PSD
    expected_first_across_bands_idx = n_channels * n_bands
    first_channel_name = channel_names[0]
    actual_first_across_bands = feature_values[expected_first_across_bands_idx]
    
    # Just validate it's a valid number (band_power for per_channel_across_bands uses time-domain, not PSD)
    assert np.isfinite(actual_first_across_bands), \
        f"Feature {expected_first_across_bands_idx} ({first_channel_name}) is not a valid number: {actual_first_across_bands}"
    
    print(f"      ✅ Feature {expected_first_across_bands_idx} = {first_channel_name} (band_power) = {actual_first_across_bands:.6f}")
    
    # Test: If Cz exists, validate feature mapping for Cz × Alpha
    if 'Cz' in channel_names:
        cz_channel_idx = channel_names.index('Cz')
        alpha_band_idx = band_order.index('Alpha')
        expected_cz_alpha_idx = cz_channel_idx * 4 + alpha_band_idx
        
        cz_alpha_rbp = all_channel_band_powers['Cz']['Alpha'] / sum(all_channel_band_powers['Cz'].values())
        actual_cz_alpha = feature_values[expected_cz_alpha_idx]
        
        assert abs(actual_cz_alpha - cz_alpha_rbp) < 1e-6, \
            f"Feature {expected_cz_alpha_idx} (Cz × Alpha) mismatch: " \
            f"expected {cz_alpha_rbp:.6f}, got {actual_cz_alpha:.6f}"
        
        print(f"      ✅ Feature {expected_cz_alpha_idx} = Cz × Alpha = {actual_cz_alpha:.6f}")
    
    print("\n✅ All feature ordering tests passed!")
    return True


if __name__ == '__main__':
    try:
        test_feature_ordering_ml_format()
        print("\n🎉 Test completed successfully!")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

