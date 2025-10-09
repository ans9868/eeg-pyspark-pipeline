#!/usr/bin/env python3
"""
Test script for relative band power feature implementation.
Tests the calculate_per_channel_per_band_feature function with both absolute and relative band power.
"""

import sys
import numpy as np
from pathlib import Path

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent.parent))

from eeg_spark_etl.processing.process_epoch import (
    calculate_per_channel_per_band_feature,
    pre_calculate_all_band_powers,
    get_band_name_from_freq_range
)
from eeg_spark_etl.utils.feature_extraction_helper import FEATURE_FUNCTIONS


def test_relative_band_power_calculation():
    """Test relative band power calculation against manual calculation."""
    print("🧪 Testing relative band power calculation...")
    
    # Create synthetic test data
    np.random.seed(42)  # For reproducible results
    
    # Test parameters
    n_channels = 2
    n_freqs = 100
    channel_names = ['Fp1', 'Fp2']
    
    # Create synthetic PSD data
    epoch_psd_data = np.random.rand(n_channels, n_freqs) * 10  # Random PSD values
    freqs = np.linspace(1, 50, n_freqs)  # 1-50 Hz frequency range
    
    # Define frequency bands
    freq_bands = {
        'Delta': [1, 4],
        'Theta': [4, 8], 
        'Alpha': [8, 12],
        'Beta': [12, 30]
    }
    
    print(f"📊 Test setup:")
    print(f"   Channels: {channel_names}")
    print(f"   Frequency bands: {list(freq_bands.keys())}")
    print(f"   PSD data shape: {epoch_psd_data.shape}")
    
    # Test 1: Manual calculation of band powers
    print("\n🔍 Test 1: Manual band power calculation...")
    manual_band_powers = {}
    
    for channel_idx, channel_name in enumerate(channel_names):
        manual_band_powers[channel_name] = {}
        for band_name, (band_low, band_high) in freq_bands.items():
            band_mask = (freqs >= band_low) & (freqs < band_high)
            psd_band = epoch_psd_data[channel_idx, band_mask]
            manual_power = FEATURE_FUNCTIONS['band_power'](psd_band)
            manual_band_powers[channel_name][band_name] = manual_power
            print(f"   {channel_name} {band_name}: {manual_power:.6f}")
    
    # Test 2: Pre-calculate all band powers using our function
    print("\n🔍 Test 2: Pre-calculated band powers...")
    pre_calculated_powers = pre_calculate_all_band_powers(
        epoch_psd_data, freqs, freq_bands, channel_names
    )
    
    # Verify pre-calculated powers match manual calculation
    for channel_name in channel_names:
        for band_name in freq_bands.keys():
            manual_power = manual_band_powers[channel_name][band_name]
            pre_calc_power = pre_calculated_powers[channel_name][band_name]
            assert abs(manual_power - pre_calc_power) < 1e-10, f"Power mismatch for {channel_name} {band_name}"
            print(f"   ✅ {channel_name} {band_name}: {pre_calc_power:.6f}")
    
    # Test 3: Test band_power feature calculation
    print("\n🔍 Test 3: Testing band_power feature calculation...")
    for channel_idx, channel_name in enumerate(channel_names):
        for band_name, (band_low, band_high) in freq_bands.items():
            # Test with pre-calculated powers
            feature_value_precalc = calculate_per_channel_per_band_feature(
                feature_name='band_power',
                channel_idx=channel_idx,
                band_low=band_low,
                band_high=band_high,
                epoch_psd_data=epoch_psd_data,
                freqs=freqs,
                pre_calculated_powers=pre_calculated_powers,
                channel_name=channel_name,
                freq_bands=freq_bands
            )
            
            # Test without pre-calculated powers (on-the-fly calculation)
            feature_value_onthefly = calculate_per_channel_per_band_feature(
                feature_name='band_power',
                channel_idx=channel_idx,
                band_low=band_low,
                band_high=band_high,
                epoch_psd_data=epoch_psd_data,
                freqs=freqs,
                pre_calculated_powers=None,
                channel_name=None,
                freq_bands=None
            )
            
            manual_power = manual_band_powers[channel_name][band_name]
            
            # Verify all three methods give the same result
            assert abs(feature_value_precalc - manual_power) < 1e-10, f"Pre-calc mismatch for {channel_name} {band_name}"
            assert abs(feature_value_onthefly - manual_power) < 1e-10, f"On-the-fly mismatch for {channel_name} {band_name}"
            assert abs(feature_value_precalc - feature_value_onthefly) < 1e-10, f"Method mismatch for {channel_name} {band_name}"
            
            print(f"   ✅ {channel_name} {band_name}: {feature_value_precalc:.6f}")
    
    # Test 4: Test relative_band_power calculation
    print("\n🔍 Test 4: Testing relative_band_power calculation...")
    for channel_idx, channel_name in enumerate(channel_names):
        for band_name, (band_low, band_high) in freq_bands.items():
            # Calculate using our function
            relative_power = calculate_per_channel_per_band_feature(
                feature_name='relative_band_power',
                channel_idx=channel_idx,
                band_low=band_low,
                band_high=band_high,
                epoch_psd_data=epoch_psd_data,
                freqs=freqs,
                pre_calculated_powers=pre_calculated_powers,
                channel_name=channel_name,
                freq_bands=freq_bands
            )
            
            # Manual calculation
            current_band_power = manual_band_powers[channel_name][band_name]
            total_power = sum(manual_band_powers[channel_name].values())
            manual_relative_power = current_band_power / total_power
            
            # Verify they match
            assert abs(relative_power - manual_relative_power) < 1e-10, f"Relative power mismatch for {channel_name} {band_name}"
            
            print(f"   ✅ {channel_name} {band_name}: {relative_power:.6f} (manual: {manual_relative_power:.6f})")
    
    # Test 5: Verify relative powers sum to 1.0 for each channel
    print("\n🔍 Test 5: Verifying relative powers sum to 1.0...")
    for channel_name in channel_names:
        total_relative_power = 0.0
        for band_name in freq_bands.keys():
            band_low, band_high = freq_bands[band_name]
            relative_power = calculate_per_channel_per_band_feature(
                feature_name='relative_band_power',
                channel_idx=channel_names.index(channel_name),
                band_low=band_low,
                band_high=band_high,
                epoch_psd_data=epoch_psd_data,
                freqs=freqs,
                pre_calculated_powers=pre_calculated_powers,
                channel_name=channel_name,
                freq_bands=freq_bands
            )
            total_relative_power += relative_power
        
        assert abs(total_relative_power - 1.0) < 1e-10, f"Relative powers don't sum to 1.0 for {channel_name}: {total_relative_power}"
        print(f"   ✅ {channel_name}: Total relative power = {total_relative_power:.10f}")
    
    # Test 6: Test error handling
    print("\n🔍 Test 6: Testing error handling...")
    
    # Test invalid feature name
    try:
        calculate_per_channel_per_band_feature(
            feature_name='invalid_feature',
            channel_idx=0,
            band_low=1.0,
            band_high=4.0,
            epoch_psd_data=epoch_psd_data,
            freqs=freqs,
            pre_calculated_powers=None,
            channel_name=None,
            freq_bands=None
        )
        assert False, "Should have raised ValueError for invalid feature name"
    except ValueError as e:
        print(f"   ✅ Correctly caught invalid feature name: {e}")
    
    # Test relative_band_power without required parameters
    try:
        calculate_per_channel_per_band_feature(
            feature_name='relative_band_power',
            channel_idx=0,
            band_low=1.0,
            band_high=4.0,
            epoch_psd_data=epoch_psd_data,
            freqs=freqs,
            pre_calculated_powers=None,  # Missing required parameter
            channel_name=None,
            freq_bands=None
        )
        assert False, "Should have raised ValueError for missing pre_calculated_powers"
    except ValueError as e:
        print(f"   ✅ Correctly caught missing pre_calculated_powers: {e}")
    
    print("\n🎉 All tests passed! Relative band power implementation is working correctly.")


def test_band_name_lookup():
    """Test the band name lookup function."""
    print("\n🧪 Testing band name lookup function...")
    
    freq_bands = {
        'Delta': [1, 4],
        'Theta': [4, 8], 
        'Alpha': [8, 12],
        'Beta': [12, 30]
    }
    
    # Test valid lookups
    assert get_band_name_from_freq_range(1, 4, freq_bands) == 'Delta'
    assert get_band_name_from_freq_range(4, 8, freq_bands) == 'Theta'
    assert get_band_name_from_freq_range(8, 12, freq_bands) == 'Alpha'
    assert get_band_name_from_freq_range(12, 30, freq_bands) == 'Beta'
    
    print("   ✅ Valid band name lookups work correctly")
    
    # Test invalid lookup
    try:
        get_band_name_from_freq_range(50, 60, freq_bands)
        assert False, "Should have raised ValueError for invalid frequency range"
    except ValueError as e:
        print(f"   ✅ Correctly caught invalid frequency range: {e}")


if __name__ == "__main__":
    print("🚀 Starting relative band power tests...")
    test_relative_band_power_calculation()
    test_band_name_lookup()
    print("\n✅ All tests completed successfully!")
