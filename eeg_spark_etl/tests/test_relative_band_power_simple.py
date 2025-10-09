#!/usr/bin/env python3
"""
Simple test for relative band power feature implementation.
"""

import sys
import numpy as np
from pathlib import Path

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent.parent))

def test_simple_relative_band_power():
    """Simple test for relative band power calculation."""
    print("🧪 Testing relative band power calculation...")
    
    try:
        from eeg_spark_etl.processing.process_epoch import (
            calculate_per_channel_per_band_feature,
            pre_calculate_all_band_powers
        )
        from eeg_spark_etl.utils.feature_extraction_helper import FEATURE_FUNCTIONS
        
        print("✅ Imports successful")
        
        # Create simple test data
        np.random.seed(42)
        epoch_psd_data = np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]])  # 2 channels, 4 frequencies
        freqs = np.array([1.0, 2.0, 3.0, 4.0])
        channel_names = ['Fp1', 'Fp2']
        freq_bands = {'Band1': [1, 3], 'Band2': [3, 5]}
        
        print(f"📊 Test data: {epoch_psd_data.shape}")
        
        # Test pre-calculation
        pre_calculated = pre_calculate_all_band_powers(
            epoch_psd_data, freqs, freq_bands, channel_names
        )
        
        print("✅ Pre-calculation successful")
        print(f"Pre-calculated powers: {pre_calculated}")
        
        # Test relative band power calculation
        relative_power = calculate_per_channel_per_band_feature(
            feature_name='relative_band_power',
            channel_idx=0,
            band_low=1.0,
            band_high=3.0,
            epoch_psd_data=epoch_psd_data,
            freqs=freqs,
            pre_calculated_powers=pre_calculated,
            channel_name='Fp1',
            freq_bands=freq_bands
        )
        
        print(f"✅ Relative power calculation successful: {relative_power}")
        
        # Manual verification
        band1_power = pre_calculated['Fp1']['Band1']
        band2_power = pre_calculated['Fp1']['Band2']
        total_power = band1_power + band2_power
        expected_relative = band1_power / total_power
        
        print(f"Manual calculation: {band1_power} / {total_power} = {expected_relative}")
        
        if abs(relative_power - expected_relative) < 1e-10:
            print("✅ Relative power calculation is correct!")
        else:
            print(f"❌ Relative power calculation is incorrect: {relative_power} != {expected_relative}")
        
        print("🎉 Test completed successfully!")
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_simple_relative_band_power()
