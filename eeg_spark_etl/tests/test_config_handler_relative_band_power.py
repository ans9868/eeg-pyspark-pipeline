#!/usr/bin/env python3
"""
Test script for config_handler relative band power validation.
"""

import sys
import tempfile
import yaml
from pathlib import Path

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent.parent))

def test_relative_band_power_validation():
    """Test relative band power validation in config_handler."""
    print("🧪 Testing relative band power validation in config_handler...")
    
    try:
        from config_handler import UnifiedConfigHandler
        
        # Test 1: Valid configuration with 2+ bands and relative_band_power
        print("\n🔍 Test 1: Valid configuration with 2+ bands...")
        valid_config = {
            'project': {
                'name': 'test_project',
                'experiment_type': 'ML Classification',
                'deployment_method': 'Docker',
                'random_seed': 42
            },
            'data_input': {
                'groups': {
                    'control': ['/path/to/sub-001/eeg/data.set']
                }
            },
            'preprocessing': {
                'bands': {
                    'Delta': [1, 4],
                    'Theta': [4, 8],
                    'Alpha': [8, 12]
                },
                'window_size': 3.0,
                'sliding_window': 0.5,
                'reject_by_annotation': 'No'
            },
            'feature_extraction': {
                'method': 'welch',
                'output_format': 'ml',
                'features': {
                    'per_channel_per_band': ['relative_band_power'],
                    'per_channel_across_bands': ['none']
                }
            },
            'feature_transformation': {
                'transformations': ['None'],
                'synthetic': 'None'
            }
        }
        
        # Create temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            yaml.dump(valid_config, temp_file, default_flow_style=False)
            temp_config_path = temp_file.name
        
        try:
            config_handler = UnifiedConfigHandler(temp_config_path)
            print("   ✅ Valid configuration with 2+ bands passed validation")
        except Exception as e:
            print(f"   ❌ Valid configuration failed: {e}")
            raise
        finally:
            # Clean up temp file
            Path(temp_config_path).unlink()
        
        # Test 2: Invalid configuration with only 1 band
        print("\n🔍 Test 2: Invalid configuration with only 1 band...")
        invalid_config = valid_config.copy()
        invalid_config['preprocessing']['bands'] = {'Delta': [1, 4]}  # Only 1 band
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            yaml.dump(invalid_config, temp_file, default_flow_style=False)
            temp_config_path = temp_file.name
        
        try:
            config_handler = UnifiedConfigHandler(temp_config_path)
            print("   ❌ Invalid configuration should have failed but didn't")
            raise AssertionError("Should have raised ValueError for insufficient bands")
        except ValueError as e:
            if "relative_band_power requires 2+ frequency bands" in str(e):
                print("   ✅ Correctly caught insufficient bands error")
            else:
                print(f"   ❌ Wrong error message: {e}")
                raise
        except Exception as e:
            print(f"   ❌ Unexpected error: {e}")
            raise
        finally:
            # Clean up temp file
            Path(temp_config_path).unlink()
        
        # Test 3: Valid configuration without relative_band_power (should pass)
        print("\n🔍 Test 3: Valid configuration without relative_band_power...")
        no_relative_config = valid_config.copy()
        no_relative_config['preprocessing']['bands'] = {'Delta': [1, 4]}  # Only 1 band
        no_relative_config['feature_extraction']['features']['per_channel_per_band'] = ['band_power']  # No relative_band_power
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            yaml.dump(no_relative_config, temp_file, default_flow_style=False)
            temp_config_path = temp_file.name
        
        try:
            config_handler = UnifiedConfigHandler(temp_config_path)
            print("   ✅ Configuration without relative_band_power passed validation")
        except Exception as e:
            print(f"   ❌ Configuration without relative_band_power failed: {e}")
            raise
        finally:
            # Clean up temp file
            Path(temp_config_path).unlink()
        
        # Test 4: Invalid band structure with relative_band_power
        print("\n🔍 Test 4: Invalid band structure with relative_band_power...")
        invalid_band_config = valid_config.copy()
        invalid_band_config['preprocessing']['bands'] = {
            'Delta': [1, 4],
            'Invalid': [5, 3]  # Invalid: low > high
        }
        # Make sure relative_band_power is still selected
        invalid_band_config['feature_extraction']['features']['per_channel_per_band'] = ['relative_band_power']
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            yaml.dump(invalid_band_config, temp_file, default_flow_style=False)
            temp_config_path = temp_file.name
        
        try:
            config_handler = UnifiedConfigHandler(temp_config_path)
            print("   ❌ Invalid band structure should have failed but didn't")
            raise AssertionError("Should have raised ValueError for invalid band structure")
        except ValueError as e:
            if "low (5) must be less than high (3)" in str(e):
                print("   ✅ Correctly caught invalid band structure error")
            else:
                print(f"   ❌ Wrong error message: {e}")
                raise
        except Exception as e:
            print(f"   ❌ Unexpected error: {e}")
            raise
        finally:
            # Clean up temp file
            Path(temp_config_path).unlink()
        
        print("\n🎉 All config_handler validation tests passed!")
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_relative_band_power_validation()
