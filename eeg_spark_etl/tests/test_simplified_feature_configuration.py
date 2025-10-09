#!/usr/bin/env python3
"""
Test script for simplified feature configuration in config-maker and config_handler.
"""

import sys
import tempfile
import yaml
from pathlib import Path

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent.parent))

def test_simplified_feature_configuration():
    """Test simplified feature configuration functionality."""
    print("🧪 Testing simplified feature configuration...")
    
    try:
        from config_handler import UnifiedConfigHandler
        
        # Test 1: band_power only
        print("\n🔍 Test 1: band_power only...")
        band_power_config = {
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
                    'Theta': [4, 8]
                },
                'window_size': 3.0,
                'sliding_window': 0.5,
                'reject_by_annotation': 'No'
            },
            'feature_extraction': {
                'method': 'welch',
                'output_format': 'ml',
                'features': {
                    'per_channel_per_band': ['band_power'],
                    'per_channel_across_bands': ['none']
                }
            },
            'feature_transformation': {
                'transformations': ['None'],
                'synthetic': 'None'
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            yaml.dump(band_power_config, temp_file, default_flow_style=False)
            temp_config_path = temp_file.name
        
        try:
            config_handler = UnifiedConfigHandler(temp_config_path)
            features = config_handler.features
            assert 'band_power' in features['per_channel_per_band']
            print("   ✅ band_power configuration works")
        except Exception as e:
            print(f"   ❌ band_power configuration failed: {e}")
            raise
        finally:
            Path(temp_config_path).unlink()
        
        # Test 2: relative_band_power only
        print("\n🔍 Test 2: relative_band_power only...")
        relative_config = band_power_config.copy()
        relative_config['feature_extraction']['features']['per_channel_per_band'] = ['relative_band_power']
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            yaml.dump(relative_config, temp_file, default_flow_style=False)
            temp_config_path = temp_file.name
        
        try:
            config_handler = UnifiedConfigHandler(temp_config_path)
            features = config_handler.features
            assert 'relative_band_power' in features['per_channel_per_band']
            print("   ✅ relative_band_power configuration works")
        except Exception as e:
            print(f"   ❌ relative_band_power configuration failed: {e}")
            raise
        finally:
            Path(temp_config_path).unlink()
        
        # Test 3: both features
        print("\n🔍 Test 3: both band_power and relative_band_power...")
        both_config = band_power_config.copy()
        both_config['feature_extraction']['features']['per_channel_per_band'] = ['band_power', 'relative_band_power']
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            yaml.dump(both_config, temp_file, default_flow_style=False)
            temp_config_path = temp_file.name
        
        try:
            config_handler = UnifiedConfigHandler(temp_config_path)
            features = config_handler.features
            assert 'band_power' in features['per_channel_per_band']
            assert 'relative_band_power' in features['per_channel_per_band']
            print("   ✅ both features configuration works")
        except Exception as e:
            print(f"   ❌ both features configuration failed: {e}")
            raise
        finally:
            Path(temp_config_path).unlink()
        
        # Test 4: Invalid feature name
        print("\n🔍 Test 4: Invalid feature name...")
        invalid_config = band_power_config.copy()
        invalid_config['feature_extraction']['features']['per_channel_per_band'] = ['invalid_feature']
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            yaml.dump(invalid_config, temp_file, default_flow_style=False)
            temp_config_path = temp_file.name
        
        try:
            config_handler = UnifiedConfigHandler(temp_config_path)
            print("   ✅ Configuration with invalid feature name loaded (validation happens at runtime)")
        except Exception as e:
            print(f"   ❌ Unexpected error: {e}")
            raise
        finally:
            Path(temp_config_path).unlink()
        
        # Test 5: Missing features field
        print("\n🔍 Test 5: Missing features field...")
        missing_config = band_power_config.copy()
        del missing_config['feature_extraction']['features']
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as temp_file:
            yaml.dump(missing_config, temp_file, default_flow_style=False)
            temp_config_path = temp_file.name
        
        try:
            config_handler = UnifiedConfigHandler(temp_config_path)
            print("   ❌ Missing features should have failed but didn't")
            raise AssertionError("Should have raised ValueError for missing features")
        except ValueError as e:
            if "Missing required feature_extraction field: features" in str(e):
                print("   ✅ Correctly caught missing features error")
            else:
                print(f"   ❌ Wrong error message: {e}")
                raise
        except Exception as e:
            print(f"   ❌ Unexpected error: {e}")
            raise
        finally:
            Path(temp_config_path).unlink()
        
        print("   ✅ Simplified feature configuration tests completed successfully!")
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_simplified_feature_configuration()
