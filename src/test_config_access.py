#!/usr/bin/env python3
"""
Test script to demonstrate config accessibility in the PySpark container.
This script can be run independently to verify that the config file is properly
mounted and accessible within the container.
"""

import argparse
import yaml
import sys
import os


def load_config(config_path):
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"❌ Config file not found: {config_path}")
        return None
    except yaml.YAMLError as e:
        print(f"❌ Error parsing YAML: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description='Test Config Accessibility')
    parser.add_argument('--config', required=True, help='Path to config file')
    args = parser.parse_args()
    
    print("=" * 60)
    print("CONFIG ACCESSIBILITY TEST")
    print("=" * 60)
    
    # Check if config file exists
    if not os.path.exists(args.config):
        print(f"❌ Config file does not exist: {args.config}")
        print(f"📁 Current working directory: {os.getcwd()}")
        print(f"📁 Files in current directory: {os.listdir('.')}")
        sys.exit(1)
    
    print(f"✅ Config file exists: {args.config}")
    
    # Load config
    config = load_config(args.config)
    if config is None:
        sys.exit(1)
    
    # Print key config values
    print(f"📋 Project name: {config.get('project', {}).get('name', 'Unknown')}")
    print(f"🔧 Deployment method: {config.get('project', {}).get('deployment_method', 'Unknown')}")
    print(f"📁 Output directory: {config.get('project', {}).get('output_dir', 'Unknown')}")
    print(f"🧪 Experiment type: {config.get('project', {}).get('experiment_type', 'Unknown')}")
    
    # Print PySpark config
    pyspark_config = config.get('pyspark', {})
    print(f"\n⚡ PySpark Configuration:")
    print(f"   Master: {pyspark_config.get('master', 'Unknown')}")
    print(f"   Driver Memory: {pyspark_config.get('driver_memory', 'Unknown')}")
    print(f"   Executor Memory: {pyspark_config.get('executor_memory', 'Unknown')}")
    print(f"   Executor Cores: {pyspark_config.get('executor_cores', 'Unknown')}")
    
    # Print preprocessing config
    preprocessing_config = config.get('preprocessing', {})
    print(f"\n🔧 Preprocessing Configuration:")
    print(f"   Bands: {preprocessing_config.get('bands', [])}")
    print(f"   Artifact Removal: {preprocessing_config.get('artifact_removal', 'Unknown')}")
    
    print("=" * 60)
    print("✅ Config accessibility test completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main() 