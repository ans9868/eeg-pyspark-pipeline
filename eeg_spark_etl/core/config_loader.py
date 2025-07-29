import yaml
from typing import Any, Dict, Union, cast


def load_config(path: str, verbose: bool = True) -> Dict[str, Any]:
    if verbose:
        print(f"🔧 Loading configuration from: {path}")
    
    with open(path, "r") as f:
        config = cast(Dict[str, Any], yaml.safe_load(f))
    
    if verbose:
        print("📋 Configuration loaded successfully!")
        print(f"   Project: {config.get('project', {}).get('name', 'N/A')}")
        print(f"   Experiment Type: {config.get('project', {}).get('experiment_type', 'N/A')}")
        print(f"   Artifact Removal: {config.get('project', {}).get('artifact_removal', 'N/A')}")
        print(f"   Output Directory: {config.get('project', {}).get('output_dir', 'N/A')}")
        
        # Print data input info
        if 'data_input' in config and 'groups' in config['data_input']:
            groups = config['data_input']['groups']
            print(f"   Data Groups: {len(groups)} groups found")
            for group_name, files in groups.items():
                if isinstance(files, list):
                    print(f"     - {group_name}: {len(files)} files")
                else:
                    print(f"     - {group_name}: {files}")
        
        # Print preprocessing info
        if 'preprocessing' in config:
            preproc = config['preprocessing']
            print(f"   Preprocessing Bands: {len(preproc.get('bands', {}))} bands")
            print(f"   Window Size: {preproc.get('window_size', 'N/A')}")
            print(f"   Sliding Window: {preproc.get('sliding_window', 'N/A')}")
        
        # Print feature extraction info
        if 'feature_extraction' in config:
            fe = config['feature_extraction']
            print(f"   Feature Extraction Method: {fe.get('method', 'N/A')}")
            print(f"   Features to Extract: {len(fe.get('features', []))} types")
        
        # Print PySpark config
        if 'pyspark' in config:
            spark_cfg = config['pyspark']
            print(f"   PySpark Master: {spark_cfg.get('master', 'N/A')}")
            print(f"   Driver Memory: {spark_cfg.get('driver_memory', 'N/A')}g")
            print(f"   Executor Memory: {spark_cfg.get('executor_memory', 'N/A')}g")
            print(f"   Executor Cores: {spark_cfg.get('executor_cores', 'N/A')}")
        
        print("✅ Configuration loading complete!\n")
    
    return config
