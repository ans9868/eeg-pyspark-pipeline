import yaml
from typing import Any, Dict, Union, cast, List, Optional
from pathlib import Path
import re

class ConfigManager:
    """
    Centralized config management for the EEG pipeline.
    """
    
    def __init__(self, config_path: str, spark_session=None):
        self.config_path = config_path
        self.raw_config = self._load_config()
        self._validate_config()
        
        # Config is passed directly via closure in UDTF factory functions
    
    def _load_config(self) -> Dict[str, Any]:
        """Load config from YAML file"""
        print(f"🔧 Loading configuration from: {self.config_path}")
        
        with open(self.config_path, "r") as f:
            config = cast(Dict[str, Any], yaml.safe_load(f))
        
        print("📋 Configuration loaded successfully!")
        return config
    
    def _validate_project_config(self):
        """Validate project configuration"""
        project_config = self.raw_config.get('project', {})
        
        required_project_fields = ['name', 'output_dir']
        for field in required_project_fields:
            if field not in project_config:
                raise ValueError(f"Missing required project field: {field}")
            if not project_config[field]:
                raise ValueError(f"Project field '{field}' is empty")
    
    def _validate_data_input_config(self):
        """Validate data input configuration"""
        data_input_config = self.raw_config.get('data_input', {})
        
        # Check groups
        if 'groups' not in data_input_config:
            raise ValueError("Missing 'groups' in data_input section")
        
        groups = data_input_config['groups']
        if not groups:
            raise ValueError("Data input 'groups' section is empty")
        
        # Check each group has files
        for group_name, file_paths in groups.items():
            if not file_paths:
                raise ValueError(f"Group '{group_name}' has no file paths")
            if not isinstance(file_paths, list):
                raise ValueError(f"Group '{group_name}' file_paths must be a list")
            if len(file_paths) == 0:
                raise ValueError(f"Group '{group_name}' has empty file paths list")
    
    def _validate_preprocessing_config(self):
        """Validate preprocessing configuration"""
        preprocessing_config = self.raw_config.get('preprocessing', {})
        
        # Check required preprocessing fields
        required_preprocessing_fields = ['window_size', 'sliding_window', 'reject_by_annotation']
        for field in required_preprocessing_fields:
            if field not in preprocessing_config:
                raise ValueError(f"Missing required preprocessing field: {field}")
            if preprocessing_config[field] is None:
                raise ValueError(f"Preprocessing field '{field}' is None")
        
        # Check bands if present
        if 'bands' in preprocessing_config:
            bands = preprocessing_config['bands']
            if not bands:
                raise ValueError("Preprocessing 'bands' section is empty")
        
        # Validate downsampling if present
        if 'downsampling' in preprocessing_config:
            downsampling = preprocessing_config['downsampling']
            if downsampling is not None and not isinstance(downsampling, (int, float)):
                raise ValueError("Downsampling must be a number or None")
            if downsampling is not None and downsampling <= 0:
                raise ValueError("Downsampling rate must be positive")
        
        # Validate normalize_psd if present
        if 'normalize_psd' in preprocessing_config:
            normalize_psd = preprocessing_config['normalize_psd']
            if normalize_psd not in ['Yes', 'No']:
                raise ValueError("normalize_psd must be 'Yes' or 'No'")
    
    def _validate_feature_extraction_config(self):
        """Validate feature extraction configuration"""
        feature_extraction_config = self.raw_config.get('feature_extraction', {})
        
        # Check required feature extraction fields
        required_feature_extraction_fields = ['method', 'features', 'output_format']
        for field in required_feature_extraction_fields:
            if field not in feature_extraction_config:
                raise ValueError(f"Missing required feature_extraction field: {field}")
            if feature_extraction_config[field] is None:
                raise ValueError(f"Feature extraction field '{field}' is None")
        
        # Validate method
        method = feature_extraction_config['method']
        valid_methods = ['welch', 'multitaper']
        if method not in valid_methods:
            raise ValueError(f"Feature extraction method must be one of: {valid_methods}")
        
        # Validate output_format
        output_format = feature_extraction_config['output_format']
        valid_formats = ['ml', 'analysis']
        if output_format not in valid_formats:
            raise ValueError(f"Output format must be one of: {valid_formats}")
        
        # Validate features structure
        features = feature_extraction_config['features']
        if not isinstance(features, dict):
            raise ValueError("Features must be a dictionary")
        
        # Check for required feature types
        required_feature_types = ['per_channel_across_bands', 'per_channel_per_band']
        for feature_type in required_feature_types:
            if feature_type not in features:
                raise ValueError(f"Missing required feature type: {feature_type}")
            if not isinstance(features[feature_type], list):
                raise ValueError(f"Feature type {feature_type} must be a list")
        
        # Validate show_intermediate_results and show_intermediate_counts
        for field in ['show_intermediate_results', 'show_intermediate_counts']:
            if field in feature_extraction_config:
                value = feature_extraction_config[field]
                if value not in ['Yes', 'No']:
                    raise ValueError(f"{field} must be 'Yes' or 'No'")
    
    def _validate_feature_transformation_config(self):
        """Validate feature transformation configuration"""
        feature_transformation_config = self.raw_config.get('feature_transformation', {})
        
        # Check required feature transformation fields
        required_feature_transformation_fields = ['transformations', 'synthetic']
        for field in required_feature_transformation_fields:
            if field not in feature_transformation_config:
                raise ValueError(f"Missing required feature_transformation field: {field}")
            if feature_transformation_config[field] is None:
                raise ValueError(f"Feature transformation field '{field}' is None")
        
        # Validate transformations
        transformations = feature_transformation_config['transformations']
        if not self.validate_transformation(transformations):
            raise ValueError(f"Unsupported transformation: {transformations}")
        
        # Validate synthetic
        synthetic = feature_transformation_config['synthetic']
        valid_synthetic_options = ['None']  # Add more as they become available
        if synthetic not in valid_synthetic_options:
            raise ValueError(f"Synthetic option must be one of: {valid_synthetic_options}")
    
    def _validate_data_leakage_prevention_config(self):
        """Validate data leakage prevention configuration"""
        data_leakage_config = self.raw_config.get('data_leakage_prevention', {})
        
        if not data_leakage_config:
            return  # Optional section
        
        # Check required field
        if 'strategy' not in data_leakage_config:
            raise ValueError("Missing required data_leakage_prevention field: strategy")
        
        strategy = data_leakage_config['strategy']
        valid_strategies = [
            "1 test/1 train split with transforms applied to training set only (faster, single split)",
            "LOSO (Leave-One-Subject-Out) - systematic cross-validation (recommended for small datasets)",
            "Transform all data together (no split - fastest, and potential data leakage)"
        ]
        
        if strategy not in valid_strategies:
            raise ValueError(f"Data leakage prevention strategy must be one of: {valid_strategies}")
        
        # Validate additional fields based on strategy
        if "LOSO (Leave-One-Subject-Out)" in strategy:
            if 'use_loso' not in data_leakage_config:
                raise ValueError("Missing use_loso flag for LOSO strategy")
            
            if 'loso_subjects_per_group' not in data_leakage_config:
                raise ValueError("Missing loso_subjects_per_group for LOSO strategy")
            
            if 'loso_folds' not in data_leakage_config:
                raise ValueError("Missing loso_folds for LOSO strategy")
            
            if 'loso_metadata' not in data_leakage_config:
                raise ValueError("Missing loso_metadata for LOSO strategy")
            
            # Validate LOSO-specific fields
            if not isinstance(data_leakage_config['use_loso'], bool):
                raise ValueError("use_loso must be a boolean")
            
            if not isinstance(data_leakage_config['loso_subjects_per_group'], int):
                raise ValueError("loso_subjects_per_group must be an integer")
            
            if not isinstance(data_leakage_config['loso_folds'], list):
                raise ValueError("loso_folds must be a list")
            
            if not isinstance(data_leakage_config['loso_metadata'], dict):
                raise ValueError("loso_metadata must be a dictionary")
            
            # Validate individual_loso field if present
            if 'individual_loso' in data_leakage_config:
                if not isinstance(data_leakage_config['individual_loso'], bool):
                    raise ValueError("individual_loso must be a boolean")
        
        elif "1 test/1 train split" in strategy:
            if 'single_split_method' not in data_leakage_config:
                raise ValueError("Missing single_split_method for 1 test/1 train split strategy")
            
            single_split_method = data_leakage_config['single_split_method']
            valid_methods = [
                "Manually select test subjects and provide full paths",
                "Automatically split subjects (e.g., 5 test subjects)"
            ]
            
            if single_split_method not in valid_methods:
                raise ValueError(f"Single split method must be one of: {valid_methods}")
            
            # Validate additional fields based on method
            if "Manually select" in single_split_method:
                required_fields = ['test_subjects_count', 'test_subjects_paths']
                for field in required_fields:
                    if field not in data_leakage_config:
                        raise ValueError(f"Missing required field for manual selection: {field}")
            
            elif "Automatically split" in single_split_method:
                if 'test_subjects_count' not in data_leakage_config:
                    raise ValueError("Missing test_subjects_count for automatic split")
    
    def _validate_pyspark_config(self):
        """Validate PySpark configuration"""
        pyspark_config = self.raw_config.get('pyspark', {})
        
        # Check required PySpark fields
        required_pyspark_fields = ['master', 'driver_memory', 'executor_memory', 'executor_cores', 'shuffle_partitions']
        for field in required_pyspark_fields:
            if field not in pyspark_config:
                raise ValueError(f"Missing required PySpark field: {field}")
            if pyspark_config[field] is None:
                raise ValueError(f"PySpark field '{field}' is None")
    
    def _validate_config(self, required_sections: List[str] = ['project', 'data_input', 'preprocessing']):
        """Validate required config sections and their contents"""
        
        # Check if sections exist
        for section in required_sections:
            if section not in self.raw_config:
                raise ValueError(f"Missing required config section: {section}")
        
        # Check if sections are empty
        for section in required_sections:
            if not self.raw_config[section]:
                raise ValueError(f"Config section '{section}' is empty")
        
        # Validate specific section contents
        if 'project' in self.raw_config: self._validate_project_config()
        if 'data_input' in self.raw_config: self._validate_data_input_config()
        if 'preprocessing' in self.raw_config: self._validate_preprocessing_config()
        if 'feature_extraction' in self.raw_config: self._validate_feature_extraction_config()
        if 'feature_transformation' in self.raw_config: self._validate_feature_transformation_config()
        if 'data_leakage_prevention' in self.raw_config: self._validate_data_leakage_prevention_config()
        
        # Validate PySpark config if present
        if 'pyspark' in self.raw_config: self._validate_pyspark_config()
    
    # ========================================
    # TRANSFORMATION PARSING METHODS
    # ========================================
    def parse_transformation_string(self, transformation_str: str) -> Dict[str, Any]:
        """
        Parse transformation string into parameters.
        
        Args:
            transformation_str: String describing the transformation
            
        Returns:
            Dictionary of transformation parameters
        """
        params = {}
        
        if transformation_str == 'None':
            params['enabled'] = False
            return params
        
        params['enabled'] = True
        
        # Parse PCA parameters
        if 'PCA' in transformation_str:
            params['pca'] = {}
            if 'retain 95% variance' in transformation_str:
                params['pca']['variance'] = 0.95
            elif 'manual count' in transformation_str:
                params['pca']['manual_count'] = True
                
        # Parse MinMax scaler parameters
        if 'MinMax scaler' in transformation_str:
            params['minmax'] = {}
            # Default range is [-1, 1]
            params['minmax']['range'] = [-1.0, 1.0]
            
            # Parse custom range if specified
            if 'range' in transformation_str:
                # Extract range from string like "MinMax scaler (range: [0, 1])"
                range_match = re.search(r'range:\s*\[([\d.-]+),\s*([\d.-]+)\]', transformation_str)
                if range_match:
                    min_val = float(range_match.group(1))
                    max_val = float(range_match.group(2))
                    params['minmax']['range'] = [min_val, max_val]
            
        # Parse Z-score parameters
        if 'Z-score standardization' in transformation_str:
            params['zscore'] = {}
            params['zscore']['with_mean'] = True
            params['zscore']['with_std'] = True
            
        # Parse Dummy transformation
        if 'Dummy (+1)' in transformation_str:
            params['dummy'] = {}
            params['dummy']['offset'] = 1.0
            
        return params
    
    def validate_transformation(self, transformations) -> bool:
        """
        Validate that the transformation(s) are supported.
        
        Args:
            transformations: String or list of strings describing the transformation(s)
            
        Returns:
            True if all transformations are supported
        """
        supported_transformations = [
            'None',
            'Dummy (+1)',
            'MinMax scaler',
            'Z-score standardization',
            'Standard scaler',
            'Robust scaler',
            'Normalizer',
            'Log transform (log1p)',
            'PCA (retain 95% variance)',
            'PCA (manual count)',
            'SVD (k components)',
            'Cohen test (manual count)',
            'Cohen test (limit to % for example 0.05)'
        ]
        
        # Handle both string and list formats for backward compatibility
        if isinstance(transformations, str):
            # Convert string to list (backward compatibility)
            if transformations == 'None':
                transformations = ['None']
            else:
                # Split by comma and clean up
                transformations = [t.strip() for t in transformations.split(',') if t.strip()]
        
        # Validate each transformation
        for transformation in transformations:
            if transformation not in supported_transformations:
                return False
        
        return True
    
    # ========================================
    # PROPERTIES FOR CLEAN ACCESS
    # ========================================
    @property
    def show_intermediate_counts(self) -> bool:
        """Get show_intermediate_counts setting"""
        return self.raw_config.get('feature_extraction', {}).get('show_intermediate_counts', 'No') == 'Yes'
    
    @property
    def show_intermediate_results(self) -> bool:
        """Get show_intermediate_results setting"""
        return self.raw_config.get('feature_extraction', {}).get('show_intermediate_results', 'No') == 'Yes'
    
    @property
    def window_size(self) -> float:
        """Get window size setting"""
        return self.raw_config.get('preprocessing', {}).get('window_size', 3.0)
    
    @property
    def sliding_window(self) -> float:
        """Get sliding window setting"""
        return self.raw_config.get('preprocessing', {}).get('sliding_window', 0.5)
    
    @property
    def reject_by_annotation(self) -> bool:
        """Get reject_by_annotation setting"""
        return self.raw_config.get('preprocessing', {}).get('reject_by_annotation', 'Yes') == 'Yes'
    
    @property
    def downsampling(self) -> Optional[float]:
        """Get downsampling rate setting"""
        return self.raw_config.get('preprocessing', {}).get('downsampling', None)
    
    @property
    def normalize_psd(self) -> bool:
        """Get normalize_psd setting"""
        return self.raw_config.get('preprocessing', {}).get('normalize_psd', 'Yes') == 'Yes'
    
    @property
    def method(self) -> str:
        """Get feature extraction method"""
        return self.raw_config.get('feature_extraction', {}).get('method', 'welch')
    
    @property
    def output_format(self) -> str:
        """Get output format setting"""
        return self.raw_config.get('feature_extraction', {}).get('output_format', 'ml')
    
    @property
    def features(self) -> Dict[str, List[str]]:
        """Get features configuration"""
        return self.raw_config.get('feature_extraction', {}).get('features', {})
    
    @property
    def synthetic(self) -> str:
        """Get synthetic data generation method"""
        return self.raw_config.get('feature_transformation', {}).get('synthetic', 'None')
    
    @property
    def data_leakage_strategy(self) -> str:
        """Get data leakage prevention strategy"""
        return self.raw_config.get('data_leakage_prevention', {}).get('strategy', 'Transform all data together (no split - fastest, and potential data leakage)')
     
    @property
    def save_transformed(self) -> bool:
        """Get save_transformed setting"""
        return self.raw_config.get('data_input', {}).get('save_transformed', 'No') == 'Yes'

    @property
    def reuse_transformed(self) -> bool:  
        """Get reuse_transformed setting as string"""
        return self.raw_config.get('data_input', {}).get('reuse_transformed', 'No') == 'Yes'
    
    @property
    def save_processed_subjects(self) -> bool:
        """Get save_processed_subjects setting"""
        return self.raw_config.get('data_input', {}).get('save_processed_subjects', 'No') == 'Yes'

   
    @property
    def reuse_processed_subjects(self) -> bool:
        """Get reuse_processed_subjects setting as string"""
        return self.raw_config.get('data_input', {}).get('reuse_processed_subjects', 'No') == 'Yes'
    
    @property
    def transform_features_flag(self) -> str:
        """Get transform_features_flag setting"""
        return self.raw_config.get('feature_transformation', {}).get('transformations', 'None')
    
    @property
    def project_name(self) -> str:
        """Get project name"""
        return self.raw_config.get('project', {}).get('name', 'eeg_pipeline')
    
    @property
    def base_output_dir(self) -> str:
        """Get base output directory"""
        return self.raw_config.get('project', {}).get('output_dir', './data')
    
    @property
    def groups(self) -> Dict[str, list]:
        """Get data groups"""
        return self.raw_config.get('data_input', {}).get('groups', {})
    
    @property
    def processed_subjects_keys(self) -> List[str]:
        """Get processed subjects config keys for hash validation"""
        return ["feature_extraction", "preprocessing"]
    
    @property
    def transformed_keys(self) -> List[str]:
        """Get transformed config keys for hash validation"""
        return ["feature_transformation", "feature_extraction"]
    
    # ========================================
    # CONFIG SECTIONS
    # ========================================
    def get_project_config(self) -> Dict[str, Any]:
        """Get project configuration"""
        return self.raw_config.get('project', {})
    
    def get_data_input_config(self) -> Dict[str, Any]:
        """Get data input configuration"""
        return self.raw_config.get('data_input', {})
    
    def get_preprocessing_config(self) -> Dict[str, Any]:
        """Get preprocessing configuration"""
        return self.raw_config.get('preprocessing', {})
    
    def get_feature_extraction_config(self) -> Dict[str, Any]:
        """Get feature extraction configuration"""
        return self.raw_config.get('feature_extraction', {})
    
    def get_feature_transformation_config(self) -> Dict[str, Any]:
        """Get feature transformation configuration"""
        return self.raw_config.get('feature_transformation', {})
    
    def get_pyspark_config(self) -> Dict[str, Any]:
        """Get PySpark configuration"""
        return self.raw_config.get('pyspark', {})
    
    # ========================================
    # SCHEMA METHODS
    # ========================================
    def get_subject_schema(self):
        """Get subject schema for DataFrame creation"""
        from eeg_spark_etl.core.schema_definition import get_subject_schema
        return get_subject_schema()
    
    def get_feature_schema(self):
        """Get feature schema for DataFrame creation"""
        from eeg_spark_etl.core.schema_definition import get_feature_schema
        return get_feature_schema()
    
    # ========================================
    # UDTF COMPATIBILITY
    # ========================================
    def get_raw_config(self) -> Dict[str, Any]:
        """Get raw config dict for backward compatibility"""
        return self.raw_config
    
    # ========================================
    # UTILITY METHODS
    # ========================================
    def get_output_dir(self) -> Path:
        """Get output directory path"""
        project_config = self.get_project_config()
        base_output_dir = project_config.get('output_dir', './data')
        project_name = project_config.get('name', 'eeg_pipeline')
        return Path(base_output_dir) / project_name
    
    def get_groups(self) -> Dict[str, list]:
        """Get data groups"""
        return self.groups
    
    def print_summary(self) -> None:
        """Print config summary"""
        print(f"   Project: {self.get_project_config().get('name', 'N/A')}")
        print(f"   Experiment Type: {self.get_project_config().get('experiment_type', 'N/A')}")
        print(f"   Artifact Removal: {self.get_project_config().get('artifact_removal', 'N/A')}")
        print(f"   Output Directory: {self.get_output_dir()}")
        print(f"   Data Groups: {len(self.get_groups())} groups found")
        print(f"   Preprocessing Bands: {len(self.get_preprocessing_config().get('bands', {}))} bands")
        print(f"   Window Size: {self.window_size}")
        print(f"   Sliding Window: {self.sliding_window}")
        print(f"   Reject by Annotation: {self.reject_by_annotation}")
        print(f"   Downsampling: {self.downsampling}")
        print(f"   Normalize PSD: {self.normalize_psd}")
        print(f"   Feature Extraction Method: {self.method}")
        print(f"   Output Format: {self.output_format}")
        print(f"   Show Intermediate Counts: {self.show_intermediate_counts}")
        print(f"   Show Intermediate Results: {self.show_intermediate_results}")
        print(f"   Transformations: {self.transform_features_flag}")
        print(f"   Synthetic: {self.synthetic}")
        print(f"   Data Leakage Strategy: {self.data_leakage_strategy}")


# Keep this for reference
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
