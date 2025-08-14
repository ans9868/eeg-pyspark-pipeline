"""
Example configurations for the new transformers in the EEG PySpark pipeline.

This file contains example configurations for all the implemented transformers:
- MinMax Transformer
- Z-Score Transformer  
- PCA Transformer (variance retention and manual count)
- ICA Transformer (variance retention and manual count)
- SPCA Transformer (manual count)
- Dummy Transformer
"""

# Example 1: MinMax Scaling
minmax_config = {
    "feature_transformation": {
        "transformations": "MinMax scaler",
        "minmax_range": [-1.0, 1.0],  # Optional: default is [-1, 1]
        "synthetic": "None"
    }
}

# Example 2: Z-Score Standardization
zscore_config = {
    "feature_transformation": {
        "transformations": "Z-score standardization",
        "synthetic": "None"
    }
}

# Example 3: PCA with Variance Retention (95%)
pca_variance_config = {
    "feature_transformation": {
        "transformations": "PCA (retain 95% variance)",
        "synthetic": "None"
    }
}

# Example 4: PCA with Manual Component Count
pca_manual_config = {
    "feature_transformation": {
        "transformations": "PCA (manual count)",
        "pca_components": 20,  # Number of components to retain
        "synthetic": "None"
    }
}

# Example 5: ICA with Variance Retention (95%)
ica_variance_config = {
    "feature_transformation": {
        "transformations": "ICA (retain 95% variance)",
        "synthetic": "None"
    }
}

# Example 6: ICA with Manual Component Count
ica_manual_config = {
    "feature_transformation": {
        "transformations": "ICA (manual count)",
        "ica_components": 15,  # Number of components to retain
        "synthetic": "None"
    }
}

# Example 7: Sparse PCA with Manual Component Count
spca_config = {
    "feature_transformation": {
        "transformations": "SPCA (manual count)",
        "spca_components": 10,  # Number of components to retain
        "spca_alpha": 1.0,      # Sparsity parameter (higher = more sparse)
        "synthetic": "None"
    }
}

# Example 8: Dummy Transformer (for testing)
dummy_config = {
    "feature_transformation": {
        "transformations": "Dummy (+1)",
        "synthetic": "None"
    }
}

# Example 9: Combined Transformations (Pipeline)
# Note: Transformers are applied in the order they appear in the pipeline
combined_config = {
    "feature_transformation": {
        "transformations": "Z-score standardization, PCA (retain 95% variance)",
        "pca_components": 20,  # Will be used if PCA is in manual mode
        "synthetic": "None"
    }
}

# Example 10: Complete Configuration with Feature Extraction
complete_config = {
    "feature_extraction": {
        "method": "welch",
        "output_format": "ml",  # Required for transformers
        "features": {
            "per_channel_per_band": [
                "band_power",
                "mean_value",
                "std_value",
                "rms_value"
            ]
        }
    },
    "feature_transformation": {
        "transformations": "Z-score standardization, PCA (retain 95% variance)",
        "synthetic": "None"
    },
    "preprocessing": {
        "bands": {
            "alpha": [8, 13],
            "beta": [13, 30],
            "theta": [4, 8],
            "delta": [0.5, 4]
        }
    }
}

# Configuration validation function
def validate_transformer_config(config):
    """
    Validate a transformer configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        bool: True if valid, False otherwise
    """
    if "feature_transformation" not in config:
        print("❌ Missing 'feature_transformation' section")
        return False
    
    transformation_config = config["feature_transformation"]
    
    if "transformations" not in transformation_config:
        print("❌ Missing 'transformations' field")
        return False
    
    transformations = transformation_config["transformations"]
    
    # Check for valid transformation types
    valid_transformations = [
        "None",
        "Dummy (+1)",
        "MinMax scaler",
        "Z-score standardization",
        "PCA (retain 95% variance)",
        "PCA (manual count)",
        "ICA (retain 95% variance)",
        "ICA (manual count)",
        "SPCA (manual count)"
    ]
    
    # Check if any valid transformation is present
    has_valid_transformation = any(valid in transformations for valid in valid_transformations)
    
    if not has_valid_transformation:
        print(f"❌ Invalid transformation: {transformations}")
        print(f"   Valid options: {valid_transformations}")
        return False
    
    # Check for required parameters
    if "PCA (manual count)" in transformations:
        if "pca_components" not in transformation_config:
            print("❌ PCA (manual count) requires 'pca_components' parameter")
            return False
    
    if "ICA (manual count)" in transformations:
        if "ica_components" not in transformation_config:
            print("❌ ICA (manual count) requires 'ica_components' parameter")
            return False
    
    if "SPCA (manual count)" in transformations:
        if "spca_components" not in transformation_config:
            print("❌ SPCA (manual count) requires 'spca_components' parameter")
            return False
    
    print("✅ Configuration is valid")
    return True

# Usage examples
if __name__ == "__main__":
    print("🔧 Transformer Configuration Examples")
    print("=" * 50)
    
    # Validate all example configurations
    examples = [
        ("MinMax Scaling", minmax_config),
        ("Z-Score Standardization", zscore_config),
        ("PCA Variance Retention", pca_variance_config),
        ("PCA Manual Count", pca_manual_config),
        ("ICA Variance Retention", ica_variance_config),
        ("ICA Manual Count", ica_manual_config),
        ("Sparse PCA", spca_config),
        ("Dummy Transformer", dummy_config),
        ("Combined Transformations", combined_config),
        ("Complete Configuration", complete_config)
    ]
    
    for name, config in examples:
        print(f"\n📋 {name}:")
        print(f"   Transformations: {config['feature_transformation']['transformations']}")
        validate_transformer_config(config)
