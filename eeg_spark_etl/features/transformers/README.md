# EEG PySpark Transformers

This directory contains transformers for the EEG PySpark pipeline that can be applied to extracted features for dimensionality reduction, normalization, and other preprocessing tasks.

## Overview

All transformers inherit from `BaseTransformer` and follow the standard ML pattern:
- `fit()`: Learn parameters from training data
- `transform()`: Apply transformation to new data
- `fit_transform()`: Fit and transform in one step

## Available Transformers

### 1. MinMax Transformer (`minmax_transformer.py`)
**Purpose**: Scales features to a specified range.

**Features**:
- Configurable target range (default: [-1, 1])
- Handles constant features by setting them to range midpoint
- Uses PySpark UDFs for efficient transformation
- Only supports ML format (wide table)

**Configuration**:
```python
{
    "feature_transformation": {
        "transformations": "MinMax scaler",
        "minmax_range": [-1.0, 1.0],  # Optional
        "synthetic": "None"
    }
}
```

### 2. Z-Score Transformer (`zscore_transformer.py`)
**Purpose**: Standardizes features to have mean=0 and standard deviation=1.

**Features**:
- Handles constant features by setting them to 0
- Uses PySpark UDFs for efficient transformation
- Only supports ML format (wide table)

**Configuration**:
```python
{
    "feature_transformation": {
        "transformations": "Z-score standardization",
        "synthetic": "None"
    }
}
```

### 3. PCA Transformer (`pca_transformer.py`)
**Purpose**: Principal Component Analysis for dimensionality reduction.

**Features**:
- Two modes: variance retention and manual component count
- Automatically standardizes data before PCA
- Uses PySpark ML Pipeline for efficient computation
- Only supports ML format (wide table)

**Configuration**:
```python
# Variance retention mode
{
    "feature_transformation": {
        "transformations": "PCA (retain 95% variance)",
        "synthetic": "None"
    }
}

# Manual component count mode
{
    "feature_transformation": {
        "transformations": "PCA (manual count)",
        "pca_components": 20,
        "synthetic": "None"
    }
}
```

### 4. ICA Transformer (`ica_transformer.py`)
**Purpose**: Independent Component Analysis for dimensionality reduction.

**Features**:
- Two modes: variance retention and manual component count
- Uses scikit-learn's FastICA algorithm
- Automatically standardizes data before ICA
- Requires data collection to driver (⚠️ performance note)
- Only supports ML format (wide table)

**Configuration**:
```python
# Variance retention mode
{
    "feature_transformation": {
        "transformations": "ICA (retain 95% variance)",
        "synthetic": "None"
    }
}

# Manual component count mode
{
    "feature_transformation": {
        "transformations": "ICA (manual count)",
        "ica_components": 15,
        "synthetic": "None"
    }
}
```

### 5. Sparse PCA Transformer (`spca_transformer.py`)
**Purpose**: Sparse Principal Component Analysis for dimensionality reduction with sparsity constraints.

**Features**:
- Manual component count mode only
- Configurable sparsity parameter (alpha)
- Uses scikit-learn's SparsePCA algorithm
- Automatically standardizes data before SPCA
- Requires data collection to driver (⚠️ performance note)
- Only supports ML format (wide table)

**Configuration**:
```python
{
    "feature_transformation": {
        "transformations": "SPCA (manual count)",
        "spca_components": 10,
        "spca_alpha": 1.0,  # Sparsity parameter (higher = more sparse)
        "synthetic": "None"
    }
}
```

### 6. Dummy Transformer (`dummy_transformer.py`)
**Purpose**: Simple example transformer that adds +1 to each feature value.

**Features**:
- Demonstrates UDF-based transformation pattern
- Serves as a template for implementing custom transformers
- Only supports ML format (wide table)

**Configuration**:
```python
{
    "feature_transformation": {
        "transformations": "Dummy (+1)",
        "synthetic": "None"
    }
}
```

## Pipeline Transformer (`pipeline_transformer.py`)

The `FeaturePipeline` class orchestrates multiple transformers and applies them in sequence. It automatically builds the pipeline based on the configuration.

**Features**:
- Automatic pipeline building from configuration
- Sequential transformer application
- Proper fit/transform separation for data leakage prevention
- Comprehensive error handling and validation

## Usage Examples

### Basic Usage
```python
from eeg_spark_etl.features.transformers import FeaturePipeline

# Create pipeline from config
pipeline = FeaturePipeline(config)

# Fit on training data
pipeline.fit(train_df)

# Transform training and test data
transformed_train, transformed_test = pipeline.fit_transform(train_df, test_df)
```

### Configuration Examples
See `examples/transformer_config_examples.py` for comprehensive configuration examples.

## Performance Considerations

### PySpark Native Transformers
- **MinMax Transformer**: Uses PySpark UDFs, good performance
- **Z-Score Transformer**: Uses PySpark UDFs, good performance
- **PCA Transformer**: Uses PySpark ML Pipeline, good performance

### Driver-Based Transformers
- **ICA Transformer**: Requires data collection to driver, slower for large datasets
- **SPCA Transformer**: Requires data collection to driver, slower for large datasets

**Recommendation**: Use PySpark native transformers for large datasets and driver-based transformers for smaller datasets or when specific algorithms are required.

## Format Support

Currently, all transformers only support the **ML format** (wide table) where:
- Each row represents one epoch
- Features are in separate columns
- Metadata columns: `SubjectID`, `EpochID`, `label`

**Analysis format** (long table) support will be added in future versions.

## Error Handling

All transformers include comprehensive error handling:
- Configuration validation
- Format validation
- Data validation
- Graceful handling of constant features
- Clear error messages with suggestions

## Extending the Framework

To add a new transformer:

1. Create a new file in the `transformers/` directory
2. Inherit from `BaseTransformer`
3. Implement required methods: `fit()`, `transform()`, `validate_config()`
4. Add the transformer to `pipeline_transformer.py`
5. Update `__init__.py` exports
6. Add configuration examples

Example template:
```python
from .base_transformer import BaseTransformer

class MyTransformer(BaseTransformer):
    def __init__(self, config):
        super().__init__(config)
        # Initialize your transformer
        
    def fit(self, train_df):
        # Fit your transformer
        return self
        
    def transform(self, df):
        # Transform the data
        return transformed_df
        
    def validate_config(self):
        # Validate configuration
        return True
```

## Dependencies

- **PySpark**: Core framework
- **scikit-learn**: For ICA and SPCA algorithms
- **numpy**: For numerical operations
- **pandas**: For data manipulation in driver-based transformers
