# SVD Transformer

## Overview

The `SVDTransformer` implements **Singular Value Decomposition (SVD)** using Spark's distributed `RowMatrix` for efficient dimensionality reduction on large datasets. This transformer is particularly useful for EEG feature reduction while preserving the most important components.

## Features

- **Distributed computation**: Uses Spark's `RowMatrix` for scalable SVD computation
- **Configurable components**: Choose the number of singular vectors to retain (`k`)
- **Train/test split awareness**: Prevents data leakage by fitting only on training data
- **Explained variance**: Provides explained variance ratio for each component
- **Model persistence**: Save and load fitted models
- **Memory efficient**: Uses broadcast variables for distributed transformation

## How SVD Works

SVD decomposes a matrix **X** into three matrices:
```
X = U × Σ × V^T
```

Where:
- **U**: Left singular vectors (m × k) - not computed by default for memory efficiency
- **Σ**: Singular values (k × 1) - diagonal matrix of importance weights
- **V**: Right singular vectors (n × k) - used for projection

The transformer projects new data onto the **V** matrix to reduce dimensionality:
```
X_reduced = X × V
```

## Configuration

Add to your config file:

```yaml
feature_transformation:
  transformations: "SVD (k components)"
  svd_components: 10        # Number of components to retain
  svd_compute_u: false      # Whether to compute U matrix (memory intensive)
```

## Usage Example

```python
from eeg_spark_etl.features.transformers import SVDTransformer

# Initialize transformer
svd = SVDTransformer(
    config={},
    k=10,           # Keep top 10 components
    compute_u=False # Don't compute U matrix
)

# Fit on training data
svd.fit(train_df, split_manager)

# Transform data
transformed_df = svd.transform(df)

# Get explained variance
variance_ratios = svd.get_explained_variance_ratio()
print(f"Total variance explained: {sum(variance_ratios):.3f}")
```

## Performance Characteristics

### Benefits
- **Scalable**: Efficient for large datasets (100k+ features)
- **Memory efficient**: Doesn't require loading full matrix into memory
- **Distributed**: Leverages Spark's cluster computing
- **Deterministic**: Results are reproducible

### Considerations
- **Compute intensive**: SVD requires significant computation
- **Linear transformation**: May not capture non-linear relationships
- **Dense output**: Always produces dense vectors (even from sparse input)

## Output

- **Input**: DataFrame with `features` column (DenseVector of size `n`)
- **Output**: DataFrame with `features` column (DenseVector of size `k`)
- **Dimensionality reduction**: `n` → `k` (where `k < n`)

## Comparison with PCA

| Aspect | SVD Transformer | PCA Transformer |
|--------|----------------|----------------|
| **Algorithm** | Direct SVD | SVD of covariance matrix |
| **Centering** | No automatic centering | Automatic mean centering |
| **Use case** | Raw feature reduction | Statistical dimensionality reduction |
| **Computation** | Direct matrix decomposition | Covariance + eigendecomposition |
| **Memory** | More efficient for tall matrices | Better for wide matrices |

## Mathematical Details

For an input matrix **X** (m samples × n features):

1. **SVD Decomposition**: `X = U × Σ × V^T`
2. **Component Selection**: Keep top `k` components based on singular values
3. **Projection**: `X_new = X × V[:, 1:k]`
4. **Variance Explained**: `σ_i² / Σ(σ_j²)` for component `i`

## Error Handling

The transformer includes robust error handling for:
- Empty training data after split filtering
- Invalid component counts (`k` > number of features)
- Memory issues with large matrices
- Serialization/deserialization errors

## Best Practices

1. **Choose k wisely**: Start with `k = min(50, n_features // 2)`
2. **Monitor variance**: Aim for 95%+ total explained variance
3. **Scale features**: Consider standardization before SVD
4. **Memory management**: Don't compute U matrix unless needed
5. **Test performance**: Profile with your data size

## Integration

The SVD transformer integrates seamlessly with the EEG pipeline:

1. **Config maker**: Available as "SVD (k components)" option
2. **Pipeline**: Automatic split management and caching
3. **Spark optimization**: Leverages cluster resources efficiently
4. **Ray compatibility**: Output works with Ray data loading

## Example Results

For EEG data with 72 original features:
- **k=10**: ~95% variance, 7x dimensionality reduction
- **k=20**: ~98% variance, 3.6x dimensionality reduction  
- **k=40**: ~99.5% variance, 1.8x dimensionality reduction

The transformer provides detailed logging of singular values and explained variance to help choose optimal `k` values.
