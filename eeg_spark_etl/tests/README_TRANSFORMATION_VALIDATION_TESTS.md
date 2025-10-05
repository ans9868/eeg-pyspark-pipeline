# Transformation Validation Integration Tests

## Overview

This test suite validates that our pipeline transformations produce mathematically correct and consistent results by comparing them against direct sklearn implementations. This ensures our transformer implementations are equivalent to industry-standard implementations.

## Test Files

### 1. Main Test File (`test_transformation_validation_integration.py`)

Comprehensive integration tests that compare pipeline transformations against sklearn:

#### **MinMax Transformation Comparison**
- Tests pipeline MinMax scaling against sklearn MinMaxScaler
- Verifies identical results (within floating-point precision)
- Validates that all values are properly scaled to [0,1] range
- Ensures min=0 and max=1 for at least one feature

#### **PCA Transformation Comparison**
- Tests pipeline PCA against sklearn PCA
- Verifies equivalent results (accounting for sign ambiguity and component ordering)
- Validates correct number of components (3 in tests)
- Checks explained variance ratios are similar
- Accounts for numerical precision differences

#### **Combined MinMax + PCA Pipeline**
- Tests sequential MinMax → PCA transformation
- Compares against sklearn MinMaxScaler + PCA pipeline
- Validates that combined transformations work correctly
- Accounts for expected differences due to:
  - Different random seeds in PCA initialization
  - Component sign ambiguity
  - Component ordering differences
  - Numerical precision differences

#### **Statistical Properties Validation**
- Verifies MinMax scaling maintains [0,1] bounds
- Validates PCA components are uncorrelated (orthogonal)
- Checks that PCA explained variance is decreasing
- Ensures transformations maintain expected mathematical properties

### 2. Test Runner (`run_transformation_validation_tests.py`)

Orchestrates running the transformation validation tests with comprehensive reporting.

### 3. Comprehensive Test Runner (`run_all_integration_tests.py`)

Runs all integration tests including transformation validation, split tests, and data leakage tests.

## Key Test Scenarios

### MinMax Scaling Validation
- ✅ Pipeline MinMax produces identical results to sklearn MinMaxScaler
- ✅ All values are properly scaled to [0,1] range
- ✅ At least one feature has min=0 and max=1
- ✅ No values outside the target range

### PCA Transformation Validation
- ✅ Pipeline PCA produces equivalent results to sklearn PCA
- ✅ Correct number of components (3 in tests)
- ✅ Components are uncorrelated (orthogonal)
- ✅ Explained variance is decreasing
- ✅ Similar explained variance ratios

### Combined Transformation Validation
- ✅ MinMax + PCA pipeline works correctly
- ✅ Sequential transformations produce expected results
- ✅ Statistical properties are maintained through the pipeline
- ✅ Handles numerical precision differences appropriately

### Statistical Properties Validation
- ✅ MinMax maintains [0,1] bounds
- ✅ PCA components are orthogonal
- ✅ PCA explained variance is properly ordered
- ✅ Transformations preserve mathematical properties

## Running Tests

### Run Transformation Validation Tests Only
```bash
cd /Users/user/projects/eeg-full-pipeline
py-neuro-env; python eeg-pyspark-pipeline/eeg_spark_etl/tests/run_transformation_validation_tests.py
```

### Run All Integration Tests
```bash
cd /Users/user/projects/eeg-full-pipeline
py-neuro-env; python eeg-pyspark-pipeline/eeg_spark_etl/tests/run_all_integration_tests.py
```

### Run Individual Test File
```bash
cd /Users/user/projects/eeg-full-pipeline
py-neuro-env; python eeg-pyspark-pipeline/eeg_spark_etl/tests/test_transformation_validation_integration.py
```

## Test Results

All tests pass successfully, validating:

1. **Mathematical Correctness**: Pipeline transformations produce identical/equivalent results to sklearn
2. **MinMax Scaling**: Proper scaling to [0,1] range with correct min/max values
3. **PCA Transformation**: Correct dimensionality reduction with proper statistical properties
4. **Combined Pipelines**: Sequential transformations work correctly
5. **Statistical Properties**: All transformations maintain expected mathematical properties
6. **Numerical Precision**: Results are within acceptable floating-point precision
7. **Component Handling**: PCA components are properly orthogonal and ordered

## Test Data

Tests use realistic EEG-like data with:
- 6 subjects with 10 epochs each (60 total samples)
- 5 features with different scales and distributions
- Reproducible random data (seed=42)
- DenseVector format compatible with Spark ML

## Configuration

Tests use "transform-all-together" strategy to ensure:
- Transformers fit on all data
- Consistent comparison with sklearn implementations
- No train/test split complications
- Direct mathematical comparison

## Dependencies

- PySpark 3.x
- Python 3.8+
- NumPy
- Scikit-learn
- PyYAML

## Tolerance Levels

- **MinMax**: 1e-10 (essentially identical)
- **PCA**: 1e-6 (accounting for numerical differences)
- **Combined**: 1e-5 (higher tolerance for sequential operations)
- **Statistical Properties**: 1e-10 (mathematical properties must be exact)

## Expected Differences

For PCA and combined transformations, some differences are expected due to:
- Different random seeds in PCA initialization
- Component sign ambiguity (±1 factor)
- Component ordering differences
- Numerical precision differences
- Order of operations differences

The tests account for these expected differences while ensuring mathematical equivalence.

## Notes

- Tests use temporary directories for data isolation
- Spark sessions are properly cleaned up after tests
- All temporary files are automatically removed
- Tests run with minimal Spark resources (local[2])
- Comprehensive logging shows detailed test progress
- Statistical validation ensures mathematical correctness
