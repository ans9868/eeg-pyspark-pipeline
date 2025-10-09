# ANOVA F-test Transformer Tests

This directory contains comprehensive tests for the ANOVA F-test transformer implementation.

## Test Files

### 1. `test_anova_f_test_simple.py`
**Purpose**: Quick validation of core functionality
- Tests basic ANOVA F-test transformer with 2 groups
- Compares our implementation with direct PySpark ML `UnivariateFeatureSelector`
- Uses `numTopFeatures` selection mode
- Validates that discriminative features are correctly selected

**Run**: `python test_anova_f_test_simple.py`

### 2. `test_anova_f_test_modes.py`
**Purpose**: Test all 5 selection modes
- Tests all selection modes: `numTopFeatures`, `percentile`, `fpr`, `fdr`, `fwe`
- Tests with 2 groups and 3 groups
- Compares our implementation with direct PySpark ML implementation
- Validates feature selection logic for each mode

**Run**: `python test_anova_f_test_modes.py`

### 3. `test_anova_f_test_transformer.py`
**Purpose**: Comprehensive testing with edge cases
- Tests multiple configurations with different group counts
- Tests edge cases (identical features, few samples)
- Comprehensive comparison with direct PySpark implementation
- Validates error handling and robustness

**Run**: `python test_anova_f_test_transformer.py`

### 4. `test_anova_f_test_pipeline.py`
**Purpose**: Integration testing within the full pipeline
- Tests ANOVA F-test transformer within `FeaturePipeline`
- Tests transformer combinations (ANOVA + MinMax scaling)
- Tests different selection modes in pipeline context
- Validates end-to-end functionality

**Run**: `python test_anova_f_test_pipeline.py`

### 5. `run_anova_f_test_tests.py`
**Purpose**: Test runner for all ANOVA F-test tests
- Runs all ANOVA F-test tests in sequence
- Provides comprehensive test summary
- Handles timeouts and error reporting

**Run**: `python run_anova_f_test_tests.py`

## Test Data

The tests use synthetic data designed to validate feature selection:

### 2-Group Data
- **Control group**: Low values for discriminative features (0-1), normal values for non-discriminative features (2-4)
- **Alzheimer's group**: High values for discriminative features (0-1), normal values for non-discriminative features (2-4)

### 3-Group Data
- **Control group**: Low values for discriminative features
- **MCI group**: Medium values for discriminative features  
- **Alzheimer's group**: High values for discriminative features

## Selection Modes Tested

### 1. `numTopFeatures`
- Selects top N features based on F-statistic
- **Test**: `numTopFeatures` with threshold 2-3
- **Expected**: Should select the most discriminative features

### 2. `percentile`
- Selects top X% of features
- **Test**: `percentile` with threshold 0.3-0.6
- **Expected**: Should select percentage of most discriminative features

### 3. `fpr` (False Positive Rate)
- Selects features with p-values below threshold
- **Test**: `fpr` with threshold 0.05
- **Expected**: Should select features with significant p-values

### 4. `fdr` (False Discovery Rate)
- Uses Benjamini-Hochberg procedure
- **Test**: `fdr` with threshold 0.1
- **Expected**: Should control false discovery rate

### 5. `fwe` (Family-wise Error Rate)
- Controls family-wise error rate
- **Test**: `fwe` with threshold 0.05
- **Expected**: Should control family-wise error rate

## Validation Strategy

Each test compares our `ANOVA_FTestTransformer` implementation with the direct PySpark ML `UnivariateFeatureSelector`:

1. **Feature Selection**: Verify that both implementations select the same features
2. **Output Dimensions**: Verify that output dimensions match
3. **Transformed Data**: Verify that transformed data values match (within numerical precision)
4. **Edge Cases**: Test with identical features, few samples, etc.

## Expected Results

### Feature Selection
- Features 0-1 should be selected (most discriminative)
- Features 2-4 should not be selected (non-discriminative)
- Selection should be consistent between our implementation and direct PySpark

### Performance
- All tests should complete within reasonable time
- Memory usage should be reasonable for test data sizes
- No memory leaks or resource issues

## Running Tests

### Individual Tests
```bash
cd eeg-pyspark-pipeline/eeg_spark_etl/tests
python test_anova_f_test_simple.py
python test_anova_f_test_modes.py
python test_anova_f_test_transformer.py
python test_anova_f_test_pipeline.py
```

### All Tests
```bash
cd eeg-pyspark-pipeline/eeg_spark_etl/tests
python run_anova_f_test_tests.py
```

## Test Requirements

- **Python**: 3.7+
- **PySpark**: 3.1.1+ (for `UnivariateFeatureSelector`)
- **Dependencies**: numpy, pyyaml
- **Memory**: At least 2GB available for Spark
- **Time**: Each test should complete within 5 minutes

## Troubleshooting

### Common Issues

1. **Import Errors**: Ensure the parent directory is in Python path
2. **Spark Memory**: Increase Spark memory if tests fail with memory errors
3. **Timeout**: Tests have 5-minute timeout; increase if needed
4. **Numerical Precision**: Small differences in floating-point results are expected

### Debug Mode

To run tests with more verbose output:
```bash
export PYSPARK_SUBMIT_ARGS="--driver-memory 4g --executor-memory 4g"
python test_anova_f_test_simple.py
```

## Test Coverage

- ✅ All 5 selection modes
- ✅ 2-group and 3-group scenarios
- ✅ Edge cases (identical features, few samples)
- ✅ Pipeline integration
- ✅ Transformer combinations
- ✅ Error handling
- ✅ Comparison with direct PySpark implementation
- ✅ Configuration validation
- ✅ Data format validation

## Contributing

When adding new tests:

1. Follow the existing test patterns
2. Include both our implementation and direct PySpark comparison
3. Test edge cases and error conditions
4. Update this README with new test descriptions
5. Ensure tests are deterministic (use fixed random seeds)
