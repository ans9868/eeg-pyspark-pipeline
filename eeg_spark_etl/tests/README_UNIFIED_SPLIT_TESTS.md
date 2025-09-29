# Unified Intra-Test-Train Split Testing Suite

## Overview

This testing suite validates the unified intra-test-train split functionality that allows both "Within-subject" and "Transform all data together" strategies to use the same configuration structure and splitting logic.

## Test Files

### 1. Unit Tests (`test_unified_split_unit.py`)
Tests the core splitting functionality in isolation:

- **TrainTestSplitManager functionality**: Tests both within-subject and transform-all-together strategies
- **Split methods**: Tests all four split methods (random, start, middle, end)
- **Edge cases**: Tests extreme train ratios (0.1, 1.0)
- **Reproducibility**: Ensures consistent results with same random seed
- **Configuration parsing**: Validates proper config loading and validation

### 2. Integration Tests (`test_unified_intra_split_integration.py`)
Tests end-to-end pipeline functionality:

- **Full pipeline testing**: Tests complete fit_transform workflow
- **Data I/O integration**: Tests saving and loading of separate train/test data
- **Strategy comparison**: Validates that both strategies produce consistent results
- **Actual config testing**: Tests with real configuration files
- **Parquet file validation**: Ensures proper data saving structure

### 3. Test Runner (`run_unified_split_tests.py`)
Orchestrates running both unit and integration tests with comprehensive reporting.

## Key Test Scenarios

### Within-Subject Strategy
- ✅ Splits data BEFORE transformations
- ✅ Each subject contributes to both train and test
- ✅ Fits transformers only on train data
- ✅ Saves separate train/test parquet files

### Transform-All-Together Strategy
- ✅ Fits transformers on ALL data
- ✅ Splits data AFTER transformations
- ✅ Each subject contributes to both train and test
- ✅ Saves separate train/test parquet files

### Split Methods
- ✅ **Random**: Uses DataFrame.randomSplit() for clean random splitting
- ✅ **Start**: First portion of epochs for training
- ✅ **Middle**: Middle portion of epochs for training
- ✅ **End**: Last portion of epochs for training

### Data Validation
- ✅ Correct train/test ratios (within 10% tolerance)
- ✅ All subjects represented in both train and test
- ✅ Proper parquet file creation and structure
- ✅ Configuration hash saving for reproducibility

## Running Tests

### Run All Tests
```bash
cd /Users/user/projects/eeg-full-pipeline
py-neuro-env; python eeg-pyspark-pipeline/eeg_spark_etl/tests/run_unified_split_tests.py
```

### Run Individual Tests
```bash
# Unit tests only
py-neuro-env; python eeg-pyspark-pipeline/eeg_spark_etl/tests/test_unified_split_unit.py

# Integration tests only
py-neuro-env; python eeg-pyspark-pipeline/eeg_spark_etl/tests/test_unified_intra_split_integration.py
```

## Test Results

All tests pass successfully, validating:

1. **Configuration System**: Unified `intra_test_train_split` configuration works for both strategies
2. **Splitting Logic**: All split methods (random, start, middle, end) work correctly
3. **Data Leakage Prevention**: Proper separation of train/test data
4. **File I/O**: Correct saving of separate train/test parquet files
5. **Reproducibility**: Consistent results with same random seed
6. **Edge Cases**: Proper handling of extreme train ratios
7. **Integration**: Full pipeline works end-to-end

## Configuration Files Tested

- `config_fingerprintwithin_23-09-2025_2008.yaml` - Within-subject strategy
- `config_fingerprintalltogether_23-09-2025_2018.yaml` - Transform-all-together strategy

Both configurations use the unified `intra_test_train_split` structure:
```yaml
data_leakage_prevention:
  strategy: [strategy name]
  intra_test_train_split:
    train_ratio: 0.8
    random_seed: 42
    split_method: random
```

## Test Coverage

- ✅ Configuration validation and parsing
- ✅ TrainTestSplitManager functionality
- ✅ PipelineTransformer integration
- ✅ Data I/O operations
- ✅ Split method implementations
- ✅ Edge case handling
- ✅ Reproducibility validation
- ✅ Actual config file compatibility

## Dependencies

- PySpark 3.x
- Python 3.8+
- PyYAML
- NumPy
- SciPy

## Notes

- Tests use temporary directories for data isolation
- Spark sessions are properly cleaned up after tests
- All temporary files are automatically removed
- Tests run with minimal Spark resources (local[2])
- Comprehensive logging shows detailed test progress
