# EEG PySpark Pipeline

A comprehensive, scalable EEG data processing pipeline built with PySpark for distributed feature extraction, transformation, and machine learning preprocessing. This pipeline transforms raw EEG data into ML-ready features with robust data leakage prevention and extensive transformer support.

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Docker or Singularity (for containerized deployment)
- EEG data in .set (EEGLAB) or .fif (MNE) format

### 1. Run the Pipeline
```bash
# Using main.py directly
python main.py --config config/your_config.yaml

# Using Docker
docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/config:/app/config \
  nour333/eeg-spark-pipeline:latest --config config/your_config.yaml

# Using Singularity
singularity run --bind ./data:/app/data,./config:/app/config \
  containers/eeg-pyspark-pipeline.sif --config config/your_config.yaml
```

## 📋 Key Features

### **Advanced EEG Processing**
- **Multi-format Support**: .set (EEGLAB) and .fif (MNE) files
- **Flexible Epoching**: Configurable window sizes and sliding windows
- **Artifact Removal**: ICA-based and annotation-based rejection
- **Frequency Analysis**: Delta, Theta, Alpha, Beta, Gamma band extraction
- **Feature Extraction**: Band power, mean, std, variance, RMS, Hjorth parameters
- **PSD Methods**: Welch and multitaper spectral density estimation

### **Machine Learning Ready**
- **Data Leakage Prevention**: LPSO (Leave-P-Subjects-Out) and train/test splits
- **Feature Transformations**: 8+ transformer types with proper train/test isolation
- **Output Formats**: Analysis format (long-form) and ML format (wide-form with DenseVectors)
- **Robust Validation**: Comprehensive configuration validation and error handling

### **Scalable Architecture**
- **PySpark Integration**: Distributed processing with UDTF (User-Defined Table Functions)
- **Memory Management**: Configurable driver/executor memory settings
- **Intelligent Caching**: Stage-based data reuse with hash-based validation
- **Performance Optimization**: Configurable verbosity and intermediate result display

### **Production Ready**
- **Container Support**: Docker and Singularity with HPC compatibility
- **Configuration Management**: Unified config handler with validation
- **Comprehensive Testing**: Unit tests for all transformers and core functionality
- **Type Safety**: Full mypy type checking support

## 🏗️ Architecture

```
eeg-pyspark-pipeline/
├── eeg_spark_etl/                    # Core PySpark ETL modules
│   ├── core/                         # Infrastructure components
│   │   ├── data_io.py               # Data loading/saving with hash validation
│   │   ├── schema_definition.py     # DataFrame schemas (analysis/ML formats)
│   │   └── session_builder.py       # Spark session configuration
│   ├── features/                     # Feature processing
│   │   ├── feature_transformations.py # Main transformation orchestrator
│   │   └── transformers/            # Individual transformer implementations
│   │       ├── standard_scaler_transformer.py
│   │       ├── minmax_transformer.py
│   │       ├── pca_transformer.py
│   │       ├── svd_transformer.py
│   │       └── pipeline_transformer.py # Multi-transformer pipeline
│   ├── processing/                   # Data processing modules
│   │   ├── process_epoch.py         # Individual epoch processing
│   │   ├── process_subject.py       # Subject-level UDTF processing
│   │   └── process_subjects.py      # Multi-subject orchestration
│   └── utils/                        # Utility functions
│       ├── subject_utils.py         # Subject ID extraction
│       └── feature_extraction_helper.py # Feature computation functions
├── config/                           # Configuration files
│   ├── spark/                       # Spark-specific configurations
│   └── *.yaml                       # User configuration files
├── data/                            # Output data directory
├── logs/                            # Processing and Spark event logs
├── tests/                          # Comprehensive test suite
├── docs/                           # Detailed documentation
├── main.py                         # Main pipeline entry point
├── config_handler.py               # Unified configuration handler
├── Dockerfile                      # Production container definition
├── entrypoint.sh                   # Container entry script
└── requirements/                   # Dependency management
    ├── docker.txt                  # Production dependencies
    └── dev.txt                     # Development dependencies
```

## 🔧 Available Transformers

### **Scaling & Normalization**
- **StandardScaler**: Z-score standardization with configurable mean centering
- **MinMaxScaler**: Scale features to [0,1] range
- **RobustScaler**: Median and IQR-based scaling (outlier resistant)
- **Normalizer**: L2 normalization per sample

### **Dimensionality Reduction**
- **PCA**: Principal Component Analysis with variance retention or manual component count
- **SVD**: Singular Value Decomposition with configurable components

### **Data Transformation**
- **Log1p**: Log(1+x) transformation for skewed data
- **Dummy**: Simple +1 transformation (for testing)

### **Coming Soon**
- **Polynomial Expansion**: Feature interaction terms
- **Cohen Test**: Statistical feature selection

## ⚙️ Configuration

### **Data Leakage Prevention**
```yaml
data_transformation_strategy:
  strategy: "LPSO (Leave-P-Subjects-Out)"
  lpso_folds:
    - ["/data/control/sub-001_eeg.set"]
    - ["/data/control/sub-002_eeg.set"]
  # OR
  strategy: "1 test/1 train split with transforms applied to training set only"
  test_subjects_paths:
    - "/data/control/sub-003_eeg.set"
    - "/data/patient/sub-006_eeg.set"
```

### **Feature Transformation**
```yaml
feature_transformation:
  transformations: "Standard scaler"  # or "PCA (retain 95% variance)", "SVD (k components)", etc.
  standard_scaler_with_mean: true
  standard_scaler_with_std: true
  # For PCA
  pca_variance_retained: 0.95
  # For SVD
  svd_components: 10
```

### **Performance Optimization**
```yaml
feature_extraction:
  show_intermediate_results: "No"    # Disable for large datasets
  show_intermediate_counts: "No"     # Disable for performance
  output_format: "ml"                # Use "ml" for transformers

pyspark:
  master: "6"                        # Number of cores
  driver_memory: "6"                 # GB
  executor_memory: "6"               # GB
  shuffle_partitions: "8"            # Optimize for your cluster
```

## 🧪 Testing

```bash
# Run all tests using the custom test runner
python run_all_tests.py

# Run tests with verbose output
python run_all_tests.py --verbose

# Run tests matching a specific pattern
python run_all_tests.py --test-pattern "transformer"

# Run tests in Docker container
./run_tests_container.sh

# Type checking
mypy eeg_spark_etl/

# Linting
flake8 eeg_spark_etl/
```

## 🐳 Container Deployment

### **Docker (Local Development)**
```bash
# Build image
docker build -t eeg-pipeline .

# Run with volume mounts
docker run --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/config:/app/config \
  -p 4040:4040 \
  eeg-pipeline --config config/your_config.yaml
```

### **Singularity (HPC)**
```bash
# Convert Docker image to Singularity
singularity build eeg-pipeline.sif docker://nour333/eeg-spark-pipeline:latest

# Run on HPC
singularity run --bind ./data:/app/data,./config:/app/config \
  eeg-pipeline.sif --config config/your_config.yaml
```

## 📊 Output Formats

### **Analysis Format** (Long-form)
```
SubjectID | EpochID | Electrode | WaveBand | FeatureName | FeatureValue | table_type
sub-001   | epoch_1 | Fp1       | Alpha    | band_power  | 0.123        | analysis
```

### **ML Format** (Wide-form with DenseVectors)
```
SubjectID | features (DenseVector) | table_type
sub-001   | [0.123, 0.456, ...]   | ml
```

## 🔍 Monitoring & Debugging

### **Spark UI Access**
- **Local**: http://localhost:4040
- **HPC**: SSH tunnel to compute node port 4040

### **Log Files**
- **Application logs**: Console output with detailed progress
- **Spark events**: `./logs/spark-events/`
- **Container logs**: Docker/Singularity output

### **Data Reuse & Caching**
The pipeline supports intelligent data reuse with hash-based validation:
```yaml
data_input:
  reuse_processed: "Yes"      # Reuse processed subjects
  reuse_transformed: "Yes"    # Reuse transformed features
```

## 📈 Performance Tips

1. **Large Datasets**: Set `show_intermediate_results: "No"` and `show_intermediate_counts: "No"`
2. **Memory**: Adjust `driver_memory` and `executor_memory` based on data size
3. **Parallelism**: Use `shuffle_partitions: 8` for most workloads
4. **Caching**: Enable data reuse for iterative development
5. **Format**: Use `output_format: "ml"` for transformer compatibility

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add comprehensive tests
4. Ensure type checking passes (`mypy eeg_spark_etl/`)
5. Submit a pull request

## 📄 License

[Add your license information here]

## 🆘 Support

For issues and questions:
1. Check logs in `./logs/` and container output
2. Verify configuration with the unified config handler
3. Ensure data paths are accessible and formats are supported
4. Review transformer compatibility with your output format
5. Check memory allocation for your dataset size
