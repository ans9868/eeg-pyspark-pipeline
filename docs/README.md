# EEG PySpark Pipeline

A comprehensive EEG data processing pipeline using PySpark for scalable feature extraction and machine learning preprocessing.

## 🏗️ Project Structure

```
eeg-pyspark-pipeline/
├── eeg_spark_etl/                    # Core PySpark ETL modules
│   ├── core/                         # Core functionality
│   │   ├── data_io.py               # Data loading/saving utilities
│   │   ├── schema_definition.py     # DataFrame schema definitions
│   │   └── session_builder.py       # Spark session configuration
│   ├── features/                     # Feature processing
│   │   └── feature_transformations.py # PCA, scaling, etc.
│   └── processing/                   # Data processing modules
│       ├── process_epoch.py         # Individual epoch processing
│       ├── process_subject.py       # Subject-level processing
│       └── process_subjects.py      # Multi-subject orchestration
├── config/                           # Configuration files
│   ├── spark/                       # Spark configuration files
│   └── *.yaml                       # User configuration files
├── data/                            # Output data directory
├── logs/                            # Processing logs
│   └── spark-events/               # Spark event logs
├── containers/                      # Container files (Singularity .sif)
├── tests/                          # Test files
├── docs/                           # Documentation
├── main.py                         # Main pipeline entry point
├── start-pipeline.py               # Pipeline launcher
├── config-maker.py                 # Interactive config generator
├── Dockerfile                      # Docker container definition
├── entrypoint.sh                   # Container entry script
├── setup.py                        # Package setup
├── requirements/                    # Python dependencies
│   ├── base.txt
│   ├── dev.txt
│   └── prod.txt
└── README.md                       # This file
```

## 🚀 Quick Start

### 1. Generate Configuration
```bash
python config-maker.py
```
This interactive tool will guide you through creating a configuration file.

### 2. Run Pipeline
```bash
python start-pipeline.py [config_file.yaml]
```

## 📋 Features

### **Data Processing**
- **EEG Data Loading**: Support for .set and .fif files
- **Epoch Creation**: Configurable window sizes and sliding windows
- **Artifact Removal**: ICA and annotation-based rejection
- **Frequency Band Analysis**: Delta, Theta, Alpha, Beta, Gamma bands
- **PSD Computation**: Welch and multitaper methods
- **Feature Extraction**: Band power per channel/band combinations

### **Scalable Processing**
- **PySpark Integration**: Distributed processing for large datasets
- **Memory Management**: Configurable driver/executor memory
- **Partitioning**: Optimized shuffle partitions
- **Caching**: Intelligent data reuse and caching

### **Deployment Options**
- **Docker**: Local development and testing
- **Singularity**: HPC cluster deployment
- **SLURM Integration**: Job scheduling for HPC
- **Port Mapping**: Spark UI access (4040)

### **Configuration Management**
- **Interactive Setup**: `config-maker.py` for easy configuration
- **Verbosity Controls**: Performance optimization for large datasets
- **Data Reuse**: Configurable caching at each stage
- **Output Control**: Flexible saving options

## ⚙️ Configuration

### **Verbosity Settings**
```yaml
feature_extraction:
  show_intermediate_results: 'No'  # DataFrame previews
  show_intermediate_counts: 'No'   # Row count displays
```

### **Processing Settings**
```yaml
preprocessing:
  bands:
    Alpha: [8, 12]
    Beta: [12, 30]
  window_size: 3.0
  sliding_window: 0.5
  normalize_psd: 'Yes'
```

### **Deployment Settings**
```yaml
project:
  deployment_method: "Docker"  # or "Singularity with Slurm"
  output_dir: "./data"
```

## 🔧 Performance Optimization

### **Large Dataset Recommendations**
- Set `show_intermediate_results: 'No'`
- Set `show_intermediate_counts: 'No'`
- Use appropriate memory settings for your cluster
- Enable data reuse where possible

### **HPC Best Practices**
- Use Singularity containers for consistency
- Configure SLURM resources appropriately
- Use scratch directories for temporary data
- Monitor Spark UI for performance tuning

## 📊 Output Schema

The pipeline produces DataFrames with the following schema:
```python
StructType([
    StructField("SubjectID", StringType(), False),
    StructField("EpochID", StringType(), False),
    StructField("Electrode", StringType(), False),
    StructField("WaveBand", StringType(), False),
    StructField("FeatureName", StringType(), False),
    StructField("FeatureValue", DoubleType(), False),
    StructField("table_type", StringType(), False)
])
```

## 🐳 Container Support

### **Docker**
```bash
docker run --rm -v $(pwd)/data:/app/data nour333/eeg-spark-pipeline:latest
```

### **Singularity**
```bash
singularity run --bind ./data:/app/data containers/eeg-pyspark-pipeline.sif
```

## 🔍 Monitoring

### **Spark UI Access**
- **Local**: http://localhost:4040
- **HPC**: SSH tunnel to compute node port 4040

### **Log Files**
- **SLURM**: `./containers/*.out` and `./containers/*.err`
- **Spark**: `./logs/spark-events/`
- **Application**: Console output with progress indicators

## 🧪 Testing

```bash
# Run tests
python run_all_tests.py

# Type checking
mypy eeg_spark_etl/

# Linting
flake8 eeg_spark_etl/
```

## 📈 Performance Tips

1. **Memory Configuration**: Adjust driver/executor memory based on data size
2. **Partitioning**: Use appropriate shuffle partitions (default: 8)
3. **Caching**: Enable data reuse for repeated runs
4. **Verbosity**: Disable intermediate displays for large datasets
5. **Container Resources**: Allocate sufficient CPU/memory for containers

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

[Add your license information here]

## 🆘 Support

For issues and questions:
1. Check the logs in `./logs/` and `./containers/`
2. Review configuration settings
3. Verify data file paths and formats
4. Check container resource allocation

