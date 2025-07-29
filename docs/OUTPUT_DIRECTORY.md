# Output Directory Creation

The EEG Spark ETL pipeline now automatically creates output directories based on the configuration after checking mounted data and config validation.

## How It Works

### 1. **Configuration Structure**

The pipeline expects the following configuration structure:

```yaml
project:
  name: "your_project_name"
  output_dir: "./data"  # or any writable path
```

### 2. **Directory Creation Logic**

The pipeline creates the output directory structure as:
```
{output_dir}/{project_name}/
```

**Examples:**
- If `output_dir: "./data"` and `name: "eeg_analysis_v1"` → `./data/eeg_analysis_v1/`
- If `output_dir: "/results"` and `name: "test_project"` → `/results/test_project/`

### 3. **Integration with Main Pipeline**

The output directory creation happens in `main.py` after:
1. ✅ Config file loading
2. ✅ Mounted data validation
3. ✅ **Output directory creation** ← **NEW**
4. ✅ Spark session creation
5. ✅ Data processing

## Singularity/Docker Compatibility

### ✅ **Will Work With:**

1. **Writable Mount Points**: If you mount a writable directory:
   ```bash
   # Singularity
   singularity run -B /host/data:/container/data eeg_pipeline.sif
   
   # Docker
   docker run -v /host/data:/container/data eeg_pipeline
   ```

2. **Default Local Paths**: If using relative paths like `./data`:
   ```yaml
   project:
     name: "eeg_analysis"
     output_dir: "./data"  # Creates ./data/eeg_analysis/
   ```

3. **Absolute Container Paths**: If the container has writable directories:
   ```yaml
   project:
     name: "eeg_analysis"
     output_dir: "/tmp/results"  # Creates /tmp/results/eeg_analysis/
   ```

### ⚠️ **Potential Issues:**

1. **Read-only Mounts**: If the mount point is read-only:
   ```
   ❌ Permission denied: Cannot create directory /mounted/data/project_name
   Make sure the mount point is writable in Singularity/Docker
   ```

2. **Non-existent Parent Directories**: The pipeline creates parent directories automatically using `mkdir(parents=True, exist_ok=True)`.

3. **Permission Issues**: Ensure the container user has write permissions to the mount point.

## Error Handling

The pipeline includes robust error handling:

```python
try:
    output_path = create_output_directory(config)
except PermissionError:
    print("❌ Permission denied: Cannot create directory")
    print("   Make sure the mount point is writable in Singularity/Docker")
    return
except Exception as e:
    print(f"❌ Error creating output directory: {e}")
    return
```

## Best Practices for Container Deployments

### 1. **Mount Writable Directories**
```bash
# Good - writable mount
singularity run -B /host/output:/container/output eeg_pipeline.sif

# Bad - read-only mount
singularity run -B /host/data:/container/data:ro eeg_pipeline.sif
```

### 2. **Use Appropriate Output Paths**
```yaml
# Good - use mounted directory
project:
  name: "eeg_analysis_v1"
  output_dir: "/container/output"

# Also good - use relative path
project:
  name: "eeg_analysis_v1"
  output_dir: "./results"
```

### 3. **Check Permissions**
```bash
# Ensure the host directory is writable
chmod 755 /host/output
```

## Example Usage

### Config File (`config.yaml`)
```yaml
project:
  name: "eeg_analysis_v1"
  output_dir: "./data"
  experiment_type: "feature_extraction"
  artifact_removal: "ica"

data_input:
  groups:
    control: ["/data/control/*.edf"]
    patient: ["/data/patient/*.edf"]

pyspark:
  master: 4
  driver_memory: 4
  executor_memory: 4
  executor_cores: 2
  shuffle_partitions: 200
```

### Running the Pipeline
```bash
python main.py --config config.yaml
```

### Expected Output
```
🔧 Loading configuration from: config.yaml
📋 Configuration loaded successfully!
   Project: eeg_analysis_v1
   Output Directory: ./data
✅ Configuration loading complete!

🔍 Checking mounted data accessibility...
✅ All data paths are accessible!

📁 Creating output directory structure...
   Base directory: ./data
   Project name: eeg_analysis_v1
   Full path: ./data/eeg_analysis_v1
✅ Output directory created: ./data/eeg_analysis_v1

🚀 Building PySpark session...
...
```

## Future Enhancements

The output directory path is now available for use in:
- Saving processed DataFrames
- Storing feature files
- Writing logs and reports
- Creating intermediate data caches

This provides a clean, organized structure for all pipeline outputs! 🎉