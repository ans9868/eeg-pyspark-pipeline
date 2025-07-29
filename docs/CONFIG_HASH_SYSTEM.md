# Config Hash System

The EEG Spark ETL pipeline now includes a sophisticated config hash system to ensure reproducibility and prevent accidental reuse of outdated data.

## Overview

The system creates `.config_hash.txt` files in each output stage directory, containing SHA256 hashes of the relevant configuration parameters. This allows the pipeline to:

1. **Detect config changes** that would invalidate existing outputs
2. **Enable safe reuse** of existing results when configs match
3. **Ensure reproducibility** by tracking exactly what config was used
4. **Prevent data corruption** from using outdated cached results

## How It Works

### 1. **Hash Generation**

For each processing stage, the system creates a hash of relevant config keys:

```python
def hash_stage_config(config: Dict[str, Any], keys: List[str]) -> str:
    """Create a consistent hash of selected config keys."""
    relevant = {key: config.get(key) for key in keys}
    serialized = json.dumps(relevant, sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()
```

### 2. **Directory Structure**

The system creates hash files in each stage directory:

```
data/project_name/
├── raw/
│   └── .config_hash.txt          # Hash of data_input config
├── processed_features/
│   └── .config_hash.txt          # Hash of preprocessing + feature_extraction
├── transformed/
│   └── .config_hash.txt          # Hash of all relevant configs
└── config_YYYYMMDD_HHMMSS.yaml  # Full config backup
```

### 3. **Stage-Specific Config Keys**

Each stage tracks different config parameters:

- **Raw Data**: `["data_input"]`
- **Processed Features**: `["preprocessing", "feature_extraction"]`
- **Transformed Output**: `["preprocessing", "feature_extraction", "data_input"]`

## Configuration

### Reuse Flags

Add these to your config to control reuse behavior:

```yaml
data_input:
  reuse_raw: "Yes"                    # Reuse raw data processing
  reuse_processed_features: "Yes"      # Reuse processed features
  reuse_transformed: "Yes"             # Reuse transformed output
  groups:
    control: ["/data/control/*.edf"]
    patient: ["/data/patient/*.edf"]

preprocessing:
  window_size: 2
  sliding_window: 0.5

feature_extraction:
  method: "fft"
  features: ["power", "frequency"]
```

### Reuse Logic

The pipeline checks each stage:

```python
# Check if we can reuse existing output
if reuse_flag == "Yes":
    if config_matches(output_dir, stage, config, relevant_keys):
        print("✅ Config matches, reusing existing output")
        # Skip processing for this stage
    else:
        print("⚠️  Config mismatch detected, re-generating...")
        # Process this stage
```

## Example Scenarios

### Scenario 1: Safe Reuse

**Config unchanged** → Hash matches → Reuse existing output

```
✅ Config matches for processed_features, reusing existing output
🔄 Reusing existing processed features
```

### Scenario 2: Config Changed

**Config changed** → Hash differs → Regenerate output

```
⚠️  Config mismatch detected in processed_features. Re-generating...
🔄 Processing features (config changed or no existing output)
```

### Scenario 3: First Run

**No existing output** → No hash file → Process normally

```
🔄 Processing features (config changed or no existing output)
💾 Saved config hash for transformed: 099eb00b...
```

## Benefits

### 1. **Reproducibility**
- Exact config used for each run is recorded
- Hash files serve as immutable records
- Full config backups with timestamps

### 2. **Performance**
- Skip expensive processing when configs match
- Only regenerate what's necessary
- Significant time savings for large datasets

### 3. **Data Integrity**
- Prevents using outdated cached results
- Automatic detection of config changes
- Clear warnings when regeneration is needed

### 4. **Debugging**
- Easy to see what config was used for each output
- Hash files provide quick config comparison
- Full config backups for detailed analysis

## Hash File Format

Each `.config_hash.txt` file contains a single SHA256 hash:

```
099eb00bf2dfe38a1a5578d1ecec11ce609fdfef3b179b3d253bd8a697374247
```

The hash is generated from a JSON-serialized subset of the config, sorted for consistency.

## Error Handling

The system gracefully handles various error conditions:

- **Missing hash files**: Treated as "no existing output"
- **Permission errors**: Warns but continues processing
- **Corrupted hash files**: Falls back to regeneration
- **Invalid configs**: Clear error messages

## Best Practices

### 1. **Use Descriptive Project Names**
```yaml
project:
  name: "eeg_analysis_v1_alpha_band"  # Clear, descriptive name
```

### 2. **Enable Reuse for Development**
```yaml
data_input:
  reuse_processed_features: "Yes"  # Speed up development iterations
```

### 3. **Disable Reuse for Production**
```yaml
data_input:
  reuse_processed_features: "No"   # Ensure fresh processing
```

### 4. **Monitor Hash Changes**
Check hash files to understand what changed:
```bash
# Compare hashes between runs
diff data/project_v1/processed_features/.config_hash.txt \
     data/project_v2/processed_features/.config_hash.txt
```

## Integration with Existing Pipeline

The config hash system integrates seamlessly:

1. **After config validation** → Check existing hashes
2. **Before each stage** → Verify config matches
3. **After successful processing** → Save new hash
4. **Throughout pipeline** → Provide clear status messages

## Example Output

```
🔧 Loading configuration from: config.yaml
📋 Configuration loaded successfully!
✅ Configuration loading complete!

🔍 Checking mounted data accessibility...
✅ All data paths are accessible!

📁 Creating output directory structure...
✅ Output directory created: ./data/eeg_analysis_v1

📁 Creating stage directories...
   ✅ Created: ./data/eeg_analysis_v1/raw
   ✅ Created: ./data/eeg_analysis_v1/processed_features
   ✅ Created: ./data/eeg_analysis_v1/transformed

📋 Config copied to output directory:
   Source: config.yaml
   Destination: ./data/eeg_analysis_v1/config_20241201_143022.yaml

⚠️  Config mismatch detected in processed_features. Re-generating...
🔄 Processing features (config changed or no existing output)

🚀 Building PySpark session...
✅ PySpark session created successfully!

💾 Saved config hash for transformed: 099eb00b...
Total execution time: 45.23 seconds
```

This system ensures your pipeline is both efficient and reliable! 🎉