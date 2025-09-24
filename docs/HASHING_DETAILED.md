# Config Hashing System - Detailed Explanation

## Overview

The config hashing system creates SHA256 hashes of relevant configuration parameters to detect changes and enable safe reuse of existing outputs. Here's how it works step by step.

## Core Functions

### 1. `hash_stage_config()` - Hash Generation

```python
def hash_stage_config(config: Dict[str, Any], keys: List[str]) -> str:
    """Create a consistent hash of selected config keys."""
    relevant = {key: config.get(key) for key in keys}
    serialized = json.dumps(relevant, sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()
```

**Step-by-step process:**

1. **Extract relevant keys**: Only the specified config keys are used
2. **JSON serialization**: Convert to JSON with sorted keys for consistency
3. **SHA256 hashing**: Create a 64-character hexadecimal hash
4. **Return hash**: Return the hash as a string

### 2. `config_matches()` - Hash Comparison

```python
def config_matches(output_dir: Path, stage: str, config: Dict[str, Any], keys: List[str]) -> bool:
    """Check if saved hash for a stage matches current config."""
    hash_file = output_dir / stage / ".config_hash.txt"
    if not hash_file.exists():
        return False
    saved_hash = hash_file.read_text().strip()
    current_hash = hash_stage_config(config, keys)
    return saved_hash == current_hash
```

**Step-by-step process:**

1. **Check hash file exists**: Look for `.config_hash.txt` in the stage directory
2. **Read saved hash**: Read the previously saved hash
3. **Generate current hash**: Create hash from current config
4. **Compare hashes**: Return True if they match, False otherwise

## Stage-Specific Config Keys

Each stage tracks different configuration parameters:

### **Raw Stage** (`raw/`)
```python
keys = ["data_input"]
```
**Tracks**: Data input configuration (file paths, groups, etc.)

### **Processed Subjects Stage** (`processed_subjects/`)
```python
keys = ["preprocessing", "feature_extraction"]
```
**Tracks**: Preprocessing and feature extraction settings

### **Transformed Stage** (`transformed/`)
```python
keys = ["preprocessing", "feature_extraction", "data_input"]
```
**Tracks**: All relevant configs for final output

## Example Walkthrough

### **Sample Config**
```yaml
project:
  name: "eeg_analysis"
  output_dir: "./data"

data_input:
  groups:
    control: ["/data/control/*.edf"]
    patient: ["/data/patient/*.edf"]
  reuse_processed_subjects: "Yes"

preprocessing:
  window_size: 2
  sliding_window: 0.5
  bands:
    Alpha: [8, 12]
    Beta: [12, 30]

feature_extraction:
  method: "Welch (default)"
  features: ["Band Power (per channel per band)"]
```

### **Step 1: Hash Generation for Processed Features**

```python
# Extract relevant keys
relevant = {
    "preprocessing": {
        "window_size": 2,
        "sliding_window": 0.5,
        "bands": {
            "Alpha": [8, 12],
            "Beta": [12, 30]
        }
    },
    "feature_extraction": {
        "method": "Welch (default)",
        "features": ["Band Power (per channel per band)"]
    }
}

# JSON serialization (with sorted keys)
serialized = json.dumps(relevant, sort_keys=True)
# Result: {"feature_extraction": {"features": ["Band Power (per channel per band)"], "method": "Welch (default)"}, "preprocessing": {"bands": {"Alpha": [8, 12], "Beta": [12, 30]}, "sliding_window": 0.5, "window_size": 2}}

# SHA256 hashing
hash_val = hashlib.sha256(serialized.encode()).hexdigest()
# Result: "099eb00bf2dfe38a1a5578d1ecec11ce609fdfef3b179b3d253bd8a697374247"
```

### **Step 2: Hash File Storage**

The hash is saved to:
```
data/eeg_analysis/processed_subjects/.config_hash.txt
```

Content:
```
099eb00bf2dfe38a1a5578d1ecec11ce609fdfef3b179b3d253bd8a697374247
```

### **Step 3: Hash Comparison**

When the pipeline runs again:

1. **Read saved hash**: `099eb00bf2dfe38a1a5578d1ecec11ce609fdfef3b179b3d253bd8a697374247`
2. **Generate current hash**: Same process as above
3. **Compare**: If they match → reuse, if different → regenerate

## Hash Changes Examples

### **Example 1: Window Size Changed**
```yaml
# Original config
preprocessing:
  window_size: 2  # Hash: 099eb00b...

# Changed config  
preprocessing:
  window_size: 1  # Hash: a1b2c3d4... (different!)
```

**Result**: Hash differs → Regenerate processed features

### **Example 2: Feature Method Changed**
```yaml
# Original config
feature_extraction:
  method: "Welch (default)"  # Hash: 099eb00b...

# Changed config
feature_extraction:
  method: "Multitaper (slower, more precise)"  # Hash: x9y8z7w6... (different!)
```

**Result**: Hash differs → Regenerate processed features

### **Example 3: Unrelated Change**
```yaml
# Original config
project:
  name: "eeg_analysis"  # Not tracked by processed_subjects stage

# Changed config
project:
  name: "eeg_analysis_v2"  # Still Hash: 099eb00b... (same!)
```

**Result**: Hash matches → Reuse processed features

## Directory Structure

```
data/project_name/
├── raw/
│   └── .config_hash.txt          # Hash of data_input only
├── processed_subjects/
│   └── .config_hash.txt          # Hash of preprocessing + feature_extraction
├── transformed/
│   └── .config_hash.txt          # Hash of all relevant configs
└── config_YYYYMMDD_HHMMSS.yaml  # Full config backup
```

## Hash Properties

### **Consistency**
- **Sorted keys**: `json.dumps(..., sort_keys=True)` ensures consistent ordering
- **Deterministic**: Same input always produces same hash
- **Reproducible**: Hash can be recreated from config

### **Sensitivity**
- **Any change**: Even a single character change produces different hash
- **Nested changes**: Changes in nested dictionaries are detected
- **Order independent**: Hash doesn't depend on key order

### **Security**
- **SHA256**: Cryptographically secure hash function
- **Collision resistant**: Extremely unlikely for different configs to produce same hash
- **One-way**: Cannot reverse hash to get original config

## Debugging Hashes

### **View Hash Contents**
```bash
# Check what config was used
cat data/project_name/processed_subjects/.config_hash.txt
# Output: 099eb00bf2dfe38a1a5578d1ecec11ce609fdfef3b179b3d253bd8a697374247
```

### **Compare Hashes**
```bash
# Compare between projects
diff data/project_v1/processed_subjects/.config_hash.txt \
     data/project_v2/processed_subjects/.config_hash.txt
```

### **Manual Hash Generation**
```python
import json
import hashlib

config = {
    "preprocessing": {"window_size": 2},
    "feature_extraction": {"method": "Welch"}
}

relevant = {key: config.get(key) for key in ["preprocessing", "feature_extraction"]}
serialized = json.dumps(relevant, sort_keys=True)
hash_val = hashlib.sha256(serialized.encode()).hexdigest()
print(f"Hash: {hash_val}")
```

## Benefits

1. **Performance**: Skip expensive processing when configs match
2. **Reproducibility**: Exact config used is recorded
3. **Data Integrity**: Prevent using outdated cached results
4. **Debugging**: Easy to see what config was used for each output
5. **Automation**: No manual intervention needed for reuse decisions

This system ensures your pipeline is both efficient and reliable! 🎉 