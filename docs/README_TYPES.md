# Type Checking with MyPy

This project uses [mypy](https://mypy.readthedocs.io/) for static type checking to ensure code quality and catch potential type-related bugs early.

## Setup

### Install MyPy

```bash
pip install mypy
```

### Configuration

The project includes a `mypy.ini` configuration file with strict type checking settings:

- **Strict Mode**: All functions must have type annotations
- **No Untyped Defs**: Functions without type annotations are not allowed
- **No Implicit Optional**: Optional parameters must be explicitly typed
- **Warn Return Any**: Warns when functions return `Any` type
- **External Libraries**: Ignores missing imports for external libraries (PySpark, YAML, etc.)

## Running Type Checks

### Command Line

```bash
# Check all files
mypy main.py eeg_spark_etl/ --config-file mypy.ini

# Check with error codes
mypy main.py eeg_spark_etl/ --config-file mypy.ini --show-error-codes
```

### Using the Type Check Script

```bash
# Make sure the script is executable
chmod +x check_types.sh

# Run type checking
./check_types.sh
```

## Type Annotations Added

### Main Application (`main.py`)
- Added return type annotation: `def main() -> None:`
- Imported `NoReturn` from typing (though not used in this case)

### Core Components

#### `session_builder.py`
- Updated parameter type: `config: Dict[str, Any]`
- Return type: `-> SparkSession`

#### `config_loader.py`
- Return type: `-> Dict[str, Any]`
- Added `cast()` to handle YAML loading type safety

#### `data_io.py`
- All functions already had proper type annotations
- Parameters: `config: Dict[str, Any]`
- Return types: `-> bool`, `-> DataFrame`, `-> None`

### Processing Components

#### `process_subjects.py`
- Added imports: `Any, Dict, List`
- Parameter types: `spark: SparkSession, config: Dict[str, Any]`
- Return type: `-> DataFrame`
- Variable annotation: `subjects: List[str]`

#### `process_subject.py`
- Added imports: `Any, Dict, List`
- Parameter type: `subject_id: str`
- Return type: `-> List[Dict[str, Any]]`
- Variable annotation: `subject_data: List[Dict[str, Any]]`

#### `process_epoch.py`
- Added imports: `Any, Dict`
- Parameter type: `epoch_id: int`
- Return type: `-> Dict[str, Any]`
- Variable annotation: `dummy_data: Dict[str, Any]`

### Feature Components

#### `feature_transformations.py`
- Added imports: `Any, Dict`
- Parameter types: `df: DataFrame, config: Dict[str, Any]`
- Return type: `-> DataFrame`

#### `transforms.py`
- Already had proper type annotations

### Schema Components

#### `schema_definition.py`
- Added explicit imports instead of `*`
- Return types: `-> StructType`

### Package Files

#### `utils/__init__.py`
- Added type annotation: `__all__: List[str] = []`

## Benefits

1. **Early Bug Detection**: Catches type-related errors before runtime
2. **Better IDE Support**: Improved autocomplete and error highlighting
3. **Documentation**: Type annotations serve as inline documentation
4. **Refactoring Safety**: Makes refactoring safer by catching type mismatches
5. **Team Collaboration**: Clear interfaces between functions and modules

## Best Practices

1. **Always annotate function parameters and return types**
2. **Use specific types when possible** (e.g., `List[str]` instead of `List`)
3. **Use `Any` sparingly** - only when the type is truly unknown
4. **Use `cast()` when dealing with external libraries** that return `Any`
5. **Run type checks before committing** to catch issues early

## Integration with CI/CD

Consider adding mypy to your CI/CD pipeline:

```yaml
# Example GitHub Actions step
- name: Type Check
  run: |
    pip install mypy
    mypy main.py eeg_spark_etl/ --config-file mypy.ini
```

Or use the bash script:

```yaml
# Example GitHub Actions step using the script
- name: Type Check
  run: |
    pip install mypy
    chmod +x check_types.sh
    ./check_types.sh
```