"""
EEG PySpark Pipeline Package

A distributed EEG data processing pipeline built with PySpark.
"""

__version__ = "0.1.0"
__author__ = "EEG Pipeline Team"

# Import main components for easy access
from .core.session_builder import get_spark_session
from .core.config_loader import load_config
from .processing.process_subjects import process_subjects

# Package-level exports
__all__ = [
    "get_spark_session",
    "load_config", 
    "process_subjects",
] 