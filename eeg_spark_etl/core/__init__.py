"""
Core infrastructure components for the EEG PySpark pipeline.

This module contains:
- Spark session management
- Configuration loading (now handled by unified config handler)
- Data I/O operations
- Schema definitions
"""

from .session_builder import get_spark_session
from .data_io import check_mounted_data
from .schema_definition import get_subject_schema, get_feature_schema

__all__ = [
    "get_spark_session",
    "check_mounted_data",
    "get_subject_schema",
    "get_feature_schema",
] 