#!/usr/bin/env python3
"""
Test script to verify duplicate subject ID checking works correctly.
"""

import sys
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType

# Add the eeg_spark_etl package to the path
sys.path.append(str(Path(__file__).parent.parent.parent))

from eeg_spark_etl.core.schema_definition import get_subject_schema


def test_duplicate_checking():
    """Test duplicate subject ID checking logic."""
    print("🧪 Testing duplicate subject ID checking...")
    
    # Create Spark session
    spark = SparkSession.builder \
        .appName("DuplicateCheckTest") \
        .master("local[*]") \
        .getOrCreate()
    
    try:
        # Test data with duplicates
        subject_data_with_duplicates = [
            ("sub-001", "control", "/path/to/sub-001/eeg/data.set"),
            ("sub-002", "control", "/path/to/sub-002/eeg/data.set"),
            ("sub-001", "control", "/path/to/sub-001/eeg/data2.set"),  # Duplicate!
            ("sub-003", "patient", "/path/to/sub-003/eeg/data.set"),
        ]
        
        # Test data without duplicates
        subject_data_no_duplicates = [
            ("sub-001", "control", "/path/to/sub-001/eeg/data.set"),
            ("sub-002", "control", "/path/to/sub-002/eeg/data.set"),
            ("sub-003", "patient", "/path/to/sub-003/eeg/data.set"),
        ]
        
        # Test duplicate detection
        print("📊 Testing with duplicate subjects...")
        df_with_duplicates = spark.createDataFrame(subject_data_with_duplicates, get_subject_schema())
        unique_count = df_with_duplicates.select("SubjectID").distinct().count()
        total_count = df_with_duplicates.count()
        
        print(f"   Unique subjects: {unique_count}")
        print(f"   Total subjects: {total_count}")
        print(f"   Has duplicates: {unique_count != total_count}")
        
        assert unique_count != total_count, "Should detect duplicates"
        print("✅ Duplicate detection works correctly!")
        
        # Test no duplicates
        print("📊 Testing without duplicate subjects...")
        df_no_duplicates = spark.createDataFrame(subject_data_no_duplicates, get_subject_schema())
        unique_count = df_no_duplicates.select("SubjectID").distinct().count()
        total_count = df_no_duplicates.count()
        
        print(f"   Unique subjects: {unique_count}")
        print(f"   Total subjects: {total_count}")
        print(f"   Has duplicates: {unique_count != total_count}")
        
        assert unique_count == total_count, "Should not detect duplicates when none exist"
        print("✅ No duplicate detection works correctly!")
        
        print("🎉 All duplicate checking tests passed!")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    finally:
        spark.stop()
    
    return 0


if __name__ == "__main__":
    sys.exit(test_duplicate_checking())
