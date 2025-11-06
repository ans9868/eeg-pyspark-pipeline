"""
ML Utilities - Functions for machine learning preprocessing in the EEG PySpark pipeline.

This module contains utility functions for ML-specific operations like label encoding,
class balancing, and other preprocessing tasks.
"""

from typing import Any, Dict, Union
from pyspark.sql import DataFrame
from pyspark.ml.feature import StringIndexer

# Import UnifiedConfigHandler for type hints
try:
    from config_handler import UnifiedConfigHandler
except ImportError:
    # Fallback for when config_handler is not available
    UnifiedConfigHandler = None


def encode_groups_to_labels(df: DataFrame, config: 'UnifiedConfigHandler', show_intermediate_counts: bool = False) -> DataFrame:
    """
    Encode group column to numeric labels for ML training using Spark's StringIndexer.
    
    Args:
        df: DataFrame with potential 'Group' and 'label' columns
        config: UnifiedConfigHandler
        show_intermediate_counts: Whether to show label distribution counts
        
    Returns:
        DataFrame with 'label' column (either existing or newly created)
        
    Raises:
        ValueError: If neither 'Group' nor 'label' column found for ML Classification
    """
    print("🔄 Checking for group/label encoding requirements...")
    
    # Get experiment type to determine label strategy
    experiment_type = config.experiment_type
    print(f"   🔬 Experiment type: {experiment_type}")
    
    # Check which columns exist
    has_group = "Group" in df.columns
    has_subject_id = "SubjectID" in df.columns
    has_label = "label" in df.columns
    
    if has_label:
        print("   ✅ Label column already exists, no Group column - returning DataFrame as-is")
        # Add debugging to check label distribution
        if show_intermediate_counts:
            label_counts = df.groupBy("label").count().orderBy("label")
            print(f"   📊 Existing label distribution:")
            for row in label_counts.collect():
                print(f"      Label {row['label']}: {row['count']} samples")
        return df
    elif config.experiment_type == "ML Classification":
        if not has_group:
            print("   ❌ ERROR: Neither 'Group' nor 'label' column found in DataFrame")
            print(f"   📋 Available columns: {df.columns}")
            raise ValueError("DataFrame must contain either 'Group' column for encoding or 'label' column for ML training")
        
        print("   🔄 Group column found, no label column - encoding groups to labels...")
        # Create StringIndexer with alphabetical ascending order
        string_indexer = StringIndexer(
            inputCol="Group", 
            outputCol="label",
            stringOrderType="alphabetAsc",  # Alphabetical ascending order
            handleInvalid="error"  # Throw error for unseen groups
        )
        
        # Fit the indexer on the data
        print("   🔧 Fitting StringIndexer on group data...")
        
        # # Break UDF lineage before fit to avoid Python worker crashes
        # # StringIndexer.fit() scans all partitions - if DataFrame has UDF references in lineage, it can crash
        # # Use select to create a fresh DataFrame without UDF references
        # print("   🔄 Breaking UDF lineage before StringIndexer.fit()...")
        # df_for_fit = df.select("*")  # Creates fresh DataFrame, breaking UDF lineage
        # df_for_fit.rdd.setName("df_for_stringindexer_fit")
        
        # # Repartition before fit to handle large datasets with many partitions
        # from pyspark.sql import SparkSession
        # spark = SparkSession.getActiveSession()
        # if spark:
        #     current_partitions = df_for_fit.rdd.getNumPartitions()
        #     target_partitions = min(spark.sparkContext.defaultParallelism * 2, max(8, current_partitions // 2))
            
        #     if current_partitions > spark.sparkContext.defaultParallelism * 3:
        #         print(f"   🔄 Repartitioning activated: {current_partitions} → {target_partitions} partitions before StringIndexer.fit()...")
        #         df_for_fit = df_for_fit.repartition(target_partitions)
        #         print(f"   ✅ Repartitioned successfully")
        
        # indexer_model = string_indexer.fit(df_for_fit)
        
        # Transform the data to add labels
        df_with_labels = indexer_model.transform(df)
        
        # Get the mapping for display
        labels = indexer_model.labels
        label_mapping = {group: idx for idx, group in enumerate(labels)}
        
        print(f"   ✅ Encoded {len(labels)} groups to labels: {label_mapping}")
        print(f"   📊 Label distribution:")
        
        # Show label distribution
        if show_intermediate_counts:
            label_counts = df_with_labels.groupBy("label", "Group").count().orderBy("label")
            for row in label_counts.collect():
                print(f"      Label {row['label']} ({row['Group']}): {row['count']} samples")
        
        # df_with_labels = df_with_labels.drop("Group") # kept for analytics for graphs/datascience
        return df_with_labels
    
    elif config.experiment_type == "ML Fingerprinting":
        if not has_subject_id:
            print("   ❌ ERROR: SubjectID column not found for ML Fingerprinting")
            print(f"   📋 Available columns: {df.columns}")
            raise ValueError("DataFrame must contain 'SubjectID' column for ML Fingerprinting")
        
        print("   🔄 ML Fingerprinting detected - encoding SubjectID to labels...")
        # Create StringIndexer for SubjectID
        string_indexer = StringIndexer(
            inputCol="SubjectID", 
            outputCol="label",
            stringOrderType="alphabetAsc",  # Alphabetical ascending order
            handleInvalid="error"  # Throw error for unseen subjects
        )
        
        # Fit the indexer on the data
        print("   🔧 Fitting StringIndexer on SubjectID data...")
        
        # Break UDF lineage before fit to avoid Python worker crashes
        # StringIndexer.fit() scans all partitions - if DataFrame has UDF references in lineage, it can crash
        # Use select to create a fresh DataFrame without UDF references
        print("   🔄 Breaking UDF lineage before StringIndexer.fit()...")
        df_for_fit = df.select("*")  # Creates fresh DataFrame, breaking UDF lineage
        df_for_fit.rdd.setName("df_for_stringindexer_fit_subjectid")
        
        # Repartition before fit to handle large datasets with many partitions
        from pyspark.sql import SparkSession
        spark = SparkSession.getActiveSession()
        if spark:
            current_partitions = df_for_fit.rdd.getNumPartitions()
            target_partitions = min(spark.sparkContext.defaultParallelism * 2, max(8, current_partitions // 2))
            
            if current_partitions > spark.sparkContext.defaultParallelism * 3:
                print(f"   🔄 Repartitioning activated: {current_partitions} → {target_partitions} partitions before StringIndexer.fit()...")
                df_for_fit = df_for_fit.repartition(target_partitions)
                print(f"   ✅ Repartitioned successfully")
        
        indexer_model = string_indexer.fit(df_for_fit)
        
        # Transform the data to add labels
        df_with_labels = indexer_model.transform(df)
        
        # Get the mapping for display
        labels = indexer_model.labels
        label_mapping = {subject: idx for idx, subject in enumerate(labels)}
        
        print(f"   ✅ Encoded {len(labels)} subjects to labels for fingerprinting")
        print(f"   📊 Subject-to-label mapping (first 5): {dict(list(label_mapping.items())[:5])}")
        
        # Show label distribution
        if show_intermediate_counts:
            label_counts = df_with_labels.groupBy("label", "SubjectID").count().orderBy("label")
            print(f"   📊 Subject label distribution (first 10):")
            for row in label_counts.limit(10).collect():
                print(f"      Label {row['label']} ({row['SubjectID']}): {row['count']} samples")
        
        return df_with_labels
    
    else:
        # Analysis mode - no label encoding needed
        print("   ℹ️  Analysis mode - no label encoding required")
        return df


def validate_label_distribution(df: DataFrame, label_col: str = "label", show_counts: bool = True) -> Dict[str, Any]:
    """
    Validate and analyze the distribution of labels in the DataFrame.
    
    Args:
        df: DataFrame containing the label column
        label_col: Name of the label column (default: "label")
        show_counts: Whether to print label counts (default: True)
        
    Returns:
        Dictionary containing label distribution statistics
    """
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found in DataFrame")
    
    # Get label counts
    label_counts = df.groupBy(label_col).count().collect()
    
    # Convert to dictionary
    distribution = {row[label_col]: row['count'] for row in label_counts}
    
    # Calculate statistics
    total_samples = sum(distribution.values())
    num_classes = len(distribution)
    
    # Calculate class balance
    if num_classes > 0:
        min_count = min(distribution.values())
        max_count = max(distribution.values())
        balance_ratio = min_count / max_count if max_count > 0 else 0.0
    else:
        min_count = max_count = balance_ratio = 0.0
    
    # Print results if requested
    if show_counts:
        print(f"📊 Label Distribution Analysis:")
        print(f"   Total samples: {total_samples}")
        print(f"   Number of classes: {num_classes}")
        print(f"   Class balance ratio: {balance_ratio:.3f}")
        print(f"   Label counts:")
        for label, count in sorted(distribution.items()):
            percentage = (count / total_samples) * 100 if total_samples > 0 else 0
            print(f"     {label}: {count} ({percentage:.1f}%)")
    
    return {
        "distribution": distribution,
        "total_samples": total_samples,
        "num_classes": num_classes,
        "min_count": min_count,
        "max_count": max_count,
        "balance_ratio": balance_ratio
    }


