"""
Feature transformations for EEG data using PySpark transformers.
"""

from typing import Any, Dict, Union
from pyspark.sql import DataFrame

from .transformers.pipeline_transformer import FeaturePipeline

# Import UnifiedConfigHandler for type hints
try:
    from config_handler import UnifiedConfigHandler
except ImportError:
    # Fallback for when config_handler is not available
    UnifiedConfigHandler = None


def transform_features(df: DataFrame, config: 'UnifiedConfigHandler', fold_idx: int = None, lpso_folds: list = None) -> tuple[DataFrame, DataFrame]:
    """
    Apply feature transformations to the DataFrame based on the config.

    This function uses the new transformer pipeline system to apply
    transformations in a modular and extensible way.

    Args:
        df: DataFrame containing extracted features
        config: UnifiedConfigHandler instance
        fold_idx: Index of the current LPSO fold (for LPSO processing)
        lpso_folds: List of test subject paths for each fold (for LPSO processing)

    Returns:
        Tuple of (transformed_train_df, transformed_test_df)

    Raises:
        ValueError: If transformation is not supported for the current format
    """
    print("🔄 Applying feature transformations...")

    # Use UnifiedConfigHandler
    print("✅ transform_features: Using UnifiedConfigHandler")
    transformations = config.transform_features_flag

    if transformations == 'None' or (isinstance(transformations, list) and transformations == ['None']):
        print("ℹ️  No transformations configured - returning original data")
        return df, df

    print(f"🔧 Transformation configured: {transformations}")
    
    # Create and execute the transformation pipeline
    try:
        pipeline = FeaturePipeline(config)
        
        # Update LPSO fold if provided
        if fold_idx is not None and lpso_folds is not None:
            print(f"🎯 Updating pipeline for LPSO fold {fold_idx + 1}...")
            pipeline.update_lpso_fold(fold_idx, lpso_folds)
        
        # Transform data with proper train/test splitting
        transformed_train_df, transformed_test_df = pipeline.fit_transform(df)
        
        # Clean up pipeline cache to prevent memory buildup
        pipeline.cleanup_cache()
        
        print("✅ Feature transformations completed successfully")
        return transformed_train_df, transformed_test_df
        
    except Exception as e:
        print(f"❌ Error during feature transformation: {e}")
        raise
