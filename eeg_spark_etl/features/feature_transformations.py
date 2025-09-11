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


def transform_features(df: DataFrame, config: Union['UnifiedConfigHandler', Dict[str, Any]], fold_idx: int = None, loso_folds: list = None) -> tuple[DataFrame, DataFrame]:
    """
    Apply feature transformations to the DataFrame based on the config.

    This function uses the new transformer pipeline system to apply
    transformations in a modular and extensible way.

    Args:
        df: DataFrame containing extracted features
        config: UnifiedConfigHandler instance or legacy configuration dictionary
        fold_idx: Index of the current LOSO fold (for LOSO processing)
        loso_folds: List of test subject paths for each fold (for LOSO processing)

    Returns:
        Tuple of (transformed_train_df, transformed_test_df)

    Raises:
        ValueError: If transformation is not supported for the current format
    """
    print("🔄 Applying feature transformations...")

    # Handle both UnifiedConfigHandler and legacy dict for backward compatibility
    if hasattr(config, 'transform_features_flag'):
        # It's a UnifiedConfigHandler
        print("✅ transform_features: Using UnifiedConfigHandler")
        transformations = config.transform_features_flag
    else:
        # It's a legacy dict
        print("⚠️  transform_features: Using legacy config dict (consider upgrading to UnifiedConfigHandler)")
        transformation_config = config.get('feature_transformation', {})
        transformations = transformation_config.get('transformations', 'None')

    if transformations == 'None' or (isinstance(transformations, list) and transformations == ['None']):
        print("ℹ️  No transformations configured - returning original data")
        return df, df

    print(f"🔧 Transformation configured: {transformations}")
    
    # Create and execute the transformation pipeline
    try:
        pipeline = FeaturePipeline(config)
        
        # Update LOSO fold if provided
        if fold_idx is not None and loso_folds is not None:
            print(f"🎯 Updating pipeline for LOSO fold {fold_idx + 1}...")
            pipeline.update_loso_fold(fold_idx, loso_folds)
        
        # Transform data with proper train/test splitting
        transformed_train_df, transformed_test_df = pipeline.fit_transform(df)
        
        # Clean up pipeline cache to prevent memory buildup
        pipeline.cleanup_cache()
        
        print("✅ Feature transformations completed successfully")
        return transformed_train_df, transformed_test_df
        
    except Exception as e:
        print(f"❌ Error during feature transformation: {e}")
        raise
