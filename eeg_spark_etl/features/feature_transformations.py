"""
Feature transformations for EEG data using PySpark transformers.
"""

from typing import Any, Dict, Tuple
from pyspark.sql import DataFrame

from .transformers.pipeline_transformer import FeaturePipeline


def transform_features(df: DataFrame, config: Dict[str, Any]) -> Tuple[DataFrame, DataFrame]:
    """
    Apply feature transformations to the DataFrame based on the config.
    
    This function uses the new transformer pipeline system to apply
    transformations in a modular and extensible way with proper train/test splitting.
    
    Args:
        df: DataFrame containing extracted features
        config: Configuration dictionary with transformation settings
        
    Returns:
        Tuple of (transformed_train_df, transformed_test_df)
        
    Raises:
        ValueError: If transformation is not supported for the current format
    """
    print("🔄 Applying feature transformations...")
    
    # Check if transformations are needed
    transformation_config = config.get('feature_transformation', {})
    transformations = transformation_config.get('transformations', 'None')
    
    if transformations == 'None':
        print("ℹ️  No transformations configured - returning original data")
        return df, None
    
    print(f"🔧 Transformation configured: {transformations}")
    
    # Create and execute the transformation pipeline
    try:
        pipeline = FeaturePipeline(config)
        
        # Use fit_transform to handle train/test splits properly
        transformed_train_df, transformed_test_df = pipeline.fit_transform(df)
        
        # Cache the results to avoid recomputation during count operations
        transformed_train_df = transformed_train_df.cache()
        transformed_test_df = transformed_test_df.cache()
        
        print("✅ Feature transformations completed successfully")
        print(f"   📊 Train samples: {transformed_train_df.count()}")
        print(f"   📊 Test samples: {transformed_test_df.count()}")
        
        # Note: DataFrames are cached and will be unpersisted by the caller
        return transformed_train_df, transformed_test_df
        
    except Exception as e:
        print(f"❌ Error during feature transformation: {e}")
        raise
