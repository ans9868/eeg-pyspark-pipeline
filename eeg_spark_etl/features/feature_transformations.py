"""
Feature transformations for EEG data using PySpark transformers.
"""

from typing import Any, Dict
from pyspark.sql import DataFrame

from .transformers.pipeline_transformer import FeaturePipeline


def transform_features(df: DataFrame, config: Dict[str, Any]) -> DataFrame:
    """
    Apply feature transformations to the DataFrame based on the config.
    
    This function uses the new transformer pipeline system to apply
    transformations in a modular and extensible way.
    
    Args:
        df: DataFrame containing extracted features
        config: Configuration dictionary with transformation settings
        
    Returns:
        DataFrame with transformed features
        
    Raises:
        ValueError: If transformation is not supported for the current format
    """
    print("🔄 Applying feature transformations...")
    
    # Check if transformations are needed
    transformation_config = config.get('feature_transformation', {})
    transformations = transformation_config.get('transformations', 'None')
    
    if transformations == 'None':
        print("ℹ️  No transformations configured - returning original data")
        return df
    
    print(f"🔧 Transformation configured: {transformations}")
    
    # Create and execute the transformation pipeline
    try:
        pipeline = FeaturePipeline(config)
        
        # For now, we'll transform all data together
        # In the future, this will support data leakage prevention
        transformed_df = pipeline.fit_transform(df)[0]
        
        print("✅ Feature transformations completed successfully")
        return transformed_df
        
    except Exception as e:
        print(f"❌ Error during feature transformation: {e}")
        raise
