"""
Pipeline transformer that orchestrates multiple transformers.
"""

from typing import Any, Dict, List
from pyspark.sql import DataFrame

from .base_transformer import BaseTransformer
from .dummy_transformer import DummyTransformer
from .minmax_transformer import MinMaxTransformer


class FeaturePipeline(BaseTransformer):
    """
    Pipeline that orchestrates multiple transformers.
    
    This class builds a pipeline of transformers based on the configuration
    and applies them in sequence.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the feature pipeline.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.transformers: List[BaseTransformer] = []
        self._build_pipeline()
    
    def _build_pipeline(self):
        """Build transformer pipeline from configuration."""
        transformation_config = self.config.get('feature_transformation', {})
        transformations = transformation_config.get('transformations', 'None')
        
        if transformations == 'None':
            print("ℹ️  No transformations configured - returning original data")
            return
        
        print(f"🔧 Building transformation pipeline for: {transformations}")
        
        # Parse transformation string and create appropriate transformers
        if 'Dummy (+1)' in transformations:
            print("   ➕ Adding DummyTransformer (+1)")
            self.transformers.append(DummyTransformer(self.config))
        
        if 'MinMax scaler' in transformations:
            print("   📊 Adding MinMaxTransformer")
            self.transformers.append(MinMaxTransformer(self.config))
        
        if not self.transformers:
            print(f"⚠️  Unknown transformation: {transformations}")
            print("   Available transformations: 'Dummy (+1)', 'MinMax scaler'")
            raise ValueError(f"Unknown transformation: {transformations}")
    
    def fit(self, train_df: DataFrame) -> 'FeaturePipeline':
        """
        Fit all transformers in the pipeline.
        
        Args:
            train_df: Training DataFrame
            
        Returns:
            Self for method chaining
        """
        if not self.transformers:
            print("ℹ️  No transformers in pipeline - skipping fit")
            self.is_fitted = True
            return self
        
        print(f"🔧 Fitting {len(self.transformers)} transformers...")
        
        # Fit each transformer in sequence
        for i, transformer in enumerate(self.transformers):
            print(f"   [{i+1}/{len(self.transformers)}] Fitting {transformer.__class__.__name__}")
            transformer.fit(train_df)
        
        self.is_fitted = True
        print("✅ All transformers fitted successfully")
        
        return self
    
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform data through all transformers in the pipeline.
        
        Args:
            df: DataFrame to transform
            
        Returns:
            Transformed DataFrame
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before calling transform()")
        
        if not self.transformers:
            print("ℹ️  No transformers in pipeline - returning original data")
            return df
        
        print(f"🔄 Transforming data through {len(self.transformers)} transformers...")
        
        # Apply each transformer in sequence
        transformed_df = df
        for i, transformer in enumerate(self.transformers):
            print(f"   [{i+1}/{len(self.transformers)}] Applying {transformer.__class__.__name__}")
            transformed_df = transformer.transform(transformed_df)
        
        print("✅ Pipeline transformation completed")
        
        return transformed_df
    
    def validate_config(self) -> bool:
        """
        Validate the configuration for the pipeline.
        
        Returns:
            True if configuration is valid
        """
        # Validate each transformer in the pipeline
        for transformer in self.transformers:
            if not transformer.validate_config():
                return False
        
        return True
