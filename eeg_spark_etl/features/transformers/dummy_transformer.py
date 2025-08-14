"""
Dummy transformer that adds +1 to each feature value.
This is a simple example transformer using UDFs.
"""

from typing import Any, Dict, List
from pyspark.sql import DataFrame
from pyspark.sql.functions import udf, col
from pyspark.sql.types import DoubleType

from .base_transformer import BaseTransformer


class DummyTransformer(BaseTransformer):
    """
    Dummy transformer that adds +1 to each feature value.
    
    This transformer demonstrates the use of UDFs for feature transformations.
    It's currently only supported for ML format (wide table).
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the dummy transformer.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.feature_cols = None
        
        # Validate that we're using ML format
        self._validate_format()
    
    def _validate_format(self):
        """Validate that we're using ML format (analysis not supported yet)."""
        output_format = self.config.get('feature_extraction', {}).get('output_format', 'analysis')
        
        if output_format == 'analysis':
            raise ValueError(
                "❌ DummyTransformer is not yet supported for 'analysis' format. "
                "Please use 'ml' format or perform transformations manually in PySpark. "
                "Analysis format support will be added in future versions."
            )
    
    def fit(self, train_df: DataFrame) -> 'DummyTransformer':
        """
        Fit the transformer (for dummy transformer, just identify feature columns).
        
        Args:
            train_df: Training DataFrame
            
        Returns:
            Self for method chaining
        """
        # Identify feature columns (exclude metadata columns)
        exclude_cols = ['SubjectID', 'EpochID', 'label']
        self.feature_cols = [col for col in train_df.columns if col not in exclude_cols]
        
        print(f"🔧 DummyTransformer fitted on {len(self.feature_cols)} feature columns")
        self.is_fitted = True
        
        return self
    
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform the data by adding +1 to each feature value.
        
        Args:
            df: DataFrame to transform
            
        Returns:
            Transformed DataFrame
        """
        if not self.is_fitted:
            raise ValueError("Transformer must be fitted before calling transform()")
        
        if self.feature_cols is None:
            raise ValueError("No feature columns identified during fitting")
        
        # Create UDF for adding +1
        def add_one_udf():
            @udf(returnType=DoubleType())
            def add_one(value):
                """Add +1 to the input value."""
                if value is not None:
                    return float(value) + 1.0
                return None
            return add_one
        
        add_one = add_one_udf()
        
        # Apply transformation to each feature column
        transformed_df = df
        for feature_col in self.feature_cols:
            transformed_df = transformed_df.withColumn(
                feature_col, 
                add_one(col(feature_col))
            )
        
        print(f"✅ DummyTransformer applied (+1) to {len(self.feature_cols)} feature columns")
        
        return transformed_df
    
    def validate_config(self) -> bool:
        """
        Validate the configuration for dummy transformer.
        
        Returns:
            True if configuration is valid
        """
        # Check that transformation is enabled
        transformation_config = self.config.get('feature_transformation', {})
        transformations = transformation_config.get('transformations', 'None')
        
        if transformations == 'None':
            return False
            
        # Check that it's the dummy transformation
        if 'Dummy (+1)' not in transformations:
            return False
            
        return True
