"""
Dummy transformer that adds +1 to each feature value.
This is a simple example transformer using UDFs.
"""

from typing import Any, Dict, List, Set
from pyspark.sql import DataFrame
from pyspark.sql.functions import udf, col, when
from pyspark.sql.types import DoubleType

from .base_transformer import BaseTransformer


class DummyTransformer(BaseTransformer):
    """
    Dummy transformer that adds +1 to each feature value.
    
    This transformer demonstrates the use of UDFs for feature transformations.
    It's currently only supported for ML format (wide table).
    
    NEW: Only applies +1 to subjects that were used during fitting (train subjects).
    Test subjects remain unchanged to demonstrate proper train/test split.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the dummy transformer.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.feature_cols = None
        self.train_subjects_used_in_fit: Set[str] = set()  # Track subjects used during fitting
        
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
        Fit the transformer (for dummy transformer, just identify feature columns and track train subjects).
        
        Args:
            train_df: Training DataFrame
            
        Returns:
            Self for method chaining
        """
        # Use split manager to ensure we're only fitting on train data
        if self.split_manager is not None:
            # Filter to only train subjects if split manager is available
            from pyspark.sql.functions import col
            train_subjects = self.split_manager.get_train_subjects()
            if train_subjects:
                train_df = train_df.filter(col("SubjectID").isin(list(train_subjects)))
                print(f"🔧 DummyTransformer: Filtered to {train_df.count()} train samples for fitting")
        
        # Track which subjects were actually used during fitting
        if train_df.count() > 0:
            self.train_subjects_used_in_fit = set(train_df.select("SubjectID").distinct().rdd.flatMap(lambda x: x).collect())
            print(f"🔧 DummyTransformer: Tracked {len(self.train_subjects_used_in_fit)} train subjects for +1 transformation")
        
        # Identify feature columns (exclude metadata columns)
        exclude_cols = ['SubjectID', 'EpochID', 'label']
        self.feature_cols = [col for col in train_df.columns if col not in exclude_cols]
        
        print(f"🔧 DummyTransformer fitted on {len(self.feature_cols)} feature columns")
        self.is_fitted = True
        
        return self
    
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform the data by adding +1 to each feature value for train subjects only.
        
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
            # Only apply +1 to subjects that were used during fitting (train subjects)
            # Test subjects remain unchanged
            transformed_df = transformed_df.withColumn(
                feature_col, 
                when(col("SubjectID").isin(list(self.train_subjects_used_in_fit)), 
                     add_one(col(feature_col)))
                .otherwise(col(feature_col))  # Keep original value for test subjects
            )
        
        # Count how many subjects were transformed vs unchanged
        train_count = transformed_df.filter(col("SubjectID").isin(list(self.train_subjects_used_in_fit))).count()
        test_count = transformed_df.filter(~col("SubjectID").isin(list(self.train_subjects_used_in_fit))).count()
        
        print(f"✅ DummyTransformer applied (+1) to {len(self.feature_cols)} feature columns")
        print(f"   📊 Train subjects (with +1): {train_count} samples")
        print(f"   📊 Test subjects (unchanged): {test_count} samples")
        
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
