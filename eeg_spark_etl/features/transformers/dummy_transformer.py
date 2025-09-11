"""
Dummy transformer that adds +1 to each feature value in DenseVector.
This is a simple example transformer using MLlib Vector operations.
"""

from typing import Any, Dict, List, Set, Optional, Union
from pyspark.sql import DataFrame
from pyspark.sql.functions import udf, col, when
from pyspark.sql.types import DoubleType
from pyspark.ml.linalg import Vectors, VectorUDT, DenseVector

from .base_transformer import BaseTransformer

# Import UnifiedConfigHandler for type hints
try:
    from config_handler import UnifiedConfigHandler
except ImportError:
    # Fallback for when config_handler is not available
    UnifiedConfigHandler = None


class DummyTransformer(BaseTransformer):
    """
    Dummy transformer that adds +1 to each feature value in DenseVector.
    
    This transformer demonstrates the use of UDFs for DenseVector transformations.
    Works with ML format using DenseVector features column.
    
    Only applies +1 to subjects that were used during fitting (train subjects).
    Test subjects remain unchanged to demonstrate proper train/test split.
    """
    
    def __init__(self, config: Dict[str, Any]) -> None:
        """
        Initialize the dummy transformer.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        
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
        Fit the transformer (for dummy transformer, just track train subjects).
        
        Args:
            train_df: Training DataFrame with DenseVector features
            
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
                print(f"🔧 DummyTransformer: Using {len(train_subjects)} train subjects from split manager")
            else:
                print("⚠️  DummyTransformer: No train subjects found in split manager")
        else:
            print("⚠️  DummyTransformer: No split manager available - fitting on all data")
        
        # Validate that we have the expected DenseVector schema
        if "features" not in train_df.columns:
            raise ValueError("❌ Expected 'features' column with DenseVector not found in DataFrame")
        
        print(f"🔧 DummyTransformer fitted for DenseVector transformation")
        self.is_fitted = True
        
        return self
    
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform the DenseVector by adding +1 to each feature value for train subjects only.
        
        Args:
            df: DataFrame with DenseVector features to transform
            
        Returns:
            Transformed DataFrame with modified DenseVector
        """
        if not self.is_fitted:
            raise ValueError("Transformer must be fitted before calling transform()")
        
        # Validate that we have the expected DenseVector schema
        if "features" not in df.columns:
            raise ValueError("❌ Expected 'features' column with DenseVector not found in DataFrame")
        
        # Create UDF for adding +1 to DenseVector
        @udf(returnType=VectorUDT())
        def add_one_to_vector(vector):
            """Add +1 to each element in the DenseVector."""
            if vector is not None:
                # Convert to array, add 1, convert back to DenseVector
                array = vector.toArray()
                modified_array = array + 1.0  # numpy broadcasting
                return Vectors.dense(modified_array)
            return vector
        
        # Apply transformation based on split manager availability
        if self.split_manager is not None:
            train_subjects = self.split_manager.get_train_subjects()
            if train_subjects:
                # Apply transformation only to train subjects, leave test subjects unchanged
                transformed_df = df.withColumn(
                    "features",
                    when(col("SubjectID").isin(list(train_subjects)), 
                         add_one_to_vector(col("features")))
                    .otherwise(col("features"))  # Keep original vector for test subjects
                )
                
                # Count how many subjects were transformed vs unchanged
                train_count = transformed_df.filter(col("SubjectID").isin(list(train_subjects))).count()
                test_count = transformed_df.filter(~col("SubjectID").isin(list(train_subjects))).count()
            else:
                # No train subjects defined - apply to all data (for "Transform all data together" strategy)
                transformed_df = df.withColumn("features", add_one_to_vector(col("features")))
                train_count = transformed_df.count()
                test_count = 0
        else:
            # No split manager - apply to all data
            transformed_df = df.withColumn("features", add_one_to_vector(col("features")))
            train_count = transformed_df.count()
            test_count = 0
        
        print(f"✅ DummyTransformer applied (+1) to DenseVector features")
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
        if self.use_config_handler:
            transformations = self.config.transform_features_flag
        else:
            transformation_config = self.raw_config.get('feature_transformation', {})
            transformations = transformation_config.get('transformations', 'None')
        
        if transformations == 'None':
            return False
            
        # Check that it's the dummy transformation
        if 'Dummy (+1)' not in transformations:
            return False
            
        return True
    
    # def get_transformer_type(self) -> str:
    #     """Get transformer type for pipeline ordering validation."""
    #     return 'other'
    
    def get_transformer_type(self) -> str:
        """Get transformer type for pipeline ordering validation."""
        return 'scaling'
    
    def get_output_dimension(self) -> Optional[int]:
        """Get the output feature dimension (same as input for scaling)."""
        # For scaling transformers, output dimension equals input dimension
        # Since scaling preserves dimensions, we return None to indicate "same as input"
        return None
    
    def get_input_dimension(self) -> Optional[int]:
        """Get the input feature dimension this scaler expects (flexible)."""
        return None  # Scaling transformers can handle any input dimension
