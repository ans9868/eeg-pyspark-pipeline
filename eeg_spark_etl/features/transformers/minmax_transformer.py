"""
MinMax transformer using PySpark ML MinMaxScaler.
"""

from typing import Any, Dict, List, Optional, Union
from pyspark.sql import DataFrame
from pyspark.sql.functions import col
from pyspark.ml.feature import MinMaxScaler
from pyspark.ml.linalg import VectorUDT

from .base_transformer import BaseTransformer

# Import UnifiedConfigHandler for type hints
try:
    from config_handler import UnifiedConfigHandler
except ImportError:
    # Fallback for when config_handler is not available
    UnifiedConfigHandler = None


class MinMaxTransformer(BaseTransformer):
    """
    MinMax transformer using PySpark ML MinMaxScaler.
    
    Scales features to a specified range using PySpark ML MinMaxScaler.
    Works with DenseVector features column.
    Default range is [-1.0, 1.0] but can be configured.
    
    Output: DataFrame with 'features' column containing scaled DenseVector for downstream processing.
    """
    
    def __init__(self, config: Union['UnifiedConfigHandler', Dict[str, Any]]) -> None:
        """
        Initialize the MinMax transformer.

        Args:
            config: UnifiedConfigHandler instance or legacy configuration dictionary
        """
        super().__init__(config)
        self.scaler_model = None
        self.feature_range = [-1.0, 1.0]  # Default range
        
        # Parse configuration
        self._parse_config()
        
        # Validate that we're using ML format
        self._validate_format()
    
    def _parse_config(self):
        """Parse MinMax configuration from config."""
        if self.use_config_handler:
            # Use UnifiedConfigHandler property accessors
            transformation_config = self.config.get_feature_transformation_config()
        else:
            # Legacy dict access
            transformation_config = self.raw_config.get('feature_transformation', {})

        # Get range from config if specified
        if 'minmax_range' in transformation_config:
            self.feature_range = transformation_config['minmax_range']
        elif 'range' in transformation_config:
            self.feature_range = transformation_config['range']
        
        # Validate range
        if len(self.feature_range) != 2:
            raise ValueError("MinMax range must be a list of 2 values [min, max]")
        
        if self.feature_range[0] >= self.feature_range[1]:
            raise ValueError("MinMax range min must be less than max")
    
    def _validate_format(self):
        """Validate that we're using ML format (analysis not supported yet)."""
        if self.use_config_handler:
            output_format = self.config.output_format
        else:
            output_format = self.raw_config.get('feature_extraction', {}).get('output_format', 'analysis')
        
        if output_format == 'analysis':
            raise ValueError(
                "❌ MinMaxTransformer is not yet supported for 'analysis' format. "
                "Please use 'ml' format or perform transformations manually in PySpark. "
                "Analysis format support will be added in future versions."
            )
    
    def fit(self, train_df: DataFrame) -> 'MinMaxTransformer':
        """
        Fit the MinMax transformer using PySpark ML MinMaxScaler.
        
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
                print(f"🔧 MinMaxTransformer: Filtered to {train_df.count()} train samples for fitting")
        
        # Validate that we have the expected DenseVector schema
        if "features" not in train_df.columns:
            raise ValueError("❌ Expected 'features' column with DenseVector not found in DataFrame")
        
        # Verify the features column is VectorUDT
        features_field = None
        for field in train_df.schema.fields:
            if field.name == "features":
                features_field = field
                break
        
        if features_field is None or not isinstance(features_field.dataType, VectorUDT):
            raise ValueError("❌ 'features' column must be of type VectorUDT (DenseVector)")
        
        print(f"🔧 MinMaxTransformer: Fitting MinMaxScaler on DenseVector features")
        print(f"   Range: {self.feature_range}")
        
        # Create MinMaxScaler with specified range
        self.scaler_model = MinMaxScaler(
            inputCol="features",
            outputCol="scaled_features",
            min=self.feature_range[0],
            max=self.feature_range[1]
        )
        
        # Fit the scaler on training data
        self.scaler_model = self.scaler_model.fit(train_df)
        
        # Print statistics if available
        if hasattr(self.scaler_model, 'originalMin') and self.scaler_model.originalMin is not None:
            print(f"   Original min values: {self.scaler_model.originalMin}")
        if hasattr(self.scaler_model, 'originalMax') and self.scaler_model.originalMax is not None:
            print(f"   Original max values: {self.scaler_model.originalMax}")
        
        self.is_fitted = True
        print(f"✅ MinMaxTransformer fitted using PySpark ML MinMaxScaler (range {self.feature_range})")
        
        return self
    
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform the data using fitted MinMaxScaler.
        
        Args:
            df: DataFrame with DenseVector features to transform
            
        Returns:
            Transformed DataFrame with 'features' column containing scaled DenseVector
        """
        if not self.is_fitted:
            raise ValueError("Transformer must be fitted before calling transform()")
        
        if "features" not in df.columns:
            raise ValueError("❌ Expected 'features' column with DenseVector not found in DataFrame")
        
        print(f"🔄 Applying MinMax scaling to DenseVector features...")
        
        # Apply MinMaxScaler transformation to create scaled_features column
        transformed_df = self.scaler_model.transform(df)
        
        # Drop the original features column and rename scaled_features to features
        final_df = transformed_df.drop("features").withColumnRenamed("scaled_features", "features")
        
        print(f"✅ MinMaxTransformer applied using PySpark ML MinMaxScaler (range {self.feature_range})")
        
        return final_df
    
    def validate_config(self) -> bool:
        """
        Validate the configuration for MinMax transformer.
        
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
            
        # Check that it's the MinMax transformation
        if 'MinMax scaler' not in transformations:
            return False
            
        return True
    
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