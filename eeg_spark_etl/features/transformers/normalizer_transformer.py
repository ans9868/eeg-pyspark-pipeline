"""
Normalizer transformer using PySpark ML Normalizer.
"""

from typing import Any, Dict, List, Optional
from pyspark.sql import DataFrame
from pyspark.sql.functions import col
from pyspark.ml.feature import Normalizer
from pyspark.ml import Pipeline
from pyspark.sql.types import DoubleType
from pyspark.ml.linalg import VectorUDT

from .base_transformer import BaseTransformer


class NormalizerTransformer(BaseTransformer):
    """
    Normalizer transformer using PySpark ML Normalizer.
    
    Normalizes samples individually to unit Lp norm for vector normalization.
    Works directly with DenseVector features for efficient computation.
    
    Key benefits:
    - L2 normalization: Helps cosine/distance metrics; useful after Min-Max for KNN
    - Configurable p-norm (L1, L2, L-infinity)
    - Sample-wise normalization (each sample normalized independently)
    - No fitting required - parameter-free transformation
    
    Output: DataFrame with 'features' column containing normalized DenseVector for downstream processing.
    """
    
    def __init__(self, config: Dict[str, Any]) -> None:
        """
        Initialize the Normalizer transformer.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.normalizer_model = None
        
        # Normalizer configuration
        self._parse_config()
        
        # Validate that we're using ML format
        self._validate_format()
    
    def _parse_config(self):
        """Parse Normalizer configuration from config."""
        if hasattr(self, 'use_config_handler') and self.use_config_handler:
            transformation_config = self.config.get_feature_transformation_config()
        else:
            transformation_config = getattr(self, 'raw_config', self.config).get('feature_transformation', {})
        
        # Get Normalizer parameters from config
        self.p_norm = transformation_config.get('normalizer_p', 2.0)
        
        # Validate p-norm
        if self.p_norm < 1.0:
            raise ValueError("p-norm must be >= 1.0")
    
    def _validate_format(self):
        """Validate that we're using ML format."""
        if hasattr(self, 'use_config_handler') and self.use_config_handler:
            output_format = self.config.output_format
        else:
            output_format = getattr(self, 'raw_config', self.config).get('feature_extraction', {}).get('output_format', 'analysis')
        
        if output_format == 'analysis':
            raise ValueError(
                "❌ NormalizerTransformer is not yet supported for 'analysis' format. "
                "Please use 'ml' format or perform transformations manually in PySpark. "
                "Analysis format support will be added in future versions."
            )
    
    def fit(self, train_df: DataFrame) -> 'NormalizerTransformer':
        """
        Fit the Normalizer transformer (parameter-free, just validates input).
        
        Args:
            train_df: Training DataFrame
            
        Returns:
            Self for method chaining
        """
        # Validate that features column exists and is DenseVector
        if "features" not in train_df.columns:
            raise ValueError("❌ Expected 'features' column with DenseVector not found in DataFrame")
        
        # Check if features column is VectorUDT type
        features_schema = train_df.schema["features"]
        if not isinstance(features_schema.dataType, VectorUDT):
            raise ValueError("❌ Expected 'features' column to be VectorUDT type")
        
        print(f"🔧 NormalizerTransformer: Setting up normalization for DenseVector features")
        print(f"   P-norm: {self.p_norm}")
        
        # Create Normalizer with configured p-norm
        self.normalizer_model = Normalizer(
            inputCol="features",
            outputCol="normalized_features",
            p=self.p_norm
        )
        
        # Normalizer doesn't need fitting, but we'll validate the setup
        self.is_fitted = True
        print("✅ NormalizerTransformer ready for L{p}-normalization".format(p=self.p_norm))
        
        return self
    
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform the data using Normalizer (parameter-free transformation).
        
        Args:
            df: DataFrame to transform
            
        Returns:
            Transformed DataFrame with 'features' column containing normalized DenseVector
        """
        if not self.is_fitted:
            raise ValueError("Transformer must be fitted before calling transform()")
        
        if self.normalizer_model is None:
            raise ValueError("Normalizer model not found - ensure fit() was called successfully")
        
        if "features" not in df.columns:
            raise ValueError("❌ Expected 'features' column with DenseVector not found in DataFrame")
        
        print(f"🔄 Applying L{self.p_norm}-normalization to DenseVector features...")
        
        # Apply the Normalizer transformation
        transformed_df = self.normalizer_model.transform(df)
        
        # Rename the normalized features column to 'features' and drop intermediate columns
        final_df = transformed_df.drop("features").withColumnRenamed("normalized_features", "features")
        
        print(f"✅ NormalizerTransformer applied using PySpark ML Normalizer (L{self.p_norm})")
        
        return final_df
    
    def validate_config(self) -> bool:
        """
        Validate the configuration for Normalizer transformer.
        
        Returns:
            True if configuration is valid
        """
        # Check that transformation is enabled
        if hasattr(self, 'use_config_handler') and self.use_config_handler:
            transformations = self.config.transform_features_flag
        else:
            transformation_config = getattr(self, 'raw_config', self.config).get('feature_transformation', {})
            transformations = transformation_config.get('transformations', 'None')
        
        if transformations == 'None':
            return False
            
        # Check that it's the Normalizer transformation
        if 'Normalizer' not in transformations:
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
