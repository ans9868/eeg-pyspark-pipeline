"""
RobustScaler transformer using PySpark ML RobustScaler.
"""

from typing import Any, Dict, List, Optional
from pyspark.sql import DataFrame
from pyspark.sql.functions import col
from pyspark.ml.feature import RobustScaler
from pyspark.ml import Pipeline
from pyspark.sql.types import DoubleType
from pyspark.ml.linalg import VectorUDT

from .base_transformer import BaseTransformer

# TODO: add ability to remove outliers if it passes a threshold
# This UDF returns true if any value in the vector is "extreme"
# @udf(returnType=BooleanType())
# def is_extreme(vector):
#     if vector is None:
#         return False
#     # Threshold for a scaled value to be considered extreme
#     threshold = 5.0
#     for value in vector.toArray():
#         if abs(value) > threshold:
#             return True
#     return False

class RobustScalerTransformer(BaseTransformer):
    """
    RobustScaler transformer using PySpark ML RobustScaler.
    
    Scales features using robust statistics (median and IQR) to handle outliers.
    Works directly with DenseVector features for efficient computation.
    
    Key benefits:
    - Robust to outliers using median and IQR instead of mean and std
    - Configurable quantile range (default: 25th to 75th percentile)
    - Optional centering with median
    - Optional scaling with IQR
    
    Output: DataFrame with 'features' column containing scaled DenseVector for downstream processing.
    """
    
    def __init__(self, config: Dict[str, Any]) -> None:
        """
        Initialize the RobustScaler transformer.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.robust_scaler_model = None
        
        # RobustScaler configuration
        self._parse_config()
        
        # Validate that we're using ML format
        self._validate_format()
    
    def _parse_config(self):
        """Parse RobustScaler configuration from config."""
        if hasattr(self, 'use_config_handler') and self.use_config_handler:
            transformation_config = self.config.get_feature_transformation_config()
        else:
            transformation_config = getattr(self, 'raw_config', self.config).get('feature_transformation', {})
        
        # Get RobustScaler parameters from config
        self.lower_quantile = transformation_config.get('robust_scaler_lower', 0.25)
        self.upper_quantile = transformation_config.get('robust_scaler_upper', 0.75)
        self.with_centering = transformation_config.get('robust_scaler_with_centering', False)
        self.with_scaling = transformation_config.get('robust_scaler_with_scaling', True)
        self.relative_error = transformation_config.get('robust_scaler_relative_error', 0.001)
        
        # Validate quantile range
        if not (0.0 <= self.lower_quantile < self.upper_quantile <= 1.0):
            raise ValueError("Quantile range must be: 0.0 <= lower < upper <= 1.0")
        
        # Validate relative error
        if not (0.0 <= self.relative_error <= 1.0):
            raise ValueError("Relative error must be in range [0, 1]")
    
    def _validate_format(self):
        """Validate that we're using ML format."""
        if hasattr(self, 'use_config_handler') and self.use_config_handler:
            output_format = self.config.output_format
        else:
            output_format = getattr(self, 'raw_config', self.config).get('feature_extraction', {}).get('output_format', 'analysis')
        
        if output_format == 'analysis':
            raise ValueError(
                "❌ RobustScalerTransformer is not yet supported for 'analysis' format. "
                "Please use 'ml' format or perform transformations manually in PySpark. "
                "Analysis format support will be added in future versions."
            )
    
    def fit(self, train_df: DataFrame) -> 'RobustScalerTransformer':
        """
        Fit the RobustScaler transformer using PySpark ML RobustScaler.
        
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
                print(f"🔧 RobustScalerTransformer: Filtered to {train_df.count()} train samples for fitting")
        
        # Validate that features column exists and is DenseVector
        if "features" not in train_df.columns:
            raise ValueError("❌ Expected 'features' column with DenseVector not found in DataFrame")
        
        # Check if features column is VectorUDT type
        features_schema = train_df.schema["features"]
        if not isinstance(features_schema.dataType, VectorUDT):
            raise ValueError("❌ Expected 'features' column to be VectorUDT type")
        
        print(f"🔧 RobustScalerTransformer: Fitting RobustScaler on DenseVector features")
        
        # Create RobustScaler with configured parameters
        self.robust_scaler_model = RobustScaler(
            inputCol="features",
            outputCol="scaled_features",
            lower=self.lower_quantile,
            upper=self.upper_quantile,
            withCentering=self.with_centering,
            withScaling=self.with_scaling,
            relativeError=self.relative_error
        )
        
        # Fit the RobustScaler on training data
        print(f"   📈 Computing robust statistics (quantiles: {self.lower_quantile}, {self.upper_quantile})...")
        print(f"   🔧 Centering: {self.with_centering}, Scaling: {self.with_scaling}")
        self.robust_scaler_model = self.robust_scaler_model.fit(train_df)
        
        # Get the fitted RobustScaler model for inspection
        print(f"   📊 Median values: {self.robust_scaler_model.median}")
        print(f"   📊 Range values: {self.robust_scaler_model.range}")
        
        self.is_fitted = True
        print("✅ RobustScalerTransformer fitted using PySpark ML RobustScaler")
        
        return self
    
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform the data using fitted RobustScaler.
        
        Args:
            df: DataFrame to transform
            
        Returns:
            Transformed DataFrame with 'features' column containing scaled DenseVector
        """
        if not self.is_fitted:
            raise ValueError("Transformer must be fitted before calling transform()")
        
        if self.robust_scaler_model is None:
            raise ValueError("RobustScaler model not found - ensure fit() was called successfully")
        
        if "features" not in df.columns:
            raise ValueError("❌ Expected 'features' column with DenseVector not found in DataFrame")
        
        print(f"🔄 Applying robust scaling to DenseVector features...")
        
        # Apply the fitted RobustScaler
        transformed_df = self.robust_scaler_model.transform(df)
        
        # Rename the scaled features column to 'features' and drop intermediate columns
        final_df = transformed_df.drop("features").withColumnRenamed("scaled_features", "features")
        
        print(f"✅ RobustScalerTransformer applied using PySpark ML RobustScaler")
        
        return final_df
    
    def validate_config(self) -> bool:
        """
        Validate the configuration for RobustScaler transformer.
        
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
            
        # Check that it's the RobustScaler transformation
        if 'Robust scaler' not in transformations:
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
