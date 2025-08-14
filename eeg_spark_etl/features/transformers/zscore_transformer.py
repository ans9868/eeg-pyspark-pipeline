"""
Z-score standardization transformer using PySpark ML.
"""

from typing import Any, Dict, List
from pyspark.sql import DataFrame
from pyspark.sql.functions import udf, col, mean as _mean, stddev as _stddev
from pyspark.sql.types import DoubleType

from .base_transformer import BaseTransformer


class ZScoreTransformer(BaseTransformer):
    """
    Z-score standardization transformer.
    
    Standardizes features to have mean=0 and standard deviation=1.
    Handles constant features by setting them to 0.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the Z-score transformer.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.feature_cols = None
        self.mean_values = {}
        self.std_values = {}
        self.constant_features = set()  # Track which features are constant
        
        # Validate that we're using ML format
        self._validate_format()
    
    def _validate_format(self):
        """Validate that we're using ML format."""
        output_format = self.config.get('feature_extraction', {}).get('output_format', 'analysis')
        
        if output_format == 'analysis':
            raise ValueError(
                "❌ ZScoreTransformer is not yet supported for 'analysis' format. "
                "Please use 'ml' format or perform transformations manually in PySpark. "
                "Analysis format support will be added in future versions."
            )
    
    def fit(self, train_df: DataFrame) -> 'ZScoreTransformer':
        """
        Fit the Z-score transformer by computing mean and std statistics.
        
        Args:
            train_df: Training DataFrame
            
        Returns:
            Self for method chaining
        """
        # Identify feature columns (exclude metadata columns)
        exclude_cols = ['SubjectID', 'EpochID', 'label']
        self.feature_cols = [col for col in train_df.columns if col not in exclude_cols]
        
        print(f"🔧 ZScoreTransformer: Computing mean/std for {len(self.feature_cols)} feature columns")
        
        # Compute mean and std for each feature
        mean_exprs = [_mean(col).alias(f"{col}_mean") for col in self.feature_cols]
        std_exprs = [_stddev(col).alias(f"{col}_std") for col in self.feature_cols]
        
        stats = train_df.agg(*(mean_exprs + std_exprs)).collect()[0]
        
        # Store mean/std values
        for feature_col in self.feature_cols:
            mean_val = float(stats[f"{feature_col}_mean"])
            std_val = float(stats[f"{feature_col}_std"])
            
            # Handle constant features (std == 0 or None)
            if std_val is None or std_val == 0:
                print(f"   ⚠️  Feature {feature_col} is constant (std={std_val}) - will be set to 0")
                self.constant_features.add(feature_col)
                self.mean_values[feature_col] = mean_val
                self.std_values[feature_col] = 1.0  # Avoid division by zero
            else:
                self.mean_values[feature_col] = mean_val
                self.std_values[feature_col] = std_val
        
        self.is_fitted = True
        print("✅ ZScoreTransformer fitted - standardizing to mean=0, std=1")
        
        return self
    
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform the data using Z-score standardization.
        
        Args:
            df: DataFrame to transform
            
        Returns:
            Transformed DataFrame
        """
        if not self.is_fitted:
            raise ValueError("Transformer must be fitted before calling transform()")
        
        if self.feature_cols is None:
            raise ValueError("No feature columns identified during fitting")
        
        # Apply transformation to each feature column
        transformed_df = df
        for feature_col in self.feature_cols:
            mean_val = self.mean_values[feature_col]
            std_val = self.std_values[feature_col]
            
            # Create UDF for this specific feature column
            def zscore_standardize_udf(mean_val, std_val, is_constant):
                @udf(returnType=DoubleType())
                def zscore_standardize(value):
                    """Apply Z-score standardization to a value."""
                    if value is None:
                        return None
                    
                    # Handle constant features
                    if is_constant:
                        return 0.0
                    
                    # Apply Z-score standardization
                    standardized_value = (value - mean_val) / std_val
                    return float(standardized_value)
                return zscore_standardize
            
            zscore_standardize = zscore_standardize_udf(mean_val, std_val, feature_col in self.constant_features)
            
            transformed_df = transformed_df.withColumn(
                feature_col, 
                zscore_standardize(col(feature_col))
            )
        
        print(f"✅ ZScoreTransformer applied (mean=0, std=1) to {len(self.feature_cols)} feature columns")
        
        return transformed_df
    
    def validate_config(self) -> bool:
        """
        Validate the configuration for Z-score transformer.
        
        Returns:
            True if configuration is valid
        """
        # Check that transformation is enabled
        transformation_config = self.config.get('feature_transformation', {})
        transformations = transformation_config.get('transformations', 'None')
        
        if transformations == 'None':
            return False
            
        # Check that it's the Z-score transformation
        if 'Z-score standardization' not in transformations:
            return False
            
        return True
