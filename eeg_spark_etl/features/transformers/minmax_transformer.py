"""
MinMax transformer that scales features to a specified range.
"""

from typing import Any, Dict, List
from pyspark.sql import DataFrame
from pyspark.sql.functions import udf, col, min as _min, max as _max
from pyspark.sql.types import DoubleType

from .base_transformer import BaseTransformer


class MinMaxTransformer(BaseTransformer):
    """
    MinMax transformer that scales features to a specified range.
    
    This transformer computes min/max statistics on training data and
    scales all features to the specified range (default: [-1, 1]).
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the MinMax transformer.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.feature_cols = None
        self.min_values = {}
        self.max_values = {}
        self.constant_features = set()  # Track which features are constant
        self.feature_range = [-1.0, 1.0]  # Default range
        
        # Parse configuration
        self._parse_config()
        
        # Validate that we're using ML format
        self._validate_format()
    
    def _parse_config(self):
        """Parse MinMax configuration from config."""
        transformation_config = self.config.get('feature_transformation', {})
        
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
        output_format = self.config.get('feature_extraction', {}).get('output_format', 'analysis')
        
        if output_format == 'analysis':
            raise ValueError(
                "❌ MinMaxTransformer is not yet supported for 'analysis' format. "
                "Please use 'ml' format or perform transformations manually in PySpark. "
                "Analysis format support will be added in future versions."
            )
    
    def fit(self, train_df: DataFrame) -> 'MinMaxTransformer':
        """
        Fit the MinMax transformer by computing min/max statistics.
        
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
                print(f"🔧 MinMaxTransformer: Filtered to {train_df.count()} train samples for fitting")
        
        # Identify feature columns (exclude metadata columns)
        exclude_cols = ['SubjectID', 'EpochID', 'label']
        self.feature_cols = [col for col in train_df.columns if col not in exclude_cols]
        
        print(f"🔧 MinMaxTransformer: Computing min/max for {len(self.feature_cols)} feature columns")
        
        # Compute min and max for each feature
        min_exprs = [_min(col).alias(f"{col}_min") for col in self.feature_cols]
        max_exprs = [_max(col).alias(f"{col}_max") for col in self.feature_cols]
        
        stats = train_df.agg(*(min_exprs + max_exprs)).collect()[0]
        
        # Store min/max values
        for feature_col in self.feature_cols:
            min_val = float(stats[f"{feature_col}_min"])
            max_val = float(stats[f"{feature_col}_max"])
            
            # Handle constant features (min == max)
            if min_val == max_val:
                print(f"   ⚠️  Feature {feature_col} is constant (min=max={min_val}) - will be set to range midpoint")
                # For constant features, set to midpoint of range
                self.constant_features.add(feature_col)
                self.min_values[feature_col] = min_val
                self.max_values[feature_col] = max_val + 1e-8  # Small epsilon to avoid division by zero
            else:
                self.min_values[feature_col] = min_val
                self.max_values[feature_col] = max_val
        
        self.is_fitted = True
        print(f"✅ MinMaxTransformer fitted - scaling to range {self.feature_range}")
        
        return self
    
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform the data using MinMax scaling.
        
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
            min_val = self.min_values[feature_col]
            max_val = self.max_values[feature_col]
            target_min, target_max = self.feature_range
            
            # Create UDF for this specific feature column
            def minmax_scale_udf(min_val, max_val, target_min, target_max, is_constant):
                @udf(returnType=DoubleType())
                def minmax_scale(value):
                    """Apply MinMax scaling to a value."""
                    if value is None:
                        return None
                    
                    # Handle constant features
                    if is_constant:
                        return (target_min + target_max) / 2
                    
                    # Apply MinMax scaling
                    scaled_value = ((value - min_val) / (max_val - min_val)) * (target_max - target_min) + target_min
                    return float(scaled_value)
                return minmax_scale
            
            minmax_scale = minmax_scale_udf(min_val, max_val, target_min, target_max, feature_col in self.constant_features)
            
            transformed_df = transformed_df.withColumn(
                feature_col, 
                minmax_scale(col(feature_col))
            )
        
        print(f"✅ MinMaxTransformer applied (range {self.feature_range}) to {len(self.feature_cols)} feature columns")
        
        return transformed_df
    
    def validate_config(self) -> bool:
        """
        Validate the configuration for MinMax transformer.
        
        Returns:
            True if configuration is valid
        """
        # Check that transformation is enabled
        transformation_config = self.config.get('feature_transformation', {})
        transformations = transformation_config.get('transformations', 'None')
        
        if transformations == 'None':
            return False
            
        # Check that it's the MinMax transformation
        if 'MinMax scaler' not in transformations:
            return False
            
        return True