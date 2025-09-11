"""
Base transformer class for EEG feature transformations.

Transforms fall into two mathmatical categories:
1. Dimensionality reduction: This is a transformation that reduces the number of features.
2. Scaling: This is a transformation that scales the features.

Transforms fall into two computational categories:
1. Natively supported by Spark's dense vector features: These have built in support for Spark's dense vector features. Faster and more efficient. Limited to spark.ml library.
2. Not natively supported by Spark's dense vector features: These do not have built in support for Spark's dense vector features. 
This requires changing the dense vectors into arrays, do the transformation and then back to dense vectors. Slower and less efficient. Can be used with any library.
"""

from typing import Any, Dict, Tuple, Optional, List, Union
from pyspark.sql import DataFrame

# Import UnifiedConfigHandler for type hints
try:
    from config_handler import UnifiedConfigHandler
except ImportError:
    # Fallback for when config_handler is not available
    UnifiedConfigHandler = None


class BaseTransformer:
    """
    Base class for all feature transformers.
    
    All transformers should inherit from this class and implement
    the required methods.
    """
    
    def __init__(self, config: Union['UnifiedConfigHandler', Dict[str, Any]]):
        """
        Initialize the transformer with configuration.

        Args:
            config: UnifiedConfigHandler instance or legacy configuration dictionary
        """
        self.config = config

        # Handle both UnifiedConfigHandler and legacy dict
        if hasattr(config, 'get_raw_config'):
            self.use_config_handler = True
            self.raw_config = config.get_raw_config()
        else:
            self.use_config_handler = False
            self.raw_config = config
        self.is_fitted = False
        self.split_manager = None  # Will be set by pipeline
        
        # Standard columns to exclude from feature transformations
        # These are metadata columns that should not be transformed
        self.exclude_cols = ['SubjectID', 'EpochID', 'Group', 'label']
        
        # Standard vector column names for ML pipeline transformers
        # These are used by transformers that convert features to vectors and back
        self.features_vector_col = "features_vector"
        self.scaled_features_col = "scaled_features"
    
    def set_split_manager(self, split_manager) -> None:
        """
        Set the split manager for this transformer.
        
        Args:
            split_manager: TrainTestSplitManager instance
        """
        self.split_manager = split_manager
    
    def get_feature_columns(self, df: DataFrame) -> List[str]:
        """
        Get feature columns by excluding metadata columns.
        
        Args:
            df: DataFrame to extract feature columns from
            
        Returns:
            List of feature column names
        """
        return [col for col in df.columns if col not in self.exclude_cols]
    
    def fit(self, train_df: DataFrame) -> 'BaseTransformer':
        """
        Fit the transformer on training data.
        
        Args:
            train_df: Training DataFrame
            
        Returns:
            Self for method chaining
        """
        raise NotImplementedError("Subclasses must implement fit()")
        
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform the data using fitted parameters.
        
        Args:
            df: DataFrame to transform
            
        Returns:
            Transformed DataFrame
        """
        raise NotImplementedError("Subclasses must implement transform()")
        
    def fit_transform(self, train_df: DataFrame, test_df: Optional[DataFrame] = None) -> Tuple[DataFrame, DataFrame]:
        """
        Fit on train and transform both train and test.
        
        Args:
            train_df: Training DataFrame
            test_df: Test DataFrame (optional)
            
        Returns:
            Tuple of (transformed_train_df, transformed_test_df)
        """
        self.fit(train_df)
        transformed_train = self.transform(train_df)
        
        if test_df is not None:
            transformed_test = self.transform(test_df)
            return transformed_train, transformed_test
        else:
            return transformed_train, transformed_train
    
    def validate_config(self) -> bool:
        """
        Validate the configuration for this transformer.
        
        Returns:
            True if configuration is valid
        """
        return True
    
    # this is needed for transfomrations that reduce the number of features (dimensionality reduction)
    def get_feature_dimension(self, df: DataFrame) -> int:
        """
        Get the dimension of the features vector in the DataFrame.
        
        Args:
            df: DataFrame with 'features' column
            
        Returns:
            Number of features in the vector
        """
        if "features" not in df.columns:
            raise ValueError("❌ Expected 'features' column not found in DataFrame")
        
        # Get a sample row to determine feature dimension
        sample_row = df.select("features").first()
        if sample_row is None:
            raise ValueError("❌ DataFrame is empty")
        
        features_vector = sample_row["features"]
        if hasattr(features_vector, 'size'):
            return features_vector.size
        elif hasattr(features_vector, '__len__'):
            return len(features_vector)
        else:
            raise ValueError("❌ Cannot determine feature dimension from features vector")
    
    def log_feature_dimension(self, df: DataFrame, stage: str = ""):
        """
        Log the current feature dimension for debugging.
        
        Args:
            df: DataFrame to check
            stage: Description of the current stage
        """
        stage_info = f" ({stage})" if stage else ""
        try:
            dim = self.get_feature_dimension(df)
            print(f"   📊 Feature dimension{stage_info}: {dim}")
        except Exception as e:
            print(f"   ⚠️  Could not determine feature dimension{stage_info}: {e}")
    
    def get_transformer_type(self) -> str:
        """
        Get the type of this transformer for pipeline ordering validation.
        
        Returns:
            String indicating transformer type: 'dimensionality_reduction', 'scaling', 'other'
        """
        return 'other'  # Default implementation
    
    def get_output_dimension(self) -> Optional[int]:
        """
        Get the output feature dimension after this transformer is applied.
        
        Returns:
            Number of features in output, or None if not fitted or dimension-preserving
        """
        return None  # Default: dimension-preserving transformers return None
    
    def get_input_dimension(self) -> Optional[int]:
        """
        Get the input feature dimension this transformer expects.
        
        Returns:
            Number of features expected in input, or None if flexible
        """
        return None  # Default: flexible input dimension
    

