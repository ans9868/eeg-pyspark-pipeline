"""
Base transformer class for EEG feature transformations.
"""

from typing import Any, Dict, Tuple, Optional, List
from pyspark.sql import DataFrame


class BaseTransformer:
    """
    Base class for all feature transformers.
    
    All transformers should inherit from this class and implement
    the required methods.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the transformer with configuration.
        
        Args:
            config: Configuration dictionary containing transformation settings
        """
        self.config = config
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
    

