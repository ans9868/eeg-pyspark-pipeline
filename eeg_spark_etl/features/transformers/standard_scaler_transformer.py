"""
StandardScaler transformer using PySpark MLlib's StandardScaler.
This transformer standardizes features by removing the mean and scaling to unit variance.
"""

from typing import Any, Dict, Set, Optional, Union
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, when
from pyspark.ml.feature import StandardScaler
from pyspark.ml.linalg import VectorUDT

from .base_transformer import BaseTransformer

# Import UnifiedConfigHandler for type hints
try:
    from config_handler import UnifiedConfigHandler
except ImportError:
    # Fallback for when config_handler is not available
    UnifiedConfigHandler = None


class StandardScalerTransformer(BaseTransformer):
    """
    StandardScaler transformer using PySpark MLlib's StandardScaler.
    
    This transformer standardizes features by removing the mean and scaling to unit variance
    using column summary statistics on the samples in the training set.
    
    Works with ML format using DenseVector features column.
    
    Only applies standardization to subjects that were used during fitting (train subjects).
    Test subjects remain unchanged to demonstrate proper train/test split.
    """
    
    def __init__(self, config: Union['UnifiedConfigHandler', Dict[str, Any]]) -> None:
        """
        Initialize the StandardScaler transformer.

        Args:
            config: UnifiedConfigHandler instance or legacy configuration dictionary
        """
        super().__init__(config)
        self.train_subjects_used_in_fit: Set[str] = set()  # Track subjects used during fitting
        self.scaler_model = None  # Will hold the fitted StandardScaler model

        # StandardScaler configuration
        if self.use_config_handler:
            transformation_config = self.config.get_feature_transformation_config()
        else:
            transformation_config = self.raw_config.get('feature_transformation', {})

        self.with_mean = transformation_config.get('standard_scaler_with_mean', True)
        self.with_std = transformation_config.get('standard_scaler_with_std', True)
        
        # Validate that we're using ML format
        self._validate_format()
    
    def _validate_format(self):
        """Validate that we're using ML format (analysis not supported yet)."""
        if self.use_config_handler:
            output_format = self.config.output_format
        else:
            output_format = self.raw_config.get('feature_extraction', {}).get('output_format', 'analysis')
        
        if output_format == 'analysis':
            raise ValueError(
                "❌ StandardScalerTransformer is not yet supported for 'analysis' format. "
                "Please use 'ml' format or perform transformations manually in PySpark. "
                "Analysis format support will be added in future versions."
            )
    
    def fit(self, train_df: DataFrame) -> 'StandardScalerTransformer':
        """
        Fit the StandardScaler on training data.
        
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
                # Extract clean subject IDs from the split manager (remove file extensions)
                clean_train_subjects = []
                for subject in train_subjects:
                    # Remove common EEG file extensions to match DataFrame SubjectID format
                    clean_subject = subject.replace('_eeg.set', '').replace('.set', '').replace('.fif', '')
                    # Extract just the subject ID part (e.g., sub-001 from sub-001_task-eyesclosed_eeg.set)
                    if '_task-' in clean_subject:
                        clean_subject = clean_subject.split('_task-')[0]
                    clean_train_subjects.append(clean_subject)
                
                print(f"🔧 StandardScalerTransformer: Train subjects from split manager: {clean_train_subjects}")
                train_df = train_df.filter(col("SubjectID").isin(clean_train_subjects))
                print(f"🔧 StandardScalerTransformer: Filtered to {train_df.count()} train samples for fitting")
        
        # Track which subjects were actually used during fitting
        if train_df.count() > 0:
            self.train_subjects_used_in_fit = set(train_df.select("SubjectID").distinct().rdd.flatMap(lambda x: x).collect())
            print(f"🔧 StandardScalerTransformer: Tracked {len(self.train_subjects_used_in_fit)} train subjects for standardization")
        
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
        
        print(f"🔧 StandardScalerTransformer: Fitting StandardScaler on DenseVector features")
        print(f"   With Mean: {self.with_mean}")
        print(f"   With Std: {self.with_std}")
        
        # Create and configure StandardScaler
        scaler = StandardScaler(
            inputCol="features",
            outputCol="scaled_features",
            withMean=self.with_mean,
            withStd=self.with_std
        )
        
        # Fit the scaler on training data
        self.scaler_model = scaler.fit(train_df)
        
        # Print statistics if available
        if hasattr(self.scaler_model, 'mean') and self.scaler_model.mean is not None:
            print(f"   Mean vector size: {len(self.scaler_model.mean)}")
        if hasattr(self.scaler_model, 'std') and self.scaler_model.std is not None:
            print(f"   Std vector size: {len(self.scaler_model.std)}")
        
        print(f"🔧 StandardScalerTransformer fitted successfully")
        self.is_fitted = True
        
        return self
    
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform the data using the fitted StandardScaler.
        
        Args:
            df: DataFrame to transform
            
        Returns:
            Transformed DataFrame
        """
        if not self.is_fitted:
            raise ValueError("Transformer must be fitted before calling transform()")
        
        if "features" not in df.columns:
            raise ValueError("❌ Expected 'features' column with DenseVector not found in DataFrame")
        
        print(f"🔄 StandardScalerTransformer: Applying standardization...")
        
        # Apply StandardScaler transformation to create scaled_features column
        transformed_df = self.scaler_model.transform(df)
        
        # Replace the original features column with scaled_features, but only for train subjects
        # Test subjects keep their original features to demonstrate proper train/test split
        final_df = transformed_df.withColumn(
            "features",
            when(col("SubjectID").isin(list(self.train_subjects_used_in_fit)), 
                 col("scaled_features"))
            .otherwise(col("features"))
        ).drop("scaled_features")  # Remove the temporary scaled_features column
        
        # Count and report transformations
        total_rows = final_df.count()
        train_rows = final_df.filter(col("SubjectID").isin(list(self.train_subjects_used_in_fit))).count()
        test_rows = total_rows - train_rows
        
        print(f"   ✅ Standardized {train_rows} train samples, kept {test_rows} test samples unchanged")
        print(f"   📊 Total processed: {total_rows} samples")
        
        return final_df
    
    def validate_config(self) -> bool:
        """
        Validate the configuration for this transformer.
        
        Returns:
            True if configuration is valid
        """
        # Check that feature_transformation section exists
        if 'feature_transformation' not in self.config:
            return False
        
        # Check that we're in ML format
        if self.use_config_handler:
            output_format = self.config.output_format
        else:
            output_format = self.raw_config.get('feature_extraction', {}).get('output_format', 'analysis')
        if output_format != 'ml':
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
