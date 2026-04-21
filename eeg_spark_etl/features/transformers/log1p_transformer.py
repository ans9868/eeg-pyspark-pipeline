"""
Log1p transformer for EEG features using PySpark.
This transformer applies log(1+x) transformation to DenseVector features.
Particularly useful for band-power/PSD features that have skewed distributions.
# TODO: use https://feature-engine.trainindata.com/en/1.8.x/user_guide/transformation/YeoJohnsonTransformer.html for this
"""

import math
from typing import Any, Dict, Set, Optional
from pyspark.sql import DataFrame
from pyspark.sql.functions import udf, col, when
from pyspark.ml.linalg import Vectors, VectorUDT
import numpy as np

from .base_transformer import BaseTransformer


class Log1pTransformer(BaseTransformer):
    """
    Log1p transformer that applies log(1+x) transformation to DenseVector features.
    
    This transformer is particularly useful for band-power/PSD features that typically
    have skewed distributions. The log1p transformation (log(1+x)) helps normalize
    these distributions and is numerically stable for small values.
    
    Works with ML format using DenseVector features column.
    
    Key benefits:
    - Handles skewed distributions common in EEG band-power features
    - Numerically stable for values close to zero
    - Preserves sign for negative values (though rare in band-power data)
    - No fitting required - parameter-free transformation
    
    Only applies transformation to subjects that were used during fitting (train subjects).
    Test subjects remain unchanged to demonstrate proper train/test split.
    """
    
    def __init__(self, config: 'UnifiedConfigHandler') -> None:
        """
        Initialize the Log1p transformer.
        
        Args:
            config: UnifiedConfigHandler instance
        """
        super().__init__(config)
        self.train_subjects_used_in_fit: Set[str] = set()  # Track subjects used during fitting
        
        # Log1p configuration
        transformation_config = self.config.get_feature_transformation_config()
        self.apply_to_all_features = transformation_config.get('log1p_apply_to_all', True)
        
        # Validate that we're using ML format
        self._validate_format()
    
    def _validate_format(self):
        """Validate that we're using ML format (analysis not supported yet)."""
        output_format = self.config.output_format
        
        if output_format == 'analysis':
            raise ValueError(
                "❌ Log1pTransformer is not yet supported for 'analysis' format. "
                "Please use 'ml' format or perform transformations manually in PySpark. "
                "Analysis format support will be added in future versions."
            )
    
    def fit(self, train_df: DataFrame) -> 'Log1pTransformer':
        """
        Fit the Log1p transformer (parameter-free, just tracks train subjects).
        
        Args:
            train_df: Training DataFrame with DenseVector features
            
        Returns:
            Self for method chaining
        # TODO: USe Yoel-johns code  OR see if there are any negative values and if so make sure add +{small number} to all values to make sure no negative values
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
                    # Convert to string if it's an integer (subject ID number)
                    subject_str = str(subject)
                    # Remove common EEG file extensions to match DataFrame SubjectID format
                    clean_subject = subject_str.replace('_eeg.set', '').replace('.set', '').replace('.fif', '').replace('.edf', '')
                    # Extract just the subject ID part (e.g., sub-001 from sub-001_task-eyesclosed_eeg.set)
                    if '_task-' in clean_subject:
                        clean_subject = clean_subject.split('_task-')[0]
                    clean_train_subjects.append(clean_subject)
                
                print(f"🔧 Log1pTransformer: Train subjects from split manager: {clean_train_subjects}")
                train_df = train_df.filter(col("SubjectID").isin(clean_train_subjects))
                print(f"🔧 Log1pTransformer: Filtered to {train_df.count()} train samples for fitting")
        
        # Track which subjects were actually used during fitting
        if train_df.count() > 0:
            self.train_subjects_used_in_fit = set(train_df.select("SubjectID").distinct().rdd.flatMap(lambda x: x).collect())
            print(f"🔧 Log1pTransformer: Tracked {len(self.train_subjects_used_in_fit)} train subjects for log1p transformation")
        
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
        
        print(f"🔧 Log1pTransformer: Ready for log(1+x) transformation on DenseVector features")
        print(f"   Apply to all features: {self.apply_to_all_features}")
        print(f"   Benefits: Normalizes skewed distributions, numerically stable for small values")
        
        self.is_fitted = True
        return self
    
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform the data using log1p (log(1+x)) transformation.
        
        Args:
            df: DataFrame to transform
            
        Returns:
            Transformed DataFrame with log1p applied to features
        """
        if not self.is_fitted:
            raise ValueError("Transformer must be fitted before calling transform()")
        
        if "features" not in df.columns:
            raise ValueError("❌ Expected 'features' column with DenseVector not found in DataFrame")
        
        print(f"🔄 Log1pTransformer: Applying log(1+x) transformation...")
        
        @udf(returnType=VectorUDT())
        def log1p_vector_transform(vector):
            """Apply log1p transformation to each element of the vector."""
            if vector is not None:
                # Convert DenseVector to numpy array
                array = vector.toArray()
                
                # Apply log1p transformation with proper handling of negative values
                # Add small epsilon to prevent numerical issues with values close to -1
                epsilon = 1e-10
                
                # For negative values, we'll use log(1 + |x|) to avoid NaN
                # This preserves the sign information while making log1p work
                # Add epsilon to prevent values exactly at -1 boundary
                transformed_array = np.where(array >= 0, 
                                           np.log1p(array + epsilon), 
                                           -np.log1p(-array + epsilon))
                
                # Convert back to DenseVector
                return Vectors.dense(transformed_array)
            return vector
        
        # Apply log1p transformation to the features column, but only for train subjects
        # Test subjects keep their original features to demonstrate proper train/test split
        transformed_df = df.withColumn(
            "features",
            when(col("SubjectID").isin(list(self.train_subjects_used_in_fit)), 
                 log1p_vector_transform(col("features")))
            .otherwise(col("features"))
        )
        
        # Count and report transformations
        total_rows = transformed_df.count()
        train_rows = transformed_df.filter(col("SubjectID").isin(list(self.train_subjects_used_in_fit))).count()
        test_rows = total_rows - train_rows
        
        print(f"   ✅ Applied log(1+x) to {train_rows} train samples, kept {test_rows} test samples unchanged")
        print(f"   📊 Total processed: {total_rows} samples")
        print(f"   🎯 Transform effect: Reduces skewness in band-power distributions")
        
        return transformed_df
    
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
        output_format = self.config.get('feature_extraction', {}).get('output_format', 'analysis')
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
