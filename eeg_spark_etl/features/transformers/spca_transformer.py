"""
Sparse PCA transformer for sparse principal component analysis using scikit-learn.
"""

from typing import Any, Dict, List, Optional
from pyspark.ml import Pipeline, PipelineModel
from typing import Union
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, udf
from pyspark.sql.types import DoubleType, ArrayType
import numpy as np
from sklearn.decomposition import SparsePCA
from sklearn.preprocessing import StandardScaler as SklearnStandardScaler

from .base_transformer import BaseTransformer


class SPCATransformer(BaseTransformer):
    """
    Sparse PCA transformer for sparse principal component analysis.
    
    Uses scikit-learn's SparsePCA algorithm for sparse principal component analysis.
    Note: This transformer requires collecting data to driver for SPCA computation.
    """
    
    def __init__(self, config: Dict[str, Any]) -> None:
        """
        Initialize the SPCA transformer.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.feature_cols: Optional[List[str]] = None
        self.spca_model: Optional[PipelineModel] = None
        self.scaler_model: Optional[PipelineModel] = None
        self.n_components: Optional[int] = None
        self.alpha = None  # Sparsity parameter
        
        # Parse configuration
        self._parse_config()
        
        # Validate that we're using ML format
        self._validate_format()
    
    def _parse_config(self):
        """Parse SPCA configuration from config."""
        transformation_config = self.config.get('feature_transformation', {})
        transformations = transformation_config.get('transformations', 'None')
        
        # Check if SPCA is configured
        if 'SPCA (manual count)' not in transformations:
            raise ValueError("SPCA transformation not properly configured")
        
        # Get component count and alpha from config
        self.n_components = transformation_config.get('spca_components', 10)
        self.alpha = transformation_config.get('spca_alpha', 1.0)  # Sparsity parameter
    
    def _validate_format(self):
        """Validate that we're using ML format."""
        output_format = self.config.get('feature_extraction', {}).get('output_format', 'analysis')
        
        if output_format == 'analysis':
            raise ValueError(
                "❌ SPCATransformer is not yet supported for 'analysis' format. "
                "Please use 'ml' format or perform transformations manually in PySpark. "
                "Analysis format support will be added in future versions."
            )
    
    def fit(self, train_df: DataFrame) -> 'SPCATransformer':
        """
        Fit the SPCA transformer.
        
        Args:
            train_df: Training DataFrame
            
        Returns:
            Self for method chaining
        """
        # Identify feature columns (exclude metadata columns)
        self.feature_cols = self.get_feature_columns(train_df)
        
        print(f"🔧 SPCATransformer: Fitting SPCA on {len(self.feature_cols)} feature columns")
        print(f"   Components: {self.n_components}")
        print(f"   Alpha (sparsity): {self.alpha}")
        
        # Collect data to driver for SPCA computation
        print("   ⚠️  Collecting data to driver for SPCA computation...")
        feature_data = train_df.select(self.feature_cols).toPandas()
        
        # Standardize the data
        scaler = SklearnStandardScaler()
        scaled_data = scaler.fit_transform(feature_data)
        self.scaler_model = scaler
        
        # Determine number of components
        k = min(self.n_components, len(self.feature_cols), len(scaled_data))
        
        # Fit SPCA
        spca = SparsePCA(
            n_components=k,
            alpha=self.alpha,
            random_state=42,
            max_iter=1000,
            tol=1e-6
        )
        spca_result = spca.fit_transform(scaled_data)
        self.spca_model = spca
        
        # Update actual number of components
        self.n_components = k
        
        self.is_fitted = True
        print(f"✅ SPCATransformer fitted with {self.n_components} components")
        
        return self
    
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform the data using SPCA.
        
        Args:
            df: DataFrame to transform
            
        Returns:
            Transformed DataFrame with SPCA features
        """
        if not self.is_fitted:
            raise ValueError("Transformer must be fitted before calling transform()")
        
        if self.spca_model is None:
            raise ValueError("SPCA model not available")
        
        # Collect data to driver for SPCA transformation
        print("   ⚠️  Collecting data to driver for SPCA transformation...")
        feature_data = df.select(self.feature_cols).toPandas()
        
        # Standardize the data using fitted scaler
        scaled_data = self.scaler_model.transform(feature_data)
        
        # Apply SPCA transformation
        spca_result = self.spca_model.transform(scaled_data)
        
        # Convert back to PySpark DataFrame
        from pyspark.sql import SparkSession
        spark = SparkSession.getActiveSession()
        
        # Create DataFrame with SPCA components
        spca_df = spark.createDataFrame(spca_result, [f"SPC{i+1}" for i in range(self.n_components)])
        
        # Add metadata columns back
        metadata_df = df.select("SubjectID", "EpochID", "label")
        
        # Combine metadata with SPCA features
        result_df = metadata_df.crossJoin(spca_df)
        
        print(f"✅ SPCATransformer applied - reduced from {len(self.feature_cols)} to {self.n_components} components")
        
        return result_df
    
    def validate_config(self) -> bool:
        """
        Validate the configuration for SPCA transformer.
        
        Returns:
            True if configuration is valid
        """
        # Check that transformation is enabled
        transformation_config = self.config.get('feature_transformation', {})
        transformations = transformation_config.get('transformations', 'None')
        
        if transformations == 'None':
            return False
            
        # Check that it's an SPCA transformation
        if 'SPCA (manual count)' not in transformations:
            return False
            
        return True
