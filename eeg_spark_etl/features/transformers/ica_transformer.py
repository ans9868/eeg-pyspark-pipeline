"""
ICA transformer for independent component analysis using PySpark ML.
"""

from typing import Any, Dict, List, Optional
from sklearn.decomposition import FastICA
from sklearn.preprocessing import StandardScaler as SklearnStandardScaler
from typing import Union
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, udf
from pyspark.sql.types import DoubleType, ArrayType
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.functions import vector_to_array
from pyspark.ml import Pipeline
import numpy as np
from sklearn.decomposition import FastICA
from sklearn.preprocessing import StandardScaler as SklearnStandardScaler

from .base_transformer import BaseTransformer


class ICATransformer(BaseTransformer):
    """
    ICA transformer for independent component analysis.
    
    Uses scikit-learn's FastICA algorithm for independent component analysis.
    Note: This transformer requires collecting data to driver for ICA computation.
    """
    
    def __init__(self, config: Dict[str, Any]) -> None:
        """
        Initialize the ICA transformer.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.feature_cols: Optional[List[str]] = None
        self.ica_model: Optional[FastICA] = None
        self.scaler_model: Optional[SklearnStandardScaler] = None
        self.n_components: Optional[int] = None
        self.ica_mode: Optional[str] = None  # 'variance' or 'manual'
        self.variance_retained: Optional[float] = None
        
        # Parse configuration
        self._parse_config()
        
        # Validate that we're using ML format
        self._validate_format()
    
    def _parse_config(self):
        """Parse ICA configuration from config."""
        transformation_config = self.config.get('feature_transformation', {})
        transformations = transformation_config.get('transformations', 'None')
        
        # Determine ICA mode and parameters
        if 'ICA (retain 95% variance)' in transformations:
            self.ica_mode = 'variance'
            self.variance_retained = 0.95
        elif 'ICA (manual count)' in transformations:
            self.ica_mode = 'manual'
            # Get component count from config
            self.n_components = transformation_config.get('ica_components', 10)
        else:
            raise ValueError("ICA transformation not properly configured")
    
    def _validate_format(self):
        """Validate that we're using ML format."""
        output_format = self.config.get('feature_extraction', {}).get('output_format', 'analysis')
        
        if output_format == 'analysis':
            raise ValueError(
                "❌ ICATransformer is not yet supported for 'analysis' format. "
                "Please use 'ml' format or perform transformations manually in PySpark. "
                "Analysis format support will be added in future versions."
            )
    
    def fit(self, train_df: DataFrame) -> 'ICATransformer':
        """
        Fit the ICA transformer.
        
        Args:
            train_df: Training DataFrame
            
        Returns:
            Self for method chaining
        """
        # Identify feature columns (exclude metadata columns)
        self.feature_cols = self.get_feature_columns(train_df)
        
        print(f"🔧 ICATransformer: Fitting ICA on {len(self.feature_cols)} feature columns")
        print(f"   Mode: {self.ica_mode}")
        
        if self.ica_mode == 'variance':
            print(f"   Target variance: {self.variance_retained:.1%}")
        else:
            print(f"   Components: {self.n_components}")
        
        # Collect data to driver for ICA computation
        print("   ⚠️  Collecting data to driver for ICA computation...")
        feature_data = train_df.select(self.feature_cols).toPandas()
        
        # Standardize the data
        scaler = SklearnStandardScaler()
        scaled_data = scaler.fit_transform(feature_data)
        self.scaler_model = scaler
        
        # Determine number of components
        if self.ica_mode == 'variance':
            # For variance mode, we'll use max possible components and then select
            k = min(len(self.feature_cols), len(scaled_data))
        else:
            k = min(self.n_components, len(self.feature_cols), len(scaled_data))
        
        # Fit ICA
        ica = FastICA(n_components=k, random_state=42, max_iter=1000)
        ica_result = ica.fit_transform(scaled_data)
        self.ica_model = ica
        
        # Calculate explained variance if in variance mode
        if self.ica_mode == 'variance':
            # For ICA, we'll use the variance of the transformed components
            component_variances = np.var(ica_result, axis=0)
            total_variance = np.sum(component_variances)
            explained_variance_ratio = component_variances / total_variance
            cumulative_variance = np.cumsum(explained_variance_ratio)
            
            # Find number of components needed for target variance
            for i, cum_var in enumerate(cumulative_variance):
                if cum_var >= self.variance_retained:
                    self.n_components = i + 1
                    actual_variance = cum_var
                    break
            else:
                self.n_components = len(explained_variance_ratio)
                actual_variance = cumulative_variance[-1]
            
            print(f"   Selected {self.n_components} components")
            print(f"   Actual variance retained: {actual_variance:.1%}")
            
            # Recreate ICA with correct number of components
            if self.n_components != k:
                ica = FastICA(n_components=self.n_components, random_state=42, max_iter=1000)
                ica_result = ica.fit_transform(scaled_data)
                self.ica_model = ica
        
        self.is_fitted = True
        print(f"✅ ICATransformer fitted with {self.n_components} components")
        
        return self
    
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform the data using ICA.
        
        Args:
            df: DataFrame to transform
            
        Returns:
            Transformed DataFrame with ICA features
        """
        if not self.is_fitted:
            raise ValueError("Transformer must be fitted before calling transform()")
        
        if self.ica_model is None:
            raise ValueError("ICA model not available")
        
        # Collect data to driver for ICA transformation
        print("   ⚠️  Collecting data to driver for ICA transformation...")
        feature_data = df.select(self.feature_cols).toPandas()
        
        # Standardize the data using fitted scaler
        scaled_data = self.scaler_model.transform(feature_data)
        
        # Apply ICA transformation
        ica_result = self.ica_model.transform(scaled_data)
        
        # Convert back to PySpark DataFrame
        from pyspark.sql import SparkSession
        spark = SparkSession.getActiveSession()
        
        # Create DataFrame with ICA components
        ica_df = spark.createDataFrame(ica_result, [f"IC{i+1}" for i in range(self.n_components)])
        
        # Add metadata columns back
        metadata_df = df.select("SubjectID", "EpochID", "label")
        
        # Combine metadata with ICA features
        result_df = metadata_df.crossJoin(ica_df)
        
        print(f"✅ ICATransformer applied - reduced from {len(self.feature_cols)} to {self.n_components} components")
        
        return result_df
    
    def validate_config(self) -> bool:
        """
        Validate the configuration for ICA transformer.
        
        Returns:
            True if configuration is valid
        """
        # Check that transformation is enabled
        transformation_config = self.config.get('feature_transformation', {})
        transformations = transformation_config.get('transformations', 'None')
        
        if transformations == 'None':
            return False
            
        # Check that it's an ICA transformation
        if not any(ica_type in transformations for ica_type in ['ICA (retain 95% variance)', 'ICA (manual count)']):
            return False
            
        return True
