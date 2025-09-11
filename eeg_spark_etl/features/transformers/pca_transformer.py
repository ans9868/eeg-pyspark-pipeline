"""
PCA transformer for dimensionality reduction using PySpark ML.
"""

from typing import Any, Dict, List, Optional
from pyspark.ml import Pipeline, PipelineModel
from typing import Union
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, udf
from pyspark.sql.types import DoubleType, ArrayType
from pyspark.ml.feature import PCA, StandardScaler
from pyspark.ml import Pipeline
from pyspark.ml.linalg import VectorUDT

from .base_transformer import BaseTransformer


class PCATransformer(BaseTransformer):
    """
    PCA transformer for dimensionality reduction.
    
    Supports two modes:
    1. Variance retention: Automatically determine components to retain specified variance
    2. Manual count: Use specified number of components
    """
    
    def __init__(self, config: Dict[str, Any]) -> None:
        """
        Initialize the PCA transformer.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.pca_model = None
        self.scaler_model: Optional[PipelineModel] = None
        self.pipeline_model: Optional[PipelineModel] = None
        self.n_components: Optional[int] = None
        self.variance_retained: Optional[float] = None
        self.pca_mode = None  # 'variance' or 'manual'
        
        # Parse configuration
        self._parse_config()
        
        # Validate that we're using ML format
        self._validate_format()
    
    def _parse_config(self):
        """Parse PCA configuration from config."""
        if hasattr(self, 'use_config_handler') and self.use_config_handler:
            transformation_config = self.config.get_feature_transformation_config()
        else:
            transformation_config = getattr(self, 'raw_config', self.config).get('feature_transformation', {})
        transformations = transformation_config.get('transformations', 'None')
        
        # Determine PCA mode and parameters
        if 'PCA (retain 95% variance)' in transformations:
            self.pca_mode = 'variance'
            self.variance_retained = 0.95
        elif 'PCA (manual count)' in transformations:
            self.pca_mode = 'manual'
            # Get component count from config
            self.n_components = transformation_config.get('pca_components', 10)
        else:
            raise ValueError("PCA transformation not properly configured")
    
    def _validate_format(self):
        """Validate that we're using ML format."""
        output_format = self.config.get('feature_extraction', {}).get('output_format', 'analysis')
        
        if output_format == 'analysis':
            raise ValueError(
                "❌ PCATransformer is not yet supported for 'analysis' format. "
                "Please use 'ml' format or perform transformations manually in PySpark. "
                "Analysis format support will be added in future versions."
            )
    
    def fit(self, train_df: DataFrame) -> 'PCATransformer':
        """
        Fit the PCA transformer.
        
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
        
        print(f"🔧 PCATransformer: Fitting PCA on DenseVector features")
        print(f"   Mode: {self.pca_mode}")
        
        if self.pca_mode == 'variance':
            print(f"   Target variance: {self.variance_retained:.1%}")
        else:
            print(f"   Components: {self.n_components}")
        
        # Create standard scaler (PCA works better with standardized data)
        scaler = StandardScaler(
            inputCol="features",
            outputCol="scaled_features",
            withStd=True,
            withMean=True
        )
        
        # Get feature dimension from first row
        first_row = train_df.select("features").first()
        if first_row is None:
            raise ValueError("❌ No data found in training DataFrame. Please check if the DataFrame is empty or if the 'features' column exists.")
        
        sample_features = first_row[0]
        if sample_features is None:
            raise ValueError("❌ 'features' column contains NULL values. Please check your data preprocessing.")
        
        feature_dim = len(sample_features.toArray())
        if feature_dim == 0:
            raise ValueError("❌ Feature vector is empty (0 dimensions). Please check your feature extraction.")
        
        print(f"   Feature dimension: {feature_dim}")
        print(f"   Training samples: {train_df.count()}")
        
        # Determine number of components for PCA
        if self.pca_mode == 'variance':
            # For variance mode, we'll use max possible components and then select
            k = min(feature_dim, train_df.count())
        else:
            k = min(self.n_components, feature_dim, train_df.count())
        
        # Create PCA
        pca = PCA(
            inputCol="scaled_features",
            outputCol="pca_features",
            k=k
        )
        
        # Create pipeline
        pipeline = Pipeline(stages=[scaler, pca])
        
        # Fit pipeline
        self.pipeline_model = pipeline.fit(train_df)
        
        # Get the PCA model to extract information
        pca_model = self.pipeline_model.stages[-1]
        self.pca_model = pca_model
        
        # Calculate explained variance if in variance mode
        if self.pca_mode == 'variance':
            explained_variance = pca_model.explainedVariance.toArray()
            cumulative_variance = explained_variance.cumsum()
            
            # Find number of components needed for target variance
            for i, cum_var in enumerate(cumulative_variance):
                if cum_var >= self.variance_retained:
                    self.n_components = i + 1
                    actual_variance = cum_var
                    break
            else:
                self.n_components = len(explained_variance)
                actual_variance = cumulative_variance[-1]
            
            print(f"   Selected {self.n_components} components")
            print(f"   Actual variance retained: {actual_variance:.1%}")
            
            # Recreate PCA with correct number of components
            if self.n_components != k:
                pca = PCA(
                    inputCol="scaled_features",
                    outputCol="pca_features",
                    k=self.n_components
                )
                pipeline = Pipeline(stages=[scaler, pca])
                self.pipeline_model = pipeline.fit(train_df)
                self.pca_model = self.pipeline_model.stages[-1]
        
        self.is_fitted = True
        print(f"✅ PCATransformer fitted with {self.n_components} components")
        
        return self
    
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform the data using PCA.
        
        Args:
            df: DataFrame to transform
            
        Returns:
            Transformed DataFrame with PCA features
        """
        if not self.is_fitted:
            raise ValueError("Transformer must be fitted before calling transform()")
        
        if self.pipeline_model is None:
            raise ValueError("PCA pipeline model not available")
        
        if "features" not in df.columns:
            raise ValueError("❌ Expected 'features' column with DenseVector not found in DataFrame")
        
        print(f"🔄 Applying PCA transformation to DenseVector features...")
        
        # Apply PCA transformation
        transformed_df = self.pipeline_model.transform(df)
        
        # Rename pca_features to features and drop intermediate columns
        final_df = transformed_df.drop("features", "scaled_features").withColumnRenamed("pca_features", "features")
        
        print(f"✅ PCATransformer applied - reduced to {self.n_components} components")
        
        return final_df
    
    def validate_config(self) -> bool:
        """
        Validate the configuration for PCA transformer.
        
        Returns:
            True if configuration is valid
        """
        # Check that transformation is enabled
        transformation_config = self.config.get('feature_transformation', {})
        transformations = transformation_config.get('transformations', 'None')
        
        if transformations == 'None':
            return False
            
        # Check that it's a PCA transformation
        if not any(pca_type in transformations for pca_type in ['PCA (retain 95% variance)', 'PCA (manual count)']):
            return False
            
        return True
    
    def get_transformer_type(self) -> str:
        """Get transformer type for pipeline ordering validation."""
        return 'dimensionality_reduction'
    
    def get_output_dimension(self) -> Optional[int]:
        """Get the output feature dimension after PCA transformation."""
        if self.is_fitted and self.n_components is not None:
            return self.n_components
        return None
    
    def get_input_dimension(self) -> Optional[int]:
        """Get the input feature dimension PCA expects (flexible)."""
        return None  # PCA can handle any input dimension
