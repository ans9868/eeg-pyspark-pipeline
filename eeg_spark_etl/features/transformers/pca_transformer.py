"""
PCA transformer for dimensionality reduction using PySpark ML.
"""

from typing import Any, Dict, List, Optional
from pyspark.ml import Pipeline, PipelineModel
from typing import Union
from pyspark.sql import DataFrame
from pyspark.sql.functions import col, udf
from pyspark.sql.types import DoubleType, ArrayType
from pyspark.ml.feature import PCA, VectorAssembler, StandardScaler
from pyspark.ml.functions import vector_to_array
from pyspark.ml import Pipeline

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
        self.feature_cols = None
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
        transformation_config = self.config.get('feature_transformation', {})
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
        # Identify feature columns (exclude metadata columns)
        self.feature_cols = self.get_feature_columns(train_df)
        
        print(f"🔧 PCATransformer: Fitting PCA on {len(self.feature_cols)} feature columns")
        print(f"   Mode: {self.pca_mode}")
        
        if self.pca_mode == 'variance':
            print(f"   Target variance: {self.variance_retained:.1%}")
        else:
            print(f"   Components: {self.n_components}")
        
        # Create vector assembler for features
        vector_assembler = VectorAssembler(
            inputCols=self.feature_cols,
            outputCol="features",
            handleInvalid="skip"
        )
        
        # Create standard scaler (PCA works better with standardized data)
        scaler = StandardScaler(
            inputCol="features",
            outputCol="scaled_features",
            withStd=True,
            withMean=True
        )
        
        # Determine number of components for PCA
        if self.pca_mode == 'variance':
            # For variance mode, we'll use max possible components and then select
            k = min(len(self.feature_cols), train_df.count())
        else:
            k = min(self.n_components, len(self.feature_cols), train_df.count())
        
        # Create PCA
        pca = PCA(
            inputCol="scaled_features",
            outputCol="pca_features",
            k=k
        )
        
        # Create pipeline
        pipeline = Pipeline(stages=[vector_assembler, scaler, pca])
        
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
                pipeline = Pipeline(stages=[vector_assembler, scaler, pca])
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
        
        # Apply PCA transformation
        transformed_df = self.pipeline_model.transform(df)
        
        # Convert PCA features back to individual columns
        @udf(returnType=ArrayType(DoubleType()))
        def vector_to_list(vector):
            """Convert vector to list of doubles."""
            if vector is not None:
                return vector.toArray().tolist()
            return None
        
        # Extract PCA features as individual columns
        pca_df = transformed_df.select(
            "SubjectID", "EpochID", "label",
            vector_to_list(col("pca_features")).alias("pca_features_list")
        )
        
        # Create individual PCA component columns
        for i in range(self.n_components):
            pca_df = pca_df.withColumn(
                f"PC{i+1}",
                col("pca_features_list")[i]
            )
        
        # Drop the list column and keep only individual components
        final_columns = ["SubjectID", "EpochID", "label"] + [f"PC{i+1}" for i in range(self.n_components)]
        result_df = pca_df.select(*final_columns)
        
        print(f"✅ PCATransformer applied - reduced from {len(self.feature_cols)} to {self.n_components} components")
        
        return result_df
    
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
