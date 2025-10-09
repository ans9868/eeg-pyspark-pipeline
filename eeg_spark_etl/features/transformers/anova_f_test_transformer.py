"""
ANOVA F-test transformer using PySpark ML UnivariateFeatureSelector.
"""

from typing import Any, Dict, Optional, Union
from pyspark.sql import DataFrame
from pyspark.ml.feature import UnivariateFeatureSelector
from pyspark.ml.linalg import VectorUDT

from .base_transformer import BaseTransformer

# Import UnifiedConfigHandler for type hints
try:
    from config_handler import UnifiedConfigHandler
except ImportError:
    # Fallback for when config_handler is not available
    UnifiedConfigHandler = None


class ANOVA_FTestTransformer(BaseTransformer):
    """
    ANOVA F-test transformer using PySpark ML UnivariateFeatureSelector.
    
    Supports multiple selection modes:
    - numTopFeatures: Select top N features
    - percentile: Select top X% of features
    - fpr: False Positive Rate (p-value threshold)
    - fdr: False Discovery Rate (Benjamini-Hochberg procedure)
    - fwe: Familywise Error Rate (adjusted p-value threshold)
    
    Works with ML format using DenseVector features column.
    Uses categorical labels for both group classification and subject fingerprinting.
    Expects numeric labels (one-hot encoded) - throws error if string labels are provided.
    """
    
    def __init__(self, config: 'UnifiedConfigHandler') -> None:
        """
        Initialize the ANOVA F-test transformer.
        
        Args:
            config: UnifiedConfigHandler instance
        """
        super().__init__(config)
        self.selector_model = None
        self.selection_mode = None
        self.selection_threshold = None
        self.label_type = None
        self._parse_config()
        self._validate_format()
    
    def _parse_config(self):
        """Parse ANOVA F-test configuration from config."""
        # Get selection mode and threshold from config
        self.selection_mode = self.config.anova_selection_mode
        self.selection_threshold = self.config.anova_selection_threshold
        self.label_type = "categorical"  # Always categorical for EEG pipeline
        
        print(f"🔧 ANOVA F-test configuration:")
        print(f"   Selection mode: {self.selection_mode}")
        print(f"   Selection threshold: {self.selection_threshold}")
        print(f"   Label type: {self.label_type}")
        print(f"   Use case: {self.config.anova_use_case}")
    
    def _validate_format(self):
        """Validate that we're using ML format."""
        if self.config.output_format == 'analysis':
            raise ValueError(
                "❌ ANOVA F-test transformer not yet supported for 'analysis' format. "
                "Please use 'ml' format or perform transformations manually in PySpark. "
                "Analysis format support will be added in future versions."
            )
    
    def fit(self, train_df: DataFrame) -> 'ANOVA_FTestTransformer':
        """
        Fit the ANOVA F-test selector on training data.
        
        Args:
            train_df: Training DataFrame with DenseVector features and numeric label column
            
        Returns:
            Self for method chaining
        """
        # Validate that we have the expected DenseVector schema
        if "features" not in train_df.columns:
            raise ValueError("❌ Expected 'features' column with DenseVector not found in DataFrame")
        
        if "label" not in train_df.columns:
            raise ValueError("❌ Expected 'label' column not found in DataFrame")
        
        # Check if label column is numeric (expects one-hot encoded labels)
        label_field = None
        for field in train_df.schema.fields:
            if field.name == "label":
                label_field = field
                break
        
        if label_field and str(label_field.dataType) == "StringType":
            raise ValueError(
                "❌ ANOVA F-test transformer expects numeric labels (one-hot encoded). "
                "String labels are not supported. Please ensure your pipeline provides numeric labels."
            )
        
        # Verify the features column is VectorUDT
        features_field = None
        for field in train_df.schema.fields:
            if field.name == "features":
                features_field = field
                break
        
        if features_field is None or not isinstance(features_field.dataType, VectorUDT):
            raise ValueError("❌ 'features' column must be of type VectorUDT (DenseVector)")
        
        print(f"🔧 ANOVA F-test: Fitting UnivariateFeatureSelector")
        print(f"   Selection mode: {self.selection_mode}")
        print(f"   Selection threshold: {self.selection_threshold}")
        print(f"   Label type: {self.label_type}")
        
        # Get feature dimension from first row
        first_row = train_df.select("features").first()
        if first_row is None:
            raise ValueError("❌ No data found in training DataFrame")
        
        sample_features = first_row[0]
        if sample_features is None:
            raise ValueError("❌ 'features' column contains NULL values")
        
        feature_dim = len(sample_features.toArray())
        if feature_dim == 0:
            raise ValueError("❌ Feature vector is empty (0 dimensions)")
        
        print(f"   Feature dimension: {feature_dim}")
        print(f"   Training samples: {train_df.count()}")
        
        # Create UnivariateFeatureSelector
        selector = UnivariateFeatureSelector(
            featuresCol="features",
            outputCol="selected_features",
            labelCol="label",
            selectionMode=self.selection_mode
        ).setFeatureType("continuous").setLabelType(self.label_type).setSelectionThreshold(self.selection_threshold)
        
        # Fit the selector on training data
        self.selector_model = selector.fit(train_df)
        
        # Get selected features info
        selected_features = self.selector_model.selectedFeatures
        print(f"   Selected {len(selected_features)} features out of {feature_dim}")
        print(f"   Selected feature indices: {selected_features[:10]}{'...' if len(selected_features) > 10 else ''}")
        
        self.is_fitted = True
        print(f"✅ ANOVA F-test transformer fitted successfully")
        
        return self
    
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform data using fitted ANOVA F-test selector.
        
        Args:
            df: DataFrame with DenseVector features to transform
            
        Returns:
            Transformed DataFrame with selected features
        """
        if not self.is_fitted:
            raise ValueError("Transformer must be fitted before calling transform()")
        
        if "features" not in df.columns:
            raise ValueError("❌ Expected 'features' column with DenseVector not found in DataFrame")
        
        print(f"🔄 Applying ANOVA F-test feature selection...")
        
        # Apply the fitted selector
        transformed_df = self.selector_model.transform(df)
        
        # Rename selected_features to features and drop original features column
        final_df = transformed_df.drop("features").withColumnRenamed("selected_features", "features")
        
        print(f"✅ ANOVA F-test applied - reduced to {len(self.selector_model.selectedFeatures)} features")
        
        return final_df
    
    def validate_config(self) -> bool:
        """
        Validate the configuration for ANOVA F-test transformer.
        
        Returns:
            True if configuration is valid
        """
        # Check if ANOVA F-test transformation is enabled
        transformations = self.config.transform_features_flag
        if isinstance(transformations, str):
            transformations = [transformations]
        
        return "ANOVA F-test" in transformations
    
    def get_transformer_type(self) -> str:
        """Get transformer type for pipeline ordering validation."""
        return 'dimensionality_reduction'
    
    def get_output_dimension(self) -> Optional[int]:
        """Get the output feature dimension after ANOVA F-test selection."""
        if self.is_fitted and self.selector_model:
            return len(self.selector_model.selectedFeatures)
        return None
    
    def get_input_dimension(self) -> Optional[int]:
        """Get the input feature dimension ANOVA F-test expects (flexible)."""
        return None  # ANOVA F-test can handle any input dimension
