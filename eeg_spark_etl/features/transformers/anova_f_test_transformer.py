"""
ANOVA F-test transformer using PySpark ML UnivariateFeatureSelector.
"""

from typing import Any, Dict, Optional, Union
from pyspark.sql import DataFrame
from pyspark.sql.functions import concat, col, lit, when
from pyspark.ml.feature import StringIndexer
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
    Statistical Test Selection (based on PySpark's UnivariateFeatureSelector):
    - featureType='continuous' + labelType='categorical' → ANOVA F-test (f_classif from sklearn)
    - featureType='continuous' + labelType='continuous' → F-value (f_regression from sklearn)
    - featureType='categorical' + labelType='categorical' → Chi-square test (chi2 from sklearn)
    
    ANOVA Target Label Column Configuration:
    - Uses the column specified in config.anova_label_column
    - Two supported use cases:
      1. Group classification: target_label_column = "Group" (uses Group column directly)
      2. Subject fingerprinting: target_label_column = "temp_subject_id" (creates temporary column)
    
    Use Cases:
    - Group classification: Uses "Group" column directly for disease vs. control classification
    - Subject fingerprinting: Creates "temp_subject_id" (SubjectID_Group) to test for subject memorization
    
    Special Handling:
    - For SubjectID fingerprinting: Creates temporary 'temp_subject_id' column (SubjectID_Group)
    - Temporary column is automatically cleaned up after transformation
    - Feature type is automatically set to 'continuous' for continuous EEG features
    - Label type is configurable via config.anova_label_type ('categorical' or 'continuous')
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
        self.label_type = None  # Will be set from config
        self.feature_type = None  # Will be set based on label_type
        self.target_label_column = None  # Will be set from config (e.g., "Group" or "temp_subject_id")
        self.anova_target_label_column = None  # The actual column to use for UnivariateFeatureSelector
        self.temp_column_created = False  # Track if we created temp_subject_id column
        self.anova_column_created = False  # Track if we created a new ANOVA label column
        self._parse_config()
        self._validate_format()

    
    def _parse_config(self):
        """Parse ANOVA F-test configuration from config."""
        # Get selection mode and threshold from config
        self.selection_mode = self.config.anova_selection_mode
        self.selection_threshold = self.config.anova_selection_threshold
        
        # Get the target label column and type from config
        self.target_label_column = self.config.anova_label_column
        self.label_type = self.config.anova_label_type
        
        # Set feature type based on label type to select correct statistical test
        # From PySpark docs:
        # - featureType='continuous' + labelType='categorical' → ANOVA F-test (f_classif)
        # - featureType='continuous' + labelType='continuous' → F-value (f_regression)
        # - featureType='categorical' + labelType='categorical' → Chi-square test
        if self.label_type == 'categorical':
            self.feature_type = 'continuous'  # For ANOVA F-test (f_classif)
        elif self.label_type == 'continuous':
            self.feature_type = 'continuous'  # For F-value (f_regression)
        else:
            raise ValueError(f"❌ Unsupported label type '{self.label_type}'. Expected 'categorical' or 'continuous'")
        
        print(f"🔧 ANOVA F-test configuration:")
        print(f"   Selection mode: {self.selection_mode}")
        print(f"   Selection threshold: {self.selection_threshold}")
        print(f"   Label type: {self.label_type}")
        print(f"   Feature type: {self.feature_type}")
        print(f"   Target label column: {self.target_label_column}")
    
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
            train_df: Training DataFrame with DenseVector features and label column
                     (can be string or numeric labels depending on use case)
            
        Returns:
            Self for method chaining
        """
        # Validate that we have the expected DenseVector schema
        if "features" not in train_df.columns:
            raise ValueError("❌ Expected 'features' column with DenseVector not found in DataFrame")
        
        # Determine which label column to use for ANOVA F-test
        # Strategy: Use existing hot-encoded labels when they match our use case, create new ones when they don't
        working_df = train_df
        experiment_type = self.config.experiment_type
        
        if experiment_type == "ML Classification" and self.target_label_column == "Group":
            # Case 1: ML Classification + Group ANOVA = use existing 'label' column (hot-encoded groups)D
            self.anova_target_label_column = "label"
            print(f"   ✅ Using existing 'label' column (hot-encoded groups) for group classification ANOVA")
            
        elif experiment_type == "ML Fingerprinting" and self.target_label_column == "SubjectID":
            # Case 2: ML Fingerprinting + Subject ANOVA = use existing 'label' column (hot-encoded subjects)
            self.anova_target_label_column = "label"
            print(f"   ✅ Using existing 'label' column (hot-encoded subjects) for subject fingerprinting ANOVA")
            
        else:
            # Case 3: Mismatch - need to create new ANOVA label column
            if experiment_type == "ML Classification":
                # ML Classification but want Subject ANOVA - create hot-encoded SubjectID column
                self.anova_target_label_column = "anova_subject_label"
                print(f"   🔧 Creating new 'anova_subject_label' column (hot-encoded SubjectIDs) for subject ANOVA")
                
                # Create hot-encoded SubjectID column
                string_indexer = StringIndexer(inputCol="SubjectID", outputCol="anova_subject_label")
                string_indexer_model = string_indexer.fit(train_df)
                working_df = string_indexer_model.transform(train_df)
                self.anova_column_created = True
                
            elif experiment_type == "ML Fingerprinting":
                # ML Fingerprinting but want Group ANOVA - create hot-encoded Group column
                self.anova_target_label_column = "anova_group_label"
                print(f"   🔧 Creating new 'anova_group_label' column (hot-encoded Groups) for group ANOVA")
                
                # Create hot-encoded Group column
                string_indexer = StringIndexer(inputCol="Group", outputCol="anova_group_label")
                string_indexer_model = string_indexer.fit(train_df)
                working_df = string_indexer_model.transform(train_df)
                self.anova_column_created = True
                
            else:
                raise ValueError(f"❌ Unsupported experiment type: '{experiment_type}'. Expected 'ML Classification' or 'ML Fingerprinting'")
        
        if self.anova_target_label_column not in working_df.columns:
            raise ValueError(f"❌ Expected '{self.anova_target_label_column}' column not found in DataFrame")
        
        # Check label column data type and handle both string and numeric labels
        if self.anova_target_label_column not in working_df.schema.fieldNames():
            raise ValueError(f"❌ Label column '{self.anova_target_label_column}' not found in DataFrame schema")
        
        label_field = working_df.schema[self.anova_target_label_column]
        
        # Validate label column data type matches expected label type
        label_data_type = str(label_field.dataType)
        if self.label_type == "categorical":
            if "StringType" in label_data_type:
                print(f"   ✅ Using string labels from '{self.anova_target_label_column}' column (categorical ANOVA)")
            elif any(t in label_data_type for t in ["IntegerType", "DoubleType", "FloatType", "LongType"]):
                print(f"   ✅ Using integer labels from '{self.anova_target_label_column}' column (categorical ANOVA)")
                print(f"   📝 Note: Integer SubjectIDs will be treated as categorical groups for ANOVA")
            else:
                raise ValueError(
                    f"❌ Unsupported label data type '{label_data_type}' for categorical ANOVA. "
                    "Expected StringType or IntegerType for categorical labels. "
                    "Supported types: StringType, IntegerType, DoubleType, FloatType, LongType"
                )
        elif self.label_type == "continuous":
            raise ValueError(f"❌ Continuous ANOVA is not supported for ANOVA F-test transformer. Please use a different transformer.")

        else:
            raise ValueError(f"❌ Unknown label type '{self.label_type}'. Expected 'categorical' or 'continuous'")
        
        # Verify the features column is VectorUDT
        if "features" not in working_df.schema.fieldNames():
            raise ValueError("❌ 'features' column not found in DataFrame schema")
        

        print(f"🔧 ANOVA F-test: Fitting UnivariateFeatureSelector")
        print(f"   Selection mode: {self.selection_mode}")
        print(f"   Selection threshold: {self.selection_threshold}")
        print(f"   Feature type: {self.feature_type}")
        print(f"   Label type: {self.label_type}")
        print(f"   ANOVA target label column: {self.anova_target_label_column}")
        
        # Get feature dimension from first row
        first_row = working_df.select("features").first()
        if first_row is None:
            raise ValueError("❌ No data found in training DataFrame")
        
        sample_features = first_row[0]
        if sample_features is None:
            raise ValueError("❌ 'features' column contains NULL values")
        
        feature_dim = len(sample_features.toArray())
        if feature_dim == 0:
            raise ValueError("❌ Feature vector is empty (0 dimensions)")
        
        print(f"   Feature dimension: {feature_dim}")
        print(f"   Training samples: {working_df.count()}")
        
        # Create UnivariateFeatureSelector with the ANOVA target label column
        selector = UnivariateFeatureSelector(
            featuresCol="features",
            outputCol="selected_features",
            labelCol=self.anova_target_label_column,  # Use the ANOVA target label column (Group or temp_subject_id)
            selectionMode=self.selection_mode
        ).setFeatureType(self.feature_type).setLabelType(self.label_type).setSelectionThreshold(self.selection_threshold)
        
        # Fit the selector on training data
        self.selector_model = selector.fit(working_df)
        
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
        
        # Handle temporary column creation for transform if needed
        working_df = df
        experiment_type = self.config.experiment_type
        
        # Create ANOVA label column if needed for transform
        if self.anova_column_created:
            if self.anova_target_label_column == "anova_subject_label":
                print(f"   🔧 Creating 'anova_subject_label' column for transform")
                string_indexer = StringIndexer(inputCol="SubjectID", outputCol="anova_subject_label")
                string_indexer_model = string_indexer.fit(df)
                working_df = string_indexer_model.transform(df)
            elif self.anova_target_label_column == "anova_group_label":
                print(f"   🔧 Creating 'anova_group_label' column for transform")
                string_indexer = StringIndexer(inputCol="Group", outputCol="anova_group_label")
                string_indexer_model = string_indexer.fit(df)
                working_df = string_indexer_model.transform(df)
        
        # Apply the fitted selector
        transformed_df = self.selector_model.transform(working_df)
        
        # Rename selected_features to features and drop original features column
        final_df = transformed_df.drop("features").withColumnRenamed("selected_features", "features")
        
        # Clean up temporary ANOVA columns if we created them
        if self.anova_column_created and self.anova_target_label_column in final_df.columns:
            print(f"   🧹 Cleaning up temporary '{self.anova_target_label_column}' column")
            final_df = final_df.drop(self.anova_target_label_column)
        
        print(f"✅ ANOVA F-test applied - reduced to {len(self.selector_model.selectedFeatures)} features")
        
        return final_df
    
    def validate_config(self) -> bool:
        """
        Validate the configuration for ANOVA F-test transformer.
        
        Returns:
            True if configuration is valid
        """
        # Check if ANOVA F-test transformation is enabled
        transformations = self.config.transformations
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
