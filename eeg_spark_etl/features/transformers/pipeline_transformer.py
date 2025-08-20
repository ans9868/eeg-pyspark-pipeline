"""
Pipeline transformer that orchestrates multiple transformers.
"""

from typing import Any, Dict, List, Set, Tuple, Optional
from pyspark.sql import DataFrame
import random

from .base_transformer import BaseTransformer
from .dummy_transformer import DummyTransformer
from .minmax_transformer import MinMaxTransformer
from .pca_transformer import PCATransformer
from .ica_transformer import ICATransformer
from .zscore_transformer import ZScoreTransformer
from .spca_transformer import SPCATransformer
from ...utils import extract_subject_id


class TrainTestSplitManager:
    """
    Manages train/test splits based on configuration.
    
    This class handles the logic for determining which subjects belong to
    train vs test sets, preventing data leakage during transformations.
    """
    
    def __init__(self, config: Dict[str, Any]) -> None:
        """
        Initialize the split manager.
        
        Args:
            config: Configuration dictionary containing data leakage prevention settings
        """
        self.config = config
        self.train_subjects: Set[str] = set()
        self.test_subjects: Set[str] = set()
        self.all_subjects: Set[str] = set()
        self._parse_split_config()
    
    def _parse_split_config(self):
        """Parse the configuration to determine train/test splits."""
        data_leakage_config = self.config.get('data_leakage_prevention', {})
        strategy = data_leakage_config.get('strategy', 'Transform all data together')
        
        # If no split strategy, all subjects are train (no test set)
        if 'Transform all data together' in strategy:
            print("⚠️  WARNING: No train/test split configured - potential data leakage!")
            print("   All subjects will be used for both training and testing")
            return
        
        # Get all subjects from config
        self._extract_all_subjects()
        
        if '1 test/1 train split' in strategy:
            self._parse_single_split_config(data_leakage_config)
        else:
            print(f"⚠️  Unknown split strategy: {strategy}")
            print("   Defaulting to no split (potential data leakage)")
        
        # TODO: make it such that rest of config setup works here too
    
    def _extract_all_subjects(self):
        """Extract all subject IDs from the configuration."""
        groups = self.config.get('data_input', {}).get('groups', {})
        
        for group_name, file_paths in groups.items():
            for file_path in file_paths:
                subject_id = self._extract_subject_id(file_path)
                self.all_subjects.add(subject_id)
        
        print(f"📊 Found {len(self.all_subjects)} total subjects in configuration")
    
    def _extract_subject_id(self, file_path: str) -> str:
        """
        Extract subject ID from file path using the utility function.
        
        Args:
            file_path: Path to the EEG data file
            
        Returns:
            Subject ID string
        """
        return extract_subject_id(file_path)
    
    def _parse_single_split_config(self, data_leakage_config: Dict[str, Any]):
        """Parse single train/test split configuration."""
        single_split_method = data_leakage_config.get('single_split_method', '')
        
        if 'Manually select' in single_split_method:
            self._parse_manual_split(data_leakage_config)
        elif 'Automatically split' in single_split_method:
            self._parse_automatic_split(data_leakage_config)
        else:
            print(f"⚠️  Unknown single split method: {single_split_method}")
            print("   Defaulting to no split (potential data leakage)")
    
    def _parse_manual_split(self, data_leakage_config: Dict[str, Any]):
        """Parse manual test subject selection."""
        test_subjects_paths = data_leakage_config.get('test_subjects_paths', [])
        expected_count = data_leakage_config.get('test_subjects_count', 0)
        
        # Extract subject IDs from test paths
        for path in test_subjects_paths:
            subject_id = self._extract_subject_id(path)
            self.test_subjects.add(subject_id)
        
        # Validate count
        actual_count = len(self.test_subjects)
        if actual_count != expected_count:
            print(f"⚠️  Warning: Expected {expected_count} test subjects, found {actual_count}")
        
        # All other subjects are train
        self.train_subjects = self.all_subjects - self.test_subjects
        
        print(f"📊 Manual split: {len(self.train_subjects)} train, {len(self.test_subjects)} test subjects")
    
    def _parse_automatic_split(self, data_leakage_config: Dict[str, Any]):
        """Parse automatic test subject selection using explicit paths from config."""
        # Check if test_subjects_paths is available (from config-maker automatic selection)
        test_subjects_paths = data_leakage_config.get('test_subjects_paths', [])
        
        if test_subjects_paths:
            # Use the explicitly selected test subjects from config
            print(f"📊 Using explicit test subjects from config: {len(test_subjects_paths)} subjects")
            
            # Extract subject IDs from test paths
            for path in test_subjects_paths:
                subject_id = self._extract_subject_id(path)
                self.test_subjects.add(subject_id)
            
            # All other subjects are train
            self.train_subjects = self.all_subjects - self.test_subjects
            
            print(f"📊 Explicit split: {len(self.train_subjects)} train, {len(self.test_subjects)} test subjects")
            print(f"   Test subjects: {sorted(self.test_subjects)}")
            
        else:
            # Fallback to old automatic logic if no explicit paths (for backward compatibility)
            print("⚠️  No explicit test subjects paths provided - using fallback automatic split")
            test_subjects_count = data_leakage_config.get('test_subjects_count', 0)
            
            if test_subjects_count <= 0:
                print("⚠️  Invalid test subjects count, defaulting to no split")
                return
            
            if test_subjects_count >= len(self.all_subjects):
                print(f"⚠️  Test count ({test_subjects_count}) >= total subjects ({len(self.all_subjects)})")
                print("   Defaulting to no split")
                return
            
            # Randomly select test subjects
            all_subjects_list = list(self.all_subjects)
            random.seed(42)  # For reproducibility
            test_subjects_list = random.sample(all_subjects_list, test_subjects_count)
            
            self.test_subjects = set(test_subjects_list)
            self.train_subjects = self.all_subjects - self.test_subjects
            
            print(f"📊 Fallback automatic split: {len(self.train_subjects)} train, {len(self.test_subjects)} test subjects")
            print(f"   Test subjects: {sorted(self.test_subjects)}")
            print("   ⚠️  Note: Using fallback logic - consider updating config with explicit test subjects")
    
    def get_train_subjects(self) -> Set[str]:
        """Get set of train subject IDs."""
        return self.train_subjects
    
    def get_test_subjects(self) -> Set[str]:
        """Get set of test subject IDs."""
        return self.test_subjects
    
    def is_train_subject(self, subject_id: str) -> bool:
        """Check if a subject is in the train set."""
        return subject_id in self.train_subjects
    
    def is_test_subject(self, subject_id: str) -> bool:
        """Check if a subject is in the test set."""
        return subject_id in self.test_subjects
    
    def split_dataframe(self, df: DataFrame) -> Tuple[DataFrame, DataFrame]:
        """
        Split DataFrame into train and test based on subject IDs.
        
        Args:
            df: DataFrame with 'SubjectID' column
            
        Returns:
            Tuple of (train_df, test_df)
        """
        if not self.train_subjects and not self.test_subjects:
            # No split configured, return same DataFrame for both
            return df, df
        
        from pyspark.sql.functions import col
        
        train_df = df.filter(col("SubjectID").isin(list(self.train_subjects)))
        test_df = df.filter(col("SubjectID").isin(list(self.test_subjects)))
        
        return train_df, test_df


class FeaturePipeline(BaseTransformer):
    """
    Pipeline that orchestrates multiple transformers.
    
    This class builds a pipeline of transformers based on the configuration
    and applies them in sequence with proper train/test splitting.
    """
    
    def __init__(self, config: Dict[str, Any]) -> None:
        """
        Initialize the feature pipeline.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.transformers: List[BaseTransformer] = []
        self.split_manager: TrainTestSplitManager = TrainTestSplitManager(config)
        self._build_pipeline()
    
    def _build_pipeline(self):
        """Build transformer pipeline from configuration."""
        transformation_config = self.config.get('feature_transformation', {})
        transformations = transformation_config.get('transformations', 'None')
        
        if transformations == 'None':
            print("ℹ️  No transformations configured - returning original data")
            return
        
        print(f"🔧 Building transformation pipeline for: {transformations}")
        
        # Parse transformation string and create appropriate transformers
        if 'Dummy (+1)' in transformations:
            print("   ➕ Adding DummyTransformer (+1)")
            transformer = DummyTransformer(self.config)
            transformer.set_split_manager(self.split_manager)
            self.transformers.append(transformer)
        
        if 'MinMax scaler' in transformations:
            print("   📊 Adding MinMaxTransformer")
            transformer = MinMaxTransformer(self.config)
            transformer.set_split_manager(self.split_manager)
            self.transformers.append(transformer)
        
        if 'Z-score standardization' in transformations:
            print("   📈 Adding ZScoreTransformer")
            transformer = ZScoreTransformer(self.config)
            transformer.set_split_manager(self.split_manager)
            self.transformers.append(transformer)
        
        if 'PCA (retain 95% variance)' in transformations or 'PCA (manual count)' in transformations:
            print("   🔍 Adding PCATransformer")
            transformer = PCATransformer(self.config)
            transformer.set_split_manager(self.split_manager)
            self.transformers.append(transformer)
        
        if 'ICA (retain 95% variance)' in transformations or 'ICA (manual count)' in transformations:
            print("   🧠 Adding ICATransformer")
            transformer = ICATransformer(self.config)
            transformer.set_split_manager(self.split_manager)
            self.transformers.append(transformer)
        
        if 'SPCA (manual count)' in transformations:
            print("   🎯 Adding SPCATransformer")
            transformer = SPCATransformer(self.config)
            transformer.set_split_manager(self.split_manager)
            self.transformers.append(transformer)
        
        if not self.transformers:
            print(f"⚠️  Unknown transformation: {transformations}")
            print("   Available transformations: 'Dummy (+1)', 'MinMax scaler', 'Z-score standardization', 'PCA (retain 95% variance)', 'PCA (manual count)', 'ICA (retain 95% variance)', 'ICA (manual count)', 'SPCA (manual count)'")
            raise ValueError(f"Unknown transformation: {transformations}")
    
    def fit(self, train_df: DataFrame) -> 'FeaturePipeline':
        """
        Fit all transformers in the pipeline.
        
        Args:
            train_df: Training DataFrame
            
        Returns:
            Self for method chaining
        """
        if not self.transformers:
            print("ℹ️  No transformers in pipeline - skipping fit")
            self.is_fitted = True
            return self
        
        print(f"🔧 Fitting {len(self.transformers)} transformers...")
        
        # Fit each transformer in sequence
        for i, transformer in enumerate(self.transformers):
            print(f"   [{i+1}/{len(self.transformers)}] Fitting {transformer.__class__.__name__}")
            transformer.fit(train_df)
        
        self.is_fitted = True
        print("✅ All transformers fitted successfully")
        
        return self
    
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform data through all transformers in the pipeline.
        
        Args:
            df: DataFrame to transform
            
        Returns:
            Transformed DataFrame
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before calling transform()")
        
        if not self.transformers:
            print("ℹ️  No transformers in pipeline - returning original data")
            return df
        
        print(f"🔄 Transforming data through {len(self.transformers)} transformers...")
        
        # Apply each transformer in sequence
        transformed_df = df
        for i, transformer in enumerate(self.transformers):
            print(f"   [{i+1}/{len(self.transformers)}] Applying {transformer.__class__.__name__}")
            transformed_df = transformer.transform(transformed_df)
        
        print("✅ Pipeline transformation completed")
        
        return transformed_df
    
    def fit_transform(self, train_df: DataFrame, test_df: Optional[DataFrame] = None) -> Tuple[DataFrame, DataFrame]:
        """
        Fit on train data and transform both train and test data.
        
        Args:
            train_df: Training DataFrame
            test_df: Test DataFrame (optional when we transform all data together)
            
        Returns:
            Tuple of (transformed_train_df, transformed_test_df)
        """
        # Split data into train and test if test_df not provided
        if test_df is None:
            train_df, test_df = self.split_manager.split_dataframe(train_df)
        
        print(f"📊 Data split: {train_df.count()} train samples, {test_df.count()} test samples")
        
        # Fit on train data only
        self.fit(train_df)
        
        # Transform both train and test
        transformed_train = self.transform(train_df)
        transformed_test = self.transform(test_df)
        
        return transformed_train, transformed_test
    
    def validate_config(self) -> bool:
        """
        Validate the configuration for the pipeline.
        
        Returns:
            True if configuration is valid
        """
        # Validate each transformer in the pipeline
        for transformer in self.transformers:
            if not transformer.validate_config():
                return False
        
        return True
