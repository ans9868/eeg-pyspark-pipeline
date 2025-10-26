"""
Pipeline transformer that orchestrates multiple transformers.
"""

from typing import Any, Dict, List, Set, Tuple, Optional, Union
from pyspark.sql import DataFrame
import random

from .base_transformer import BaseTransformer
from .dummy_transformer import DummyTransformer
from .minmax_transformer import MinMaxTransformer
from .pca_transformer import PCATransformer

from .standard_scaler_transformer import StandardScalerTransformer
from .robust_scaler_transformer import RobustScalerTransformer
from .normalizer_transformer import NormalizerTransformer
from .log1p_transformer import Log1pTransformer
from .svd_transformer import SVDTransformer
from .anova_f_test_transformer import ANOVA_FTestTransformer
try:
    from ...utils import extract_subject_id
except ImportError:
    # Fallback for when running as standalone module
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent.parent.parent))
    from utils import extract_subject_id

# Import UnifiedConfigHandler for type hints
try:
    from config_handler import UnifiedConfigHandler
except ImportError:
    # Fallback for when config_handler is not available
    UnifiedConfigHandler = None


class TrainTestSplitManager:
    """
    Manages train/test splits based on configuration.
    
    This class handles the logic for determining which subjects belong to
    train vs test sets, preventing data leakage during transformations.
    """
    
    def __init__(self, config: 'UnifiedConfigHandler') -> None:
        """
        Initialize the split manager.

        Args:
            config: UnifiedConfigHandler instance
        """
        self.config = config
        self.train_subjects: Set[str] = set()
        self.test_subjects: Set[str] = set()
        self.all_subjects: Set[str] = set()

        # Within-subject split parameters
        self.within_subject_split = False
        self.train_ratio = None # type: ignore
        self.test_ratio = None # type: ignore
        self.split_seed = None # type: ignore
        self.split_method = None # type: ignore
        
        # Post-transformation split flag (for transform-all-together strategy)
        self.post_transform_split = False


        # Use UnifiedConfigHandler
        self.use_config_handler = True # ! is this necessary?

        self._parse_split_config()
    
    def _parse_split_config(self):
        """Parse the configuration to determine train/test splits."""
        strategy = self.config.data_leakage_strategy

        print(f"🔍 SplitManager: Strategy = '{strategy}'")
        
        # Check for Transform all data together strategy
        if 'Transform all data together' in strategy:
            # Check if optional intra_test_train_split is configured
            dlp_config = self.config.get_data_transformation_strategy_config()
            if 'intra_test_train_split' in dlp_config:
                print("🎯 Transform all data together with optional intra-test-train split detected")
                print("   Transformers will fit on all data, then split for evaluation")
                self._parse_transform_all_together_config()
            else:
                print("⚠️  WARNING: No train/test split configured - potential data leakage!")
                print("   All subjects will be used for both training and testing")
                print("   This means transformers will fit on the same data they transform")
            return
        
        # Get all subjects from config
        self._extract_all_subjects()
        
        if '1 test/1 train split' in strategy:
            if self.use_config_handler:
                # For config handler, we need to get the raw config for legacy function
                data_leakage_config = self.config.get_data_transformation_strategy_config()
            else:
                data_leakage_config = self.config.get('data_transformation_strategy', {})
            self._parse_single_split_config(data_leakage_config)
        elif 'LPSO (Leave-P-Subjects-Out)' in strategy:
            print("🎯 LPSO strategy detected - split handling will be managed by process_subjects.py")
            # For LPSO, the actual splitting is handled by process_subjects.py
            # We just need to ensure no additional splitting happens here
            self.train_subjects = set()
            self.test_subjects = set()
            
        elif 'Within-subject' in strategy and 'train/test split' in strategy:
            print("🎯 Within-subject split strategy detected - each subject will be split 80/20")
            # For within-subject split, we don't pre-assign subjects to train/test
            # Instead, we'll split each subject's data during the actual splitting
            self.train_subjects = set()
            self.test_subjects = set()
            self._parse_within_subject_config()
        else:
            print(f"⚠️  Unknown split strategy: {strategy}")
            print("   Defaulting to no split (potential data leakage)")
        
    
    def _extract_all_subjects(self):
        """Extract all subject IDs from the configuration."""
        if self.use_config_handler:
            groups = self.config.groups
        else:
            groups = self.config.get('data_input', {}).get('groups', {})

        for group_name, file_paths in groups.items():
            for file_path in file_paths:
                subject_id = extract_subject_id(file_path)
                self.all_subjects.add(subject_id)

        print(f"📊 Found {len(self.all_subjects)} total subjects in configuration")
    
    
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
            subject_id = extract_subject_id(path)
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
                subject_id = extract_subject_id(path)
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
    
    def _parse_within_subject_config(self):
        """Parse within-subject split configuration."""
        # Store within-subject split parameters for use during actual splitting
        self.within_subject_split = True
        self.train_ratio = self.config.intra_test_train_split_train_ratio
        self.test_ratio = (10.0*1.0 - 10.0*self.train_ratio)/10.0  # Calculate test ratio
        self.split_seed = self.config.intra_test_train_split_seed
        self.split_method = self.config.intra_test_train_split_method
        
        print(f"📊 Within-subject time split: {self.train_ratio:.1%} train, {self.test_ratio:.1%} test per subject")
        print(f"   Random seed: {self.split_seed}")
        print(f"   Split method: {self.split_method}")
        print(f"   🎯 Split will happen BEFORE transformers fit")
        print(f"   🎯 Transformers will see ONLY train time periods during fitting")
    
    def _parse_transform_all_together_config(self):
        """Parse transform-all-together configuration with post-transformation split."""
        # Store split parameters but do NOT set within_subject_split = True
        # This ensures transformers fit on ALL data, then we split after transformation
        self.within_subject_split = False  # Key difference from within-subject strategy
        self.train_ratio = self.config.intra_test_train_split_train_ratio
        self.test_ratio = self.config.intra_test_train_split_test_ratio
        self.split_seed = self.config.intra_test_train_split_seed
        self.split_method = self.config.intra_test_train_split_method
        
        # Set a flag to indicate we need post-transformation split
        self.post_transform_split = True
        
        print(f"📊 Post-transformation time split: {self.train_ratio:.1%} train, {self.test_ratio:.1%} test per subject")
        print(f"   Random seed: {self.split_seed}")
        print(f"   Split method: {self.split_method}")
        print(f"   🎯 Split will happen AFTER transformers fit on all data")
        print(f"   🎯 Transformers will see ALL time periods during fitting")
    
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
        if self.config.show_intermediate_counts:
            print(f"🔍 SplitManager: DataFrame has {df.count()} rows")
        print(f"🔍 SplitManager: DataFrame columns: {df.columns}")
        
        if self.within_subject_split:
            # Within-subject split: split each subject's data by time (EpochID)
            print("🎯 Within-subject time split: splitting each subject's data by EpochID")
            return self._split_within_subjects(df)
        
        # Check if this is a post-transformation split (transform-all-together strategy)
        if hasattr(self, 'post_transform_split') and self.post_transform_split:
            print("🎯 Post-transformation time split: splitting transformed data by EpochID")
            return self._split_within_subjects(df)
        
        if not self.train_subjects and not self.test_subjects:
            # No split configured, return same DataFrame for both
            print("⚠️  No train/test split configured - using same data for both train and test")
            print(f"   This may cause data leakage but allows transformers to fit on all data")
            
            # Validate that DataFrame has data
            if self.config.show_intermediate_counts:
                row_count = df.count()
                if row_count == 0:
                    raise ValueError("❌ DataFrame is empty! Cannot proceed with transformation.")
            
            # Check if features column exists
            if "features" not in df.columns:
                raise ValueError("❌ 'features' column not found in DataFrame. Available columns: " + ", ".join(df.columns))
            
            # Check if features column has data
            features_sample = df.select("features").first()
            if features_sample is None:
                raise ValueError("❌ 'features' column is empty or contains no data.")
            
            print(f"✅ Using all {row_count} samples for both training and testing")
            return df, df
        
        # Validate that we have training subjects
        if not self.train_subjects:
            raise ValueError(
                f"❌ No training subjects available! "
                f"Test subjects: {sorted(self.test_subjects)}, "
                f"All subjects: {sorted(self.all_subjects)}. "
                f"This configuration leaves out all subjects as test data, which prevents "
                f"transformers from fitting. Please ensure at least one subject remains for training."
            )
        
        from pyspark.sql.functions import col
        
        train_df = df.filter(col("SubjectID").isin(list(self.train_subjects)))
        test_df = df.filter(col("SubjectID").isin(list(self.test_subjects)))
        
        # Only show counts if configured to do so
        if self.config.show_intermediate_counts:
            print(f"📊 Split result: {train_df.count()} train samples, {test_df.count()} test samples")
        
        return train_df, test_df
    
    def _split_within_subjects(self, df: DataFrame) -> Tuple[DataFrame, DataFrame]:
        """
        Split each subject's data according to train/test ratio and split method.
        
        This creates a split within each subject using different methods:
        - random: Random split within each subject
        - start: First portion of each subject's epochs for training
        - middle: Middle portion of each subject's epochs for training
        - end: Last portion of each subject's epochs for training
        
        Args:
            df: DataFrame with 'SubjectID' and 'EpochID' columns
            
        Returns:
            Tuple of (train_df, test_df)
        """
        print(f"🎯 Performing time-based split using '{self.split_method}' method on EpochID...")
        
        if self.split_method == "random":
            # Use random split with is_train column for consistency
            train_df, test_df = self._split_subjects_randomly(df)
        else:
            # Use epochID-based splitting for start, middle, end methods
            train_df, test_df = self._split_by_epoch_range(df)
        
        # print(f"📊 Time-based split result: {train_df.count()} train samples, {test_df.count()} test samples")
        
        return train_df, test_df
    
    def _split_by_epoch_range(self, df: DataFrame) -> Tuple[DataFrame, DataFrame]:
        """
        Split data by epoch ranges per subject.
        
        Uses EpochID to determine which epochs belong to train vs test
        based on the split method (start, middle, end).
        
        Args:
            df: DataFrame with 'SubjectID' and 'EpochID' columns
            
        Returns:
            Tuple of (train_df, test_df)
        """
        from pyspark.sql.functions import col, max as spark_max, min as spark_min, floor, when, lit, round
        from pyspark.sql.window import Window
        
        print(f"   📊 Using time-based '{self.split_method}' split on EpochID with {self.train_ratio:.1%} train ratio")
        
        # Get min and max epoch per subject (EpochID is now IntegerType)
        subject_epoch_stats = df.groupBy("SubjectID").agg(
            spark_min(col("EpochID")).alias("min_epoch"),
            spark_max(col("EpochID")).alias("max_epoch")
        )
        
        # Join back to main dataframe to get epoch ranges per subject
        df_with_ranges = df.join(subject_epoch_stats, on="SubjectID")
        
        # Calculate epoch thresholds based on split method
        if self.split_method == "start":
            # First train_ratio% of epochs for training
            df_with_split = df_with_ranges.withColumn(
                "epoch_threshold",
                col("min_epoch") + floor((col("max_epoch") - col("min_epoch") + 1) * lit(self.train_ratio))
            ).withColumn(
                "is_train",
                col("EpochID") < col("epoch_threshold")
            )
            
        elif self.split_method == "end":
            # Last train_ratio% of epochs for training
            df_with_split = df_with_ranges.withColumn(
                "epoch_threshold", 
                col("max_epoch") - floor((col("max_epoch") - col("min_epoch") + 1) * lit(self.train_ratio)) + 1
            ).withColumn(
                "is_train",
                col("EpochID") >= col("epoch_threshold")
            )
            
        elif self.split_method == "middle":
            # Middle train_ratio% of epochs for training
            df_with_split = df_with_ranges.withColumn(
                "total_epochs", col("max_epoch") - col("min_epoch") + 1
            ).withColumn(
                "skip_epochs", floor(round(col("total_epochs") * (1.0 - lit(self.train_ratio)) / 2.0, 10))
            ).withColumn(
                "train_start", col("min_epoch") + col("skip_epochs")
            ).withColumn(
                "train_end", col("max_epoch") - col("skip_epochs")
            ).withColumn(
                "is_train",
                (col("EpochID") >= col("train_start")) & (col("EpochID") <= col("train_end"))
            )
        else:
            raise ValueError(f"Unknown split method: {self.split_method}")
        
        # Split into train and test dataframes, keeping is_train column
        train_df = df_with_split.filter(col("is_train") == True).drop(
            "min_epoch", "max_epoch", "epoch_threshold", 
            "total_epochs", "skip_epochs", "train_start", "train_end"
        )
        
        test_df = df_with_split.filter(col("is_train") == False).drop(
            "min_epoch", "max_epoch", "epoch_threshold",
            "total_epochs", "skip_epochs", "train_start", "train_end"
        )
        
        return train_df, test_df
    
    def _split_subjects_randomly(self, df: DataFrame) -> Tuple[DataFrame, DataFrame]:
        """
        Split each subject's data randomly within-subject with is_train column.
        
        This ensures all subjects appear in both train and test data,
        but their epochs are randomly assigned to train/test.
        
        Args:
            df: DataFrame with 'SubjectID' and 'EpochID' columns
            
        Returns:
            Tuple of (train_df, test_df) with is_train column
        """
        from pyspark.sql.functions import col, rand, when, lit, row_number
        from pyspark.sql.window import Window
        
        print(f"   📊 Using random within-subject split with {self.train_ratio:.1%} train ratio")
        
        # For each subject, assign epochs to train/test based on train_ratio
        # Use row_number() with random ordering to ensure consistent but random assignment
        window = Window.partitionBy("SubjectID").orderBy(rand(seed=self.split_seed))
        df_with_rank = df.withColumn("epoch_rank", row_number().over(window))
        
        # Get epoch count per subject
        subject_epoch_counts = df.groupBy("SubjectID").count().alias("counts")
        df_with_counts = df_with_rank.join(subject_epoch_counts, on="SubjectID")
        
        # Calculate how many epochs should be train per subject
        df_with_split = df_with_counts.withColumn(
            "train_epochs_per_subject",
            (col("count") * lit(self.train_ratio)).cast("int")
        ).withColumn(
            "is_train",
            col("epoch_rank") <= col("train_epochs_per_subject")
        )
        
        # Split into train and test, keeping is_train column
        train_df = df_with_split.filter(col("is_train") == True).drop(
            "epoch_rank", "count", "train_epochs_per_subject"
        )
        
        test_df = df_with_split.filter(col("is_train") == False).drop(
            "epoch_rank", "count", "train_epochs_per_subject"
        )
        
        return train_df, test_df
    
    # Stratified split method commented out for now (to be implemented later)
    # def _split_subject_stratified(self, subject_df: DataFrame, subject: str) -> Tuple[DataFrame, DataFrame]:
    #     """Split a single subject's data maintaining label distribution."""
    #     from pyspark.sql.functions import col, rand
    #     
    #     # Get label distribution for this subject
    #     label_counts = subject_df.groupBy("label").count().collect()
    #     
    #     train_dfs = []
    #     test_dfs = []
    #     
    #     for label_row in label_counts:
    #         label = label_row.label
    #         total_count = label_row.count
    #         
    #         train_size = int(total_count * self.train_ratio)
    #         test_size = total_count - train_size
    #         
    #         if train_size == 0 or test_size == 0:
    #             # Too few samples, use all for training
    #             train_dfs.append(
    #                 subject_df.filter(col("label") == label)
    #             )
    #             continue
    #         
    #         # Split this label's data
    #         label_df = subject_df.filter(col("label") == label)
    #         subject_seed = self.split_seed + hash(f"{subject}_{label}") % 10000
    #         
    #         label_df_with_rand = label_df.withColumn(
    #             "random_val", 
    #             rand(subject_seed)
    #         )
    #         
    #         train_label_df = label_df_with_rand.filter(
    #             col("random_val") < self.train_ratio
    #         ).drop("random_val")
    #         
    #         test_label_df = label_df_with_rand.filter(
    #             col("random_val") >= self.train_ratio
    #         ).drop("random_val")
    #         
    #         train_dfs.append(train_label_df)
    #         test_dfs.append(test_label_df)
    #     
    #     # Union all label splits for this subject
    #     if train_dfs:
    #         train_subject_df = train_dfs[0]
    #         for df_part in train_dfs[1:]:
    #             train_subject_df = train_subject_df.union(df_part)
    #     else:
    #         train_subject_df = subject_df.limit(0)
    #     
    #     if test_dfs:
    #         test_subject_df = test_dfs[0]
    #         for df_part in test_dfs[1:]:
    #             test_subject_df = test_subject_df.union(df_part)
    #     else:
    #         test_subject_df = subject_df.limit(0)
    #     
    #     return train_subject_df, test_subject_df
    
    def update_lpso_fold(self, fold_idx: int, lpso_folds: List[List[str]]) -> None:
        """
        Update train/test subjects for a specific LPSO fold.
        
        Args:
            fold_idx: Index of the current LPSO fold (0-based)
            lpso_folds: List of test subject paths for each fold
        """
        if fold_idx >= len(lpso_folds):
            raise ValueError(f"Fold index {fold_idx} is out of range. Total folds: {len(lpso_folds)}")
        
        # Get test subjects for this fold
        test_subject_paths = lpso_folds[fold_idx]
        
        # Extract subject IDs from test paths
        test_subject_ids = set()
        for test_path in test_subject_paths:
            subject_id = extract_subject_id(test_path)
            test_subject_ids.add(subject_id)
        
        # Set test subjects for this fold
        self.test_subjects = test_subject_ids
        
        # All other subjects are train subjects
        self.train_subjects = self.all_subjects - test_subject_ids
        
        # Validate that we have training subjects
        if not self.train_subjects:
            raise ValueError(
                f"❌ LPSO Fold {fold_idx + 1} has no training subjects! "
                f"Test subjects: {sorted(self.test_subjects)}, "
                f"All subjects: {sorted(self.all_subjects)}. "
                f"This configuration leaves out all subjects as test data, which prevents "
                f"transformers from fitting. Please ensure at least one subject remains for training."
            )
        
        print(f"🎯 LPSO Fold {fold_idx + 1}: {len(self.train_subjects)} train, {len(self.test_subjects)} test subjects")
        print(f"   Test subjects: {sorted(self.test_subjects)}")


class FeaturePipeline(BaseTransformer):
    """
    Pipeline that orchestrates multiple transformers.
    
    This class builds a pipeline of transformers based on the configuration
    and applies them in sequence with proper train/test splitting.
    """
    
    def __init__(self, config: 'UnifiedConfigHandler') -> None:
        """
        Initialize the feature pipeline.
        
        Args:
            config: UnifiedConfigHandler
        """
        super().__init__(config)
        self.transformers: List[BaseTransformer] = []
        self.split_manager: TrainTestSplitManager = TrainTestSplitManager(config)
        self._build_pipeline()
    
    def _build_pipeline(self):
        """Build transformer pipeline from configuration."""
        transformations = self.config.transform_features_flag
        transformation_config = self.config.get_raw_config().get('feature_transformation', {})
        
        # Handle backward compatibility: convert string to list if needed
        if isinstance(transformations, str):
            print(f"🔄 Converting string format to list format: '{transformations}'")
            if transformations == 'None':
                transformations = ['None']
            else:
                # Split by comma and clean up
                transformations = [t.strip() for t in transformations.split(',') if t.strip()]
        
        if transformations == ['None']:
            print("ℹ️  No transformations configured - returning original data")
            return
        
        print(f"🔧 Building transformation pipeline for: {', '.join(transformations)}")
        print("   Transformations will be applied in the order selected")
        
        # Define all available transformations for matching
        available_transformations = {
            'Dummy (+1)': 'DummyTransformer',
            'MinMax scaler': 'MinMaxTransformer', 
            'Z-score standardization': 'StandardScalerTransformer',
            'Standard scaler': 'StandardScalerTransformer',
            'Log transform (log1p)': 'Log1pTransformer',
            'Robust scaler': 'RobustScalerTransformer',
            'Normalizer': 'NormalizerTransformer',
            'PCA (retain 95% variance)': 'PCATransformer',
            'PCA (manual count)': 'PCATransformer',
            'SVD (k components)': 'SVDTransformer',
            'ANOVA F-test': 'ANOVA_FTestTransformer',
            # 'Polynomial expansion': 'PolynomialExpansionTransformer', # coming soon
            # 'Cohen test (manual count)': 'CohenTestTransformer', # coming soon
            # 'Cohen test (limit to % for example 0.05)': 'CohenTestTransformer' # coming soon
        }
        
        # Process transformations in the order they were selected
        for i, transformation in enumerate(transformations):
            print(f"   [{i+1}/{len(transformations)}] Processing: {transformation}")
            
            # Try exact match first
            if transformation in available_transformations:
                transformer_type = available_transformations[transformation]
                self._add_transformer(transformer_type, transformation, transformation_config)
                continue
            
            # Try partial matching for better error handling
            matched_transformation = None
            for available in available_transformations.keys():
                if transformation.lower() in available.lower() or available.lower() in transformation.lower():
                    matched_transformation = available
                    break
            
            if matched_transformation:
                print(f"      🔍 Partial match found: '{transformation}' -> '{matched_transformation}'")
                transformer_type = available_transformations[matched_transformation]
                self._add_transformer(transformer_type, matched_transformation, transformation_config)
            else:
                print(f"      ⚠️  Unknown transformation: {transformation}")
                print(f"      Available transformations: {', '.join(available_transformations.keys())}")
                print(f"      💡 Tip: Check spelling or use partial names (e.g., 'Dummy' for 'Dummy (+1)')")
                raise ValueError(f"Unknown transformation: {transformation}")
        
        if not self.transformers:
            print(f"⚠️  No valid transformations found in: {transformations}")
            raise ValueError(f"No valid transformations found: {transformations}")
        
        print(f"✅ Pipeline built with {len(self.transformers)} transformers")
        
        # Validate pipeline order
        self._validate_pipeline_order()
    
    def _validate_pipeline_order(self):
        """Validate that transformers are in a reasonable order."""
        if len(self.transformers) < 2:
            return
        
        print("🔍 Validating pipeline order...")
        
        for i in range(len(self.transformers) - 1):
            current_type = self.transformers[i].get_transformer_type()
            next_type = self.transformers[i + 1].get_transformer_type()
            
            # Warn if scaling comes before dimensionality reduction
            if current_type == 'scaling' and next_type == 'dimensionality_reduction':
                print(f"   ⚠️  Warning: {self.transformers[i].__class__.__name__} (scaling) comes before {self.transformers[i+1].__class__.__name__} (dimensionality reduction)")
                print(f"      💡 Consider reordering: dimensionality reduction should typically come before scaling")
            
            # Warn if multiple dimensionality reduction methods are used
            if current_type == 'dimensionality_reduction' and next_type == 'dimensionality_reduction':
                print(f"   ⚠️  Warning: Multiple dimensionality reduction methods in sequence")
                print(f"      💡 {self.transformers[i].__class__.__name__} followed by {self.transformers[i+1].__class__.__name__}")
        
        print("✅ Pipeline order validation completed")
    
    def validate_pipeline_dimensions(self, sample_df: DataFrame) -> bool:
        """
        Pre-validate the pipeline by checking dimension compatibility.
        
        Args:
            sample_df: Sample DataFrame to test dimension flow
            
        Returns:
            True if pipeline is valid, raises exception otherwise
        """
        print("🔍 Validating pipeline dimension flow...")
        
        current_df = sample_df
        current_dim = self.transformers[0].get_feature_dimension(current_df) if self.transformers else None
        
        for i, transformer in enumerate(self.transformers):
            print(f"   [{i+1}/{len(self.transformers)}] {transformer.__class__.__name__}")
            
            # Check input dimension compatibility
            input_dim = transformer.get_input_dimension()
            if input_dim is not None and current_dim != input_dim:
                raise ValueError(
                    f"❌ Dimension mismatch: {transformer.__class__.__name__} expects {input_dim} features, "
                    f"but previous transformer output {current_dim} features"
                )
            
            # For dimensionality reduction transformers, we can predict output dimension
            if transformer.get_transformer_type() == 'dimensionality_reduction':
                if hasattr(transformer, 'n_components') and transformer.n_components is not None:
                    print(f"      📊 Will reduce from {current_dim} to {transformer.n_components} features")
                    current_dim = transformer.n_components
                elif hasattr(transformer, 'k') and transformer.k is not None:
                    print(f"      📊 Will reduce from {current_dim} to {transformer.k} features")
                    current_dim = transformer.k
                else:
                    print(f"      📊 Will reduce dimensions (exact number to be determined during fitting)")
            else:
                print(f"      📊 Will preserve {current_dim} features")
        
        print("✅ Pipeline dimension validation completed")
        return True
    
    def fit_with_caching(self, train_df: DataFrame, cache_dimensionality_reduction: bool = True) -> 'FeaturePipeline':
        """
        Fit the pipeline with optional caching for dimensionality reduction transformers.
        
        Args:
            train_df: Training DataFrame
            cache_dimensionality_reduction: Whether to cache data after dimensionality reduction
            
        Returns:
            Self for method chaining
        """
        if not self.transformers:
            print("ℹ️  No transformers in pipeline - skipping fit")
            self.is_fitted = True
            return self
        
        print(f"🔧 Fitting {len(self.transformers)} transformers with caching...")
        
        # Fit each transformer in sequence on progressively transformed data
        current_df = train_df
        cached_data = {}  # Store cached DataFrames
        
        for i, transformer in enumerate(self.transformers):
            print(f"   [{i+1}/{len(self.transformers)}] Fitting {transformer.__class__.__name__}")
            
            # Log feature dimension before fitting
            transformer.log_feature_dimension(current_df, f"before {transformer.__class__.__name__}")
            
            try:
                transformer.fit(current_df)
                print(f"      ✅ {transformer.__class__.__name__} fitted successfully")
                
                # Log output dimension after fitting
                output_dim = transformer.get_output_dimension()
                if output_dim is not None:
                    print(f"      📊 Output dimension will be: {output_dim}")
                
            except Exception as e:
                print(f"      ❌ Error fitting {transformer.__class__.__name__}: {e}")
                raise
            
            # Transform the data for the next transformer to fit on
            if i < len(self.transformers) - 1:  # Don't transform after the last transformer
                try:
                    current_df = transformer.transform(current_df)
                    transformer.log_feature_dimension(current_df, f"after {transformer.__class__.__name__}")
                    if self.config.show_intermediate_counts:
                        print(f"      📊 Data shape after {transformer.__class__.__name__}: {current_df.count()} rows")
                    
                    # Cache data after dimensionality reduction if enabled
                    if (cache_dimensionality_reduction and 
                        transformer.get_transformer_type() == 'dimensionality_reduction'):
                        print(f"      💾 Caching data after {transformer.__class__.__name__}")
                        current_df = current_df.cache()
                        cached_data[f"after_{transformer.__class__.__name__}"] = current_df
                    
                except Exception as e:
                    print(f"      ❌ Error transforming with {transformer.__class__.__name__}: {e}")
                    raise
        
        self.is_fitted = True
        self.cached_data = cached_data
        print("✅ All transformers fitted successfully with caching")
        
        return self
    
    def cleanup_cache(self):
        """Clean up cached DataFrames to free memory."""
        if hasattr(self, 'cached_data') and self.cached_data:
            print("🧹 Cleaning up cached DataFrames...")
            for name, df in self.cached_data.items():
                try:
                    df.unpersist()
                    print(f"   ✅ Unpersisted {name}")
                except Exception as e:
                    print(f"   ⚠️  Could not unpersist {name}: {e}")
            self.cached_data = {}
            print("✅ Cache cleanup completed")
    
    def _add_transformer(self, transformer_type: str, transformation_name: str, transformation_config: dict):
        """Add a transformer to the pipeline based on type."""
        # Dictionary mapping transformer types to their factory functions
        transformer_factories = {
            'DummyTransformer': lambda: DummyTransformer(self.config),
            'MinMaxTransformer': lambda: MinMaxTransformer(self.config),
            'StandardScalerTransformer': lambda: StandardScalerTransformer(self.config),
            'Log1pTransformer': lambda: Log1pTransformer(self.config),
            'RobustScalerTransformer': lambda: RobustScalerTransformer(self.config),
            'NormalizerTransformer': lambda: NormalizerTransformer(self.config),
            'PCATransformer': lambda: PCATransformer(self.config),
            'SVDTransformer': lambda: SVDTransformer(
                config=self.config,
                k=transformation_config.get('svd_components', 10),
                compute_u=transformation_config.get('svd_compute_u', False)
            ),
            'ANOVA_FTestTransformer': lambda: ANOVA_FTestTransformer(self.config),
            # 'CohenTestTransformer': lambda: self._create_cohen_test_transformer(transformation_name)
        }
        
        # Dictionary mapping transformer types to their display names
        transformer_display_names = {
            'DummyTransformer': "➕ Adding DummyTransformer (+1)",
            'MinMaxTransformer': "📊 Adding MinMaxTransformer",
            'StandardScalerTransformer': "📈 Adding StandardScalerTransformer",
            'Log1pTransformer': "📈 Adding Log1pTransformer",
            'RobustScalerTransformer': "🛡️ Adding RobustScalerTransformer",
            'NormalizerTransformer': "📏 Adding NormalizerTransformer",
            'PCATransformer': "🔍 Adding PCATransformer",
            'SVDTransformer': "🔍 Adding SVDTransformer",
            'ANOVA_FTestTransformer': "🔬 Adding ANOVA F-test Transformer",
            # 'CohenTestTransformer': "🔬 Adding CohenTestTransformer (not yet implemented)"
        }
        
        # Check if transformer type is supported
        if transformer_type not in transformer_factories:
            raise ValueError(f"Unknown transformer type: {transformer_type}")
        
        # Print the display name
        print(f"      {transformer_display_names[transformer_type]}")
        
        # Create and configure the transformer
        transformer = transformer_factories[transformer_type]()
        transformer.set_split_manager(self.split_manager)
        self.transformers.append(transformer)
    
    def _create_cohen_test_transformer(self, transformation_name: str):
        """Create CohenTestTransformer (placeholder for future implementation)"""
        # TODO: Implement CohenTestTransformer
        raise ValueError(f"Cohen test transformation not yet implemented: {transformation_name}")
    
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
        
        # FIX: Sequential Progressive Fitting
        # This loop ensures each transformer is fitted on the data it will actually receive,
        # preventing dimension mismatch errors like "expected 76 features, got 15".
        #
        # Example flow for PCA → MinMax:
        # 1. current_df = 76 features (original)
        # 2. PCA.fit(76) → learns 76→15 mapping
        # 3. current_df = PCA.transform(76) → 15 features
        # 4. MinMax.fit(15) → learns 15→15 mapping 
        # 5. No more transformers, done!
        #
        # Without this fix: MinMax would fit on 76 features but receive 15 → ERROR!
        current_df = train_df
        for i, transformer in enumerate(self.transformers):
            print(f"   [{i+1}/{len(self.transformers)}] Fitting {transformer.__class__.__name__}")
            
            # Log feature dimension before fitting
            transformer.log_feature_dimension(current_df, f"before {transformer.__class__.__name__}")
            
            # Validate input dimension if transformer specifies it
            input_dim = transformer.get_input_dimension()
            if input_dim is not None:
                current_dim = transformer.get_feature_dimension(current_df)
                if current_dim != input_dim:
                    print(f"      ⚠️  Warning: Expected {input_dim} features, got {current_dim}")
            
            try:
                transformer.fit(current_df)
                print(f"      ✅ {transformer.__class__.__name__} fitted successfully")
                
                # Log output dimension after fitting
                output_dim = transformer.get_output_dimension()
                if output_dim is not None:
                    print(f"      📊 Output dimension will be: {output_dim}")
                
            except Exception as e:
                print(f"      ❌ Error fitting {transformer.__class__.__name__}: {e}")
                print(f"      💡 This might be due to feature dimension mismatch in the pipeline")
                raise
            
            # Transform the data for the next transformer to fit on
            if i < len(self.transformers) - 1:  # Don't transform after the last transformer
                try:
                    current_df = transformer.transform(current_df)
                    transformer.log_feature_dimension(current_df, f"after {transformer.__class__.__name__}")
                    if self.config.show_intermediate_counts:
                        print(f"      📊 Data shape after {transformer.__class__.__name__}: {current_df.count()} rows")
                    
                    # Validate that output dimension matches expected
                    output_dim = transformer.get_output_dimension()
                    if output_dim is not None:
                        actual_dim = transformer.get_feature_dimension(current_df)
                        if actual_dim != output_dim:
                            print(f"      ⚠️  Warning: Expected {output_dim} features after transform, got {actual_dim}")
                    
                except Exception as e:
                    print(f"      ❌ Error transforming with {transformer.__class__.__name__}: {e}")
                    print(f"      💡 This might be due to feature dimension mismatch in the pipeline")
                    raise
        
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
            
            # Log feature dimension before transformation
            transformer.log_feature_dimension(transformed_df, f"before {transformer.__class__.__name__}")
            
            try:
                transformed_df = transformer.transform(transformed_df)
                transformer.log_feature_dimension(transformed_df, f"after {transformer.__class__.__name__}")
                print(f"      ✅ {transformer.__class__.__name__} applied successfully")
            except Exception as e:
                print(f"      ❌ Error applying {transformer.__class__.__name__}: {e}")
                print(f"      💡 This might be due to feature dimension mismatch in the pipeline")
                raise
        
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
        # Handle different strategies
        if hasattr(self.split_manager, 'post_transform_split') and self.split_manager.post_transform_split:
            # Transform-all-together strategy: fit on ALL data, then split by time (EpochID)
            print("🎯 Transform-all-together strategy: fitting transformers on ALL data")
            
            # Use all data for fitting and transforming (no split yet)
            all_data = train_df  # This contains all subjects' data
            #print(f"📊 Fitting transformers on {all_data.count()} total samples")
            
            # Fit on ALL data
            self.fit(all_data)
            
            # Transform ALL data
            transformed_all = self.transform(all_data)
            
            # NOW split the transformed data by time (EpochID)
            print("🔄 Splitting transformed data by time (EpochID)...")
            transformed_train, transformed_test = self.split_manager.split_dataframe(transformed_all)
            
            #print(f"📊 Post-transformation time split: {transformed_train.count()} train, {transformed_test.count()} test samples")
            
        elif self.config.leaky_lpso and test_df is not None:
            # Leaky LPSO strategy: fit on ALL subjects (including test), then transform separately
            print("🎯 LEAKY LPSO strategy: fitting transformers on ALL subjects (including test)")
            print("   ⚠️  This will cause data leakage - test subjects influence transformation parameters")
            
            # Combine train and test for fitting (leaky!)
            all_data = train_df.union(test_df)
            print(f"   📊 Fitting on all data (train.union(test)) total samples (train + test) - THIS IS LEAKY!!!")
            
            # Fit on ALL data (including test subjects)
            self.fit(all_data)
            
            # Transform train and test separately
            transformed_train = self.transform(train_df)
            transformed_test = self.transform(test_df)
            
            # print(f"   📊 Transformed: {transformed_train.count()} train, {transformed_test.count()} test samples")
            
        else:
            # Standard strategy: split FIRST, then fit on train only
            print("🎯 Standard LPSO strategy: splitting FIRST, then fitting on train data only")
            
            if test_df is None:
                train_df, test_df = self.split_manager.split_dataframe(train_df)
            
            #print(f"📊 Pre-transformation split: {train_df.count()} train, {test_df.count()} test samples")
            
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
    
    def update_lpso_fold(self, fold_idx: int, lpso_folds: List[List[str]]) -> None:
        """
        Update the split manager for a specific LPSO fold.
        
        Args:
            fold_idx: Index of the current LPSO fold (0-based)
            lpso_folds: List of test subject paths for each fold
        """
        self.split_manager.update_lpso_fold(fold_idx, lpso_folds)
