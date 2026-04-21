"""
SVD Transformer using Spark RowMatrix for distributed Singular Value Decomposition.

This transformer implements SVD using Spark's distributed linear algebra capabilities,
which is efficient for large datasets with many features.
"""

from typing import Dict, Any, Optional, List
import logging

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col
from pyspark.ml.linalg import DenseVector, Vectors
from pyspark.ml.functions import vector_to_array, array_to_vector
from pyspark.mllib.linalg.distributed import RowMatrix
from pyspark.mllib.linalg import Vector as MLLibVector, Vectors as MLLibVectors
from pyspark.sql.types import ArrayType, DoubleType

from .base_transformer import BaseTransformer

logger = logging.getLogger(__name__)


class SVDTransformer(BaseTransformer):
    """
    SVD Transformer using Spark RowMatrix for distributed computation.
    
    This transformer:
    1. Converts DenseVector features to RowMatrix format
    2. Computes SVD using Spark's distributed linear algebra
    3. Projects data onto the top k singular vectors
    4. Handles train/test splits properly for data leakage prevention
    
    Parameters:
    -----------
    k : int, default=10
        Number of singular vectors to keep (dimensionality of output)
    compute_u : bool, default=False
        Whether to compute U matrix (left singular vectors)
    """
    
    def __init__(self, config: 'UnifiedConfigHandler' = None, k: int = 10, compute_u: bool = False):
        if config is None:
            config = {}
        super().__init__(config)
        self.k = k
        self.compute_u = compute_u
        self.v_matrix = None  # Right singular vectors (for projection)
        self.s_values = None  # Singular values
        self.u_matrix = None  # Left singular vectors (if computed)
        
        logger.info(f"Initialized SVDTransformer with k={k}, compute_u={compute_u}")
    
    def _dense_vector_to_mllib_vector(self, dense_vector: DenseVector) -> MLLibVector:
        """Convert Spark ML DenseVector to MLLib Vector."""
        return MLLibVectors.dense(dense_vector.toArray())
    
    def _mllib_vector_to_dense_vector(self, mllib_vector: MLLibVector) -> DenseVector:
        """Convert MLLib Vector to Spark ML DenseVector."""
        return Vectors.dense(mllib_vector.toArray())
    
    def fit(self, train_df: DataFrame, split_manager=None) -> 'SVDTransformer':
        """
        Fit SVD on training data using Spark RowMatrix.
        
        Parameters:
        -----------
        train_df : DataFrame
            Training DataFrame with 'features' column (DenseVector)
        split_manager : Optional
            Split manager for handling train/test splits
            
        Returns:
        --------
        self : SVDTransformer
            Fitted transformer
        """
        logger.info("Starting SVD fitting process...")
        
        # Filter to only training subjects if split_manager is provided
        if split_manager is not None:
            # Extract clean subject IDs from split manager
            train_subjects = []
            for subject_path in split_manager.train_subjects:
                # Remove file extensions and task suffixes
                clean_id = subject_path.replace('_eeg.set', '').replace('.set', '').replace('.fif', '').replace('.edf', '')
                if '_task-' in clean_id:
                    clean_id = clean_id.split('_task-')[0]
                train_subjects.append(clean_id)
            
            logger.info(f"Filtering to {len(train_subjects)} training subjects")
            train_df = train_df.filter(col("SubjectID").isin(train_subjects))
            
            # Check if we have data after filtering
            train_count = train_df.count()
            if train_count == 0:
                raise ValueError("No training data found after filtering by split_manager subjects")
            logger.info(f"Using {train_count} training samples for SVD fitting")
        
        try:
            # Extract features column and convert to RowMatrix
            logger.info("Converting features to RowMatrix format...")
            
            # Convert DenseVector features to MLLib vectors for RowMatrix
            def convert_to_mllib_vector(row):
                features = row['features']
                return self._dense_vector_to_mllib_vector(features)
            
            # Create RDD of MLLib vectors
            features_rdd = train_df.select("features").rdd.map(convert_to_mllib_vector)
            
            # Create RowMatrix
            row_matrix = RowMatrix(features_rdd)
            
            logger.info(f"Created RowMatrix with {row_matrix.numRows()} rows and {row_matrix.numCols()} columns")
            
            # Compute SVD
            logger.info(f"Computing SVD with k={self.k}, compute_u={self.compute_u}...")
            svd_result = row_matrix.computeSVD(self.k, computeU=self.compute_u)
            
            # Store results
            self.s_values = svd_result.s.toArray()  # Singular values
            self.v_matrix = svd_result.V.toArray()  # Right singular vectors (k x num_features)
            
            if self.compute_u:
                self.u_matrix = svd_result.U  # Left singular vectors (RowMatrix)
                logger.info("Computed U matrix (left singular vectors)")
            
            logger.info(f"SVD completed successfully:")
            logger.info(f"  - Singular values shape: {self.s_values.shape}")
            logger.info(f"  - V matrix shape: {self.v_matrix.shape}")
            logger.info(f"  - Top 5 singular values: {self.s_values[:5]}")
            
        except Exception as e:
            logger.error(f"Error during SVD fitting: {str(e)}")
            raise
        
        return self
    
    def transform(self, df: DataFrame) -> DataFrame:
        """
        Transform data by projecting onto the SVD components.
        
        Parameters:
        -----------
        df : DataFrame
            DataFrame with 'features' column (DenseVector)
            
        Returns:
        --------
        DataFrame
            Transformed DataFrame with projected features
        """
        if self.v_matrix is None:
            raise ValueError("SVDTransformer must be fitted before transform")
        
        logger.info(f"Transforming data using SVD with {self.k} components...")
        
        spark = SparkSession.getActiveSession()
        
        # Broadcast the V matrix for efficient distributed computation
        # V matrix is (num_features x k), we need it as (num_features x k) for multiplication
        v_matrix_broadcast = spark.sparkContext.broadcast(self.v_matrix)
        
        def project_features(features_vector):
            """Project features onto SVD components."""
            import numpy as np
            
            # Convert to numpy array
            features_array = features_vector.toArray()  # Shape: (num_features,)
            
            # Project: X_projected = X * V (where V is num_features x k)
            # features_array shape: (num_features,)
            # v_matrix shape: (num_features, k)
            # Result shape: (k,)
            projected = np.dot(features_array, v_matrix_broadcast.value)
            
            # Convert back to DenseVector
            return Vectors.dense(projected)
        
        # Register UDF
        from pyspark.sql.functions import udf
        from pyspark.ml.linalg import VectorUDT
        
        project_udf = udf(project_features, VectorUDT())
        
        # Apply transformation
        transformed_df = df.withColumn("features", project_udf(col("features")))
        
        logger.info(f"Successfully transformed {transformed_df.count()} rows")
        
        # Clean up broadcast variable
        v_matrix_broadcast.unpersist()
        
        return transformed_df
    
    def get_explained_variance_ratio(self) -> Optional[List[float]]:
        """
        Get the explained variance ratio for each component.
        
        Returns:
        --------
        Optional[List[float]]
            Explained variance ratio for each component, or None if not fitted
        """
        if self.s_values is None:
            return None
        
        # Calculate explained variance ratio
        total_variance = sum(s**2 for s in self.s_values)
        explained_variance_ratio = [(s**2) / total_variance for s in self.s_values]
        
        return explained_variance_ratio
    
    def get_singular_values(self) -> Optional[List[float]]:
        """
        Get the singular values.
        
        Returns:
        --------
        Optional[List[float]]
            Singular values, or None if not fitted
        """
        if self.s_values is None:
            return None
        
        return self.s_values.tolist()
    
    def get_components(self) -> Optional[List[List[float]]]:
        """
        Get the SVD components (right singular vectors).
        
        Returns:
        --------
        Optional[List[List[float]]]
            SVD components matrix, or None if not fitted
        """
        if self.v_matrix is None:
            return None
        
        return self.v_matrix.tolist()
    
    def save_model(self, path: str):
        """Save the fitted SVD model."""
        import pickle
        
        if self.v_matrix is None:
            raise ValueError("Cannot save unfitted SVDTransformer")
        
        model_data = {
            'k': self.k,
            'compute_u': self.compute_u,
            'v_matrix': self.v_matrix,
            's_values': self.s_values,
            # Note: U matrix (RowMatrix) is not easily serializable, so we skip it
        }
        
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"SVD model saved to {path}")
    
    def load_model(self, path: str):
        """Load a fitted SVD model."""
        import pickle
        
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.k = model_data['k']
        self.compute_u = model_data['compute_u']
        self.v_matrix = model_data['v_matrix']
        self.s_values = model_data['s_values']
        
        logger.info(f"SVD model loaded from {path}")
        
        return self
    
    def validate_config(self) -> bool:
        """
        Validate the configuration for SVD transformer.
        
        Returns:
            True if configuration is valid
        """
        # Check that transformation is enabled
        transformation_config = self.config.get('feature_transformation', {})
        transformations = transformation_config.get('transformations', 'None')
        
        if transformations == 'None':
            return False
            
        # Check that it's the SVD transformation
        if 'SVD (k components)' not in transformations:
            return False
            
        return True
    
    def get_transformer_type(self) -> str:
        """Get transformer type for pipeline ordering validation."""
        return 'dimensionality_reduction'
    
    def get_output_dimension(self) -> Optional[int]:
        """Get the output feature dimension after SVD transformation."""
        if self.is_fitted and self.k is not None:
            return self.k
        return None
    
    def get_input_dimension(self) -> Optional[int]:
        """Get the input feature dimension SVD expects (flexible)."""
        return None  # SVD can handle any input dimension
