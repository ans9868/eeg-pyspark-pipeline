from typing import Any, Dict
from config_loader import load_config
from session_builder import build_spark_session
from data_io import load_raw_data, save_features
from preprocessing import preprocess
from feature_extraction import extract_features
from transforms import apply_transformations


def main() -> None:
    print("🚀 Starting EEG PySpark Pipeline...")
    print("=" * 50)
    
    # Load configuration with verbose logging
    config: Dict[str, Any] = load_config("/app/config.yaml", verbose=True)
    
    # Build Spark session with verbose logging
    spark = build_spark_session(config["pyspark"], verbose=True)
    
    # Load raw data with verbose logging
    raw_df = load_raw_data(config, spark, verbose=True)
    
    # Preprocess data with verbose logging
    preprocessed_df = preprocess(raw_df, config, verbose=True)
    
    # Extract features with verbose logging
    features_df = extract_features(preprocessed_df, config, verbose=True)
    
    # Apply transformations with verbose logging
    transformed_df = apply_transformations(features_df, config, verbose=True)
    
    # Save features with verbose logging
    save_features(transformed_df, config, verbose=True)
    
    # Clean up
    spark.stop()
    
    print("=" * 50)
    print("✅ EEG PySpark Pipeline completed successfully!")
    print("")


if __name__ == "__main__":
    main()

