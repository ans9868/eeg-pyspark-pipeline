from typing import Any, Dict
from config_loader import load_config
from session_builder import build_spark_session
from data_io import load_raw_data, save_features
from preprocessing import preprocess
from feature_extraction import extract_features
from transforms import apply_transformations


def main() -> None:
    config: Dict[str, Any] = load_config("/app/config.yaml")
    spark = build_spark_session(config["pyspark"])

    raw_df = load_raw_data(config, spark)
    preprocessed_df = preprocess(raw_df, config)
    features_df = extract_features(preprocessed_df, config)
    transformed_df = apply_transformations(features_df, config)
    save_features(transformed_df, config)

    spark.stop()


if __name__ == "__main__":
    main()

