import argparse
import yaml
from pyspark.sql import SparkSession


def split_digits(n):
    return [int(d) for d in str(n)]


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='PySpark Digit FlatMap with Config')
    parser.add_argument('--config', required=True, help='Path to config file')
    args = parser.parse_args()
    
    # Load and print config
    print("=" * 50)
    print("CONFIG ACCESSIBILITY TEST")
    print("=" * 50)
    
    try:
        config = load_config(args.config)
        project_name = config.get('project', {}).get('name', 'Unknown')
        print(f"✅ Config file successfully loaded from: {args.config}")
        print(f"📋 Project name: {project_name}")
        print(f"🔧 Deployment method: {config.get('project', {}).get('deployment_method', 'Unknown')}")
        print(f"📁 Output directory: {config.get('project', {}).get('output_dir', 'Unknown')}")
        print("=" * 50)
    except Exception as e:
        print(f"❌ Error loading config: {e}")
        print("=" * 50)
    
    # Original Spark job
    spark = SparkSession.builder.appName("DigitFlatMap").getOrCreate()

    # Print Spark config
    for item in spark.sparkContext.getConf().getAll():
        print(f"[SPARK CONF] {item[0]} = {item[1]}")

    sc = spark.sparkContext
    rdd = sc.parallelize(range(1, 1001))
    flat_digits = rdd.flatMap(split_digits)

    digits = flat_digits.collect()
    print("First 20 digits:", digits[:20])
    print("Total digits returned:", len(digits))
    print("Github actions test x2")

    spark.stop()

