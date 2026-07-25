from setuptools import setup, find_packages

setup(
    name="eeg-spark-etl",
    version="0.1.0",
    description="A distributed EEG data processing pipeline built with PySpark",
    author="EEG Spark ETL Team",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "pyspark>=3.5.0",
        "pyyaml",
    ],
    entry_points={
        "console_scripts": [
            "eeg-pipeline=main:main",
            "eeg-prepare-dl-smoke-data=eeg_spark_etl.utils.deep_learning_smoke_export:main",
        ],
    },
) 
