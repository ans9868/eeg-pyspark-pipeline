from setuptools import setup, find_packages

setup(
    name="eeg-pipeline",
    version="0.1.0",
    description="A distributed EEG data processing pipeline built with PySpark",
    author="EEG Pipeline Team",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "pyspark>=3.5.0",
        "pyyaml",
    ],
    entry_points={
        "console_scripts": [
            "eeg-pipeline=main:main",
        ],
    },
) 