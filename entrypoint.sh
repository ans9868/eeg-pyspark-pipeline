#!/bin/bash
set -e

echo "[ENTRYPOINT] creating the .ivy2 folder and running the start command"

mkdir -p "/tmp/.ivy2"

# Set spark environment variables for better container compatibility
# export SPARK_HOME=/opt/spark
# export PATH=$SPARK_HOME/bin:$PATH
# export PYTHONPATH=$SPARK_HOME/python:$PYTHONPATH
# Set HADOOP_USER_NAME with fallback strategy:
# 1. Use $USER if available (works in Singularity/HPC)
# 2. Fall back to whoami if $USER is empty (works in Docker)
# 3. Default to "spark" if both fail
export HADOOP_USER_NAME=${USER:-$(whoami 2>/dev/null || echo "spark")}
echo "[ENTRYPOINT] Set HADOOP_USER_NAME=$HADOOP_USER_NAME"
export LOG_FILE_PATH="/opt/bitnami/spark/logs/spark-driver-$(date +%Y-%m-%d_%H-%M).log"
echo "[ENTRYPOINT] Set the path and timestamp for the spark-driver log file"
echo "[ENTRYPOINT] spark environment and logging configured"
echo "[ENTRYPOINT] Running: $@"
# $@ is probably ...  spark-submit --conf spark.jars.ivy=/tmp/.ivy --master local[*] /src/digit_flatmap.py"]
exec "$@"
