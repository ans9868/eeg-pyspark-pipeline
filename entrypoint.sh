#!/bin/bash
set -e

echo "[ENTRYPOINT] creating the .ivy2 folder and running the start command"

mkdir -p "/tmp/.ivy2"

# Set spark environment variables for better container compatibility
# export SPARK_HOME=/opt/spark
# export PATH=$SPARK_HOME/bin:$PATH
# export PYTHONPATH=$SPARK_HOME/python:$PYTHONPATH
# Set HADOOP_USER_NAME with strategy that matches our user setup:
# Docker: USER=spark (UID 1001) -> HADOOP_USER_NAME=spark
# Singularity: USER=root (UID 0) -> HADOOP_USER_NAME=spark (but USER=root for UnixPrincipal)
echo "[ENTRYPOINT] Spark 4.0.0"

# Always use 'spark' for Hadoop operations regardless of container runtime
export HADOOP_USER_NAME="spark"

# Detect current user for debugging and consistency with session_builder.py
CURRENT_USER=$(whoami 2>/dev/null || echo "unknown")
CURRENT_UID=$(id -u 2>/dev/null || echo "unknown")

echo "[ENTRYPOINT] Set HADOOP_USER_NAME=$HADOOP_USER_NAME"
echo "[ENTRYPOINT] Current user context: $CURRENT_USER (UID: $CURRENT_UID)"

# Set USER environment variable based on actual user for UnixPrincipal compatibility
# First check if USER is already set and valid (important for HPC systems)
if [ -n "$USER" ] && [ "$USER" != "unknown" ]; then
    echo "[ENTRYPOINT] USER already set to '$USER', keeping existing value"
else
    echo "[ENTRYPOINT] USER not set or invalid, detecting from UID"
    if [ "$CURRENT_UID" = "0" ]; then
        export USER="root"
        echo "[ENTRYPOINT] Running as root, set USER=root for UnixPrincipal"
    elif [ "$CURRENT_UID" = "1001" ]; then
        export USER="spark"
        echo "[ENTRYPOINT] Running as spark user, set USER=spark"
    else
        export USER="$CURRENT_USER"
        echo "[ENTRYPOINT] Running as $CURRENT_USER, set USER=$USER"
    fi
fi

echo "[ENTRYPOINT] Post user detection: $USER (UID: $CURRENT_UID)"
# Set additional environment variables for consistency
export LOGNAME="$USER"
export USERNAME="$USER"
export LOG_FILE_PATH="/opt/bitnami/spark/logs/spark-driver-$(date +%Y-%m-%d_%H-%M).log"
echo "[ENTRYPOINT] Set the path and timestamp for the spark-driver log file"
echo "[ENTRYPOINT] spark environment and logging configured"
echo "[ENTRYPOINT] Running: $@"
# $@ is probably ...  spark-submit --conf spark.jars.ivy=/tmp/.ivy --master local[*] /src/digit_flatmap.py"]
exec "$@"
