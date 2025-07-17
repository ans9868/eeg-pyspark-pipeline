#!/bin/bash
set -e

echo "[ENTRYPOINT] creating the .ivy2 folder and running the start command"

mkdir -p "/tmp/.ivy2"


# Set spark environment variables for better container compatibility
# export SPARK_HOME=/opt/spark
# export PATH=$SPARK_HOME/bin:$PATH
# export PYTHONPATH=$SPARK_HOME/python:$PYTHONPATH

echo "[ENTRYPOINT] spark environment configured"
echo "[ENTRYPOINT] Running: $@"
# $@ is probably ...  spark-submit --conf spark.jars.ivy=/tmp/.ivy --master local[*] /src/digit_flatmap.py"]
exec "$@"
