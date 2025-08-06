# Dockerfile for EEG PySpark pipeline
FROM bitnami/spark:3.5.6

WORKDIR /app

# Install Python dependencies
USER root
COPY ./requirements/docker.txt requirements.txt
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy your pipeline code and entrypoint
COPY ./eeg_spark_etl/ ./eeg_spark_etl/
COPY ./main.py /app/main.py
COPY entrypoint.sh /entrypoint.sh

# Make sure required Spark directories are writable and fix permissions
RUN mkdir -p /opt/bitnami/spark/tmp && \
    mkdir -p /tmp/spark-warehouse && \
    mkdir -p /tmp/.ivy2 && \
    mkdir -p /tmp/numba_cache && \
    mkdir -p /tmp/.cache/matplotlib && \
    chmod -R 777 /opt/bitnami/spark/tmp && \
    chmod -R 777 /tmp/spark-warehouse && \
    chmod -R 777 /tmp/.ivy2 && \
    chmod -R 777 /tmp/numba_cache && \
    chmod -R 777 /tmp/.cache/matplotlib && \
    chmod +x /entrypoint.sh

# Create nss_passwd file for nss_wrapper (required for LD_PRELOAD in session_builder.py)
RUN echo "spark:x:1001:1001:Spark User:/opt/bitnami/spark:/bin/bash" > /opt/bitnami/spark/tmp/nss_passwd && \
    chmod 644 /opt/bitnami/spark/tmp/nss_passwd

# Set environment variables for Numba/MNE compatibility in Docker
ENV NUMBA_CACHE_DIR=/tmp/numba_cache
ENV NUMBA_DISABLE_JIT=1
ENV MNE_LOGGING_LEVEL=WARNING
ENV MPLCONFIGDIR=/tmp/.cache/matplotlib

# Set LD_PRELOAD for nss_wrapper (required for proper user/group resolution in Docker)
ENV LD_PRELOAD=/opt/bitnami/common/lib/libnss_wrapper.so

# should copy the conf file here i think

# Use non-root Spark user
USER 1001

# Set custom entrypoint
ENTRYPOINT ["/entrypoint.sh"]

# Default command can be overridden
# All Spark configurations are now centralized in session_builder.py
CMD ["spark-submit", "/app/main.py"]
