# Dockerfile for EEG PySpark pipeline
# bitnami public images are depricated now so have to use the legacy might transition to something else
FROM bitnamilegacy/spark:4.0.0

WORKDIR /app

# ? So why is there so much code here setting user context? 
# Spark can use a distributed file system called Hadoop which requires a unix user with a string username. This is super difficult to setup across all systems so there is a lot of code to ensure that singularity, docker, or on HPC it will work... 

# Install Python dependencies first (changes less frequently)
USER root
COPY ./requirements/docker.txt requirements.txt
RUN pip3 install --no-cache-dir -r requirements.txt

# Create spark user and group properly in the system 
RUN groupadd -g 1001 spark && \
    useradd -u 1001 -g spark -m -s /bin/bash -d /opt/bitnami/spark spark

# Make sure required Spark and mne directories are writable and fix permissions
RUN mkdir -p /opt/bitnami/spark/tmp && \
    mkdir -p /tmp/spark-events-history && \
    mkdir -p /tmp/spark-warehouse && \
    mkdir -p /tmp/.ivy2 && \
    mkdir -p /tmp/numba_cache && \
    mkdir -p /tmp/.cache/matplotlib && \
    chown -R spark:spark /opt/bitnami/spark && \
    chown -R spark:spark /tmp/spark-events-history && \
    chown -R spark:spark /tmp/spark-warehouse && \
    chown -R spark:spark /tmp/.ivy2 && \
    chown -R spark:spark /tmp/numba_cache && \
    chown -R spark:spark /tmp/.cache/matplotlib && \
    chmod -R 755 /opt/bitnami/spark/tmp && \
    chmod -R 755 /tmp/spark-events-history && \
    chmod -R 755 /tmp/spark-warehouse && \
    chmod -R 755 /tmp/.ivy2 && \
    chmod -R 755 /tmp/numba_cache && \
    chmod -R 755 /tmp/.cache/matplotlib

# Create nss_wrapper files for both Docker (user spark) and Singularity (user 0/root scenarios) refer to comment above with the '?' for explaination
RUN echo "spark:x:1001:1001:Spark User:/opt/bitnami/spark:/bin/bash" > /opt/bitnami/spark/tmp/nss_passwd && \
    echo "root:x:0:0:Root User:/root:/bin/bash" >> /opt/bitnami/spark/tmp/nss_passwd && \
    echo "spark:x:1001:" > /opt/bitnami/spark/tmp/nss_group && \
    echo "root:x:0:" >> /opt/bitnami/spark/tmp/nss_group && \
    chmod 666 /opt/bitnami/spark/tmp/nss_passwd && \
    chmod 666 /opt/bitnami/spark/tmp/nss_group

# Copy your pipeline code and entrypoint (do this last, changes most frequently)
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
COPY ./eeg_spark_etl/ ./eeg_spark_etl/
COPY ./main.py /app/main.py
COPY ./config_handler_temp.py /app/config_handler.py

# Copy test files
COPY ./run_all_tests.py /app/run_all_tests.py
COPY ./tests/ ./tests/

# Set environment variables for Numba/MNE compatibility in Docker
ENV NUMBA_CACHE_DIR=/tmp/numba_cache
ENV NUMBA_DISABLE_JIT=1
ENV MNE_LOGGING_LEVEL=WARNING
ENV MPLCONFIGDIR=/tmp/.cache/matplotlib

# Set LD_PRELOAD for nss_wrapper (required for proper user/group resolution in Docker for singularity setups) refer to comment above with the '?' for explaination
ENV LD_PRELOAD=/opt/bitnami/common/lib/libnss_wrapper.so
ENV NSS_WRAPPER_PASSWD=/opt/bitnami/spark/tmp/nss_passwd
ENV NSS_WRAPPER_GROUP=/opt/bitnami/spark/tmp/nss_group


# Use non-root Spark user - may not work with HPC systems and so we're using the entrypoint.sh to set the user correctly
USER spark

# Set custom entrypoint
ENTRYPOINT ["/entrypoint.sh"]

# Default command can be overridden
# All Spark configurations are now centralized in session_builder.py
CMD ["spark-submit", "/app/main.py"]
