#!/bin/bash
set -e

echo "[ENTRYPOINT] creating the .ivy2 folder and running the start command"

mkdir -p "/tmp/.ivy2"

# Set spark environment variables for better container compatibility
# personal notes and reminders for myself:
# export SPARK_HOME=/opt/spark
# export PATH=$SPARK_HOME/bin:$PATH
# export PYTHONPATH=$SPARK_HOME/python:$PYTHONPATH
# Set HADOOP_USER_NAME with strategy that matches our user setup:
# Docker: USER=spark (UID 1001) -> HADOOP_USER_NAME=spark
# Singularity: USER=root (UID 0) -> HADOOP_USER_NAME=spark (but USER=root for UnixPrincipal)
echo "[ENTRYPOINT] Spark 4.0.0"

# ? why is there so much code setting up the user context?
# So there is a file storage program called hadoop in spark which we are not using but it is required to use spark
# Hadoop checks if there is a user name set for the current user and if not it will crash (the username has to be a string)
# So below is a bunch of code to ensure that the user name is set to spark for hadoop

# Always use 'spark' for Hadoop operations regardless of container runtime
export HADOOP_USER_NAME="spark"

# Detect current user for debugging and consistency with session_builder.py
CURRENT_USER=$(whoami 2>/dev/null || echo "unknown")
CURRENT_UID=$(id -u 2>/dev/null || echo "unknown")

echo "[ENTRYPOINT] Set HADOOP_USER_NAME=$HADOOP_USER_NAME"
echo "[ENTRYPOINT] Current user context: $CURRENT_USER (UID: $CURRENT_UID)"

# *checking and setting the user context*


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

# Dynamically add current user to nss_wrapper files if not already present
# This is critical for HPC systems where the user ID may not exist in the container
if [ "$CURRENT_UID" != "0" ] && [ "$CURRENT_UID" != "1001" ] && [ -n "$USER" ] && [ "$USER" != "spark" ] && [ "$USER" != "root" ]; then
  echo "[ENTRYPOINT] Setting up HPC user '$USER:$CURRENT_UID' in writable location"

  # Use writable /tmp location for HPC environments where container may be read-only
  NSS_PASSWD_FILE="/tmp/nss_passwd_hpc"
  NSS_GROUP_FILE="/tmp/nss_group_hpc"

  # Copy original files to writable location and add HPC user
  echo "[ENTRYPOINT] Creating writable nss files in /tmp"
  cp /opt/bitnami/spark/tmp/nss_passwd "$NSS_PASSWD_FILE" 2>/dev/null || {
    # If copy fails, create minimal file with required users
    echo "spark:x:1001:1001:Spark User:/opt/bitnami/spark:/bin/bash" >"$NSS_PASSWD_FILE"
    echo "root:x:0:0:Root User:/root:/bin/bash" >>"$NSS_PASSWD_FILE"
  }

  cp /opt/bitnami/spark/tmp/nss_group "$NSS_GROUP_FILE" 2>/dev/null || {
    # If copy fails, create minimal file with required groups
    echo "spark:x:1001:" >"$NSS_GROUP_FILE"
    echo "root:x:0:" >>"$NSS_GROUP_FILE"
  }

  # Check for UID conflicts and add user if safe
  if grep -q ":x:$CURRENT_UID:" "$NSS_PASSWD_FILE" 2>/dev/null; then
    echo "[ENTRYPOINT] WARNING: UID $CURRENT_UID already exists, skipping user addition"
    echo "[ENTRYPOINT] Existing entry: $(grep ":x:$CURRENT_UID:" "$NSS_PASSWD_FILE")"
  else
    if ! grep -q "^$USER:" "$NSS_PASSWD_FILE" 2>/dev/null; then
      echo "[ENTRYPOINT] Adding '$USER' to writable nss_passwd file"
      echo "$USER:x:$CURRENT_UID:$CURRENT_UID:HPC User:/home/$USER:/bin/bash" >>"$NSS_PASSWD_FILE"
    fi

    if ! grep -q "^$USER:" "$NSS_GROUP_FILE" 2>/dev/null; then
      echo "[ENTRYPOINT] Adding '$USER' to writable nss_group file"
      echo "$USER:x:$CURRENT_UID:" >>"$NSS_GROUP_FILE"
    fi
  fi

  # Update environment variables to point to writable files
  export NSS_WRAPPER_PASSWD="$NSS_PASSWD_FILE"
  export NSS_WRAPPER_GROUP="$NSS_GROUP_FILE"
  echo "[ENTRYPOINT] Updated NSS_WRAPPER paths for HPC compatibility"
  echo "[ENTRYPOINT] NSS_WRAPPER_PASSWD=$NSS_WRAPPER_PASSWD"
  echo "[ENTRYPOINT] NSS_WRAPPER_GROUP=$NSS_WRAPPER_GROUP"
else
  if [ "$USER" = "spark" ] || [ "$USER" = "root" ]; then
    echo "[ENTRYPOINT] Using built-in user configuration: $USER"
  else
    echo "[ENTRYPOINT] Skipping nss_wrapper update (root/spark UID or invalid user)"
  fi
fi

echo "[ENTRYPOINT] Post detection and setting of user context: $USER (UID: $CURRENT_UID)"
# Set additional environment variables for consistency
export LOGNAME="$USER"
export USERNAME="$USER"
export LOG_FILE_PATH="/opt/bitnami/spark/logs/spark-driver-$(date +%Y-%m-%d_%H-%M).log"
echo "[ENTRYPOINT] Set the path and timestamp for the spark-driver log file"
echo "[ENTRYPOINT] spark environment and logging configured"
echo "[ENTRYPOINT] Running: $@"
# $@ is probably ...  spark-submit --conf spark.jars.ivy=/tmp/.ivy --master local[*] /src/digit_flatmap.py"]
exec "$@"
