#!/bin/bash
#
# Containerized test runner for EEG PySpark Pipeline.
#
# This script builds a test container and runs tests inside it,
# ensuring tests run in the same environment as production.
#

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default values (matching Makefile)
IMAGE_NAME="eeg-spark-pipeline"
TAG="latest"
CONTAINER_NAME="eeg-pyspark-test-container"
TEST_SUITE="all"
VERBOSE=false
COVERAGE=false
LIVE=false
CLEANUP=true

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to show usage
show_usage() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -s, --suite SUITE     Test suite to run (unit|integration|spark|transformers|data_io|slow|unified_split|all)"
    echo "  -v, --verbose         Enable verbose output"
    echo "  -c, --coverage        Generate coverage report"
    echo "  -f, --test-file FILE  Run specific test file"
    echo "  -m, --markers MARKERS Pytest markers to filter tests"
    echo "  -l, --live            Show live test output (stream results in real-time)"
    echo "  --no-cleanup          Don't remove container after tests"
    echo "  --rebuild             Force rebuild of test image"
    echo "  -h, --help            Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0                                    # Run all tests"
    echo "  $0 --suite unit                      # Run only unit tests"
    echo "  $0 --suite transformers --verbose    # Run transformer tests with verbose output"
    echo "  $0 --suite unified_split             # Run unified intra-test-train split tests"
    echo "  $0 --coverage                        # Run tests with coverage report"
    echo "  $0 --test-file tests/test_transformers.py  # Run specific test file"
    echo "  $0 --live                            # Show live test output"
    echo "  $0 --markers 'spark and not slow'    # Run spark tests that are not slow"
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -s|--suite)
            TEST_SUITE="$2"
            shift 2
            ;;
        -v|--verbose)
            VERBOSE=true
            shift
            ;;
        -c|--coverage)
            COVERAGE=true
            shift
            ;;
        -f|--test-file)
            TEST_FILE="$2"
            shift 2
            ;;
        -m|--markers)
            MARKERS="$2"
            shift 2
            ;;
        -l|--live)
            LIVE=true
            shift
            ;;
        --no-cleanup)
            CLEANUP=false
            shift
            ;;
        --rebuild)
            REBUILD=true
            shift
            ;;
        -h|--help)
            show_usage
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            show_usage
            exit 1
            ;;
    esac
done

print_status "🚀 EEG PySpark Pipeline Containerized Test Runner"
echo "================================================================"

# Check if Docker is available
if ! command -v docker &> /dev/null; then
    print_error "Docker is not installed or not in PATH"
    exit 1
fi

print_success "Docker is available"

# Check if make is available
if ! command -v make &> /dev/null; then
    print_error "make is not installed or not in PATH"
    exit 1
fi

print_success "make is available"

# Check if we're in the right directory
if [ ! -d "eeg_spark_etl" ]; then
    print_error "eeg_spark_etl directory not found. Please run from the pipeline root directory."
    exit 1
fi

print_success "Running from correct directory"

# Build test image using Makefile
print_status "Building test image: $IMAGE_NAME using Makefile"

# Check if Makefile exists
if [ ! -f "Makefile" ]; then
    print_error "Makefile not found. Please run from the pipeline root directory."
    exit 1
fi

# Use Makefile to build the image
if [ "$REBUILD" = true ]; then
    print_status "Force rebuilding image (no cache)..."
    if ! make build-no-cache; then
        print_error "Failed to build test image using Makefile"
        exit 1
    fi
else
    if ! make build; then
        print_error "Failed to build test image using Makefile"
        exit 1
    fi
fi

print_success "Test image built successfully using Makefile"

# Prepare test command
TEST_CMD="python run_all_tests.py"

if [ -n "$TEST_FILE" ]; then
    TEST_CMD="$TEST_CMD --test-file $TEST_FILE"
else
    TEST_CMD="$TEST_CMD --suite $TEST_SUITE"
fi

if [ "$VERBOSE" = true ]; then
    TEST_CMD="$TEST_CMD --verbose"
fi

if [ "$COVERAGE" = true ]; then
    TEST_CMD="$TEST_CMD --coverage"
fi

if [ "$LIVE" = true ]; then
    TEST_CMD="$TEST_CMD --live"
fi

if [ -n "$MARKERS" ]; then
    TEST_CMD="$TEST_CMD --markers '$MARKERS'"
fi

print_status "Test command: $TEST_CMD"

# Run tests in container
print_status "Running tests in container..."

# Create a temporary directory for test results
TEST_RESULTS_DIR=$(mktemp -d)
print_status "Test results will be saved to: $TEST_RESULTS_DIR"

# Run the container
print_status "Docker command: docker run --rm --name $CONTAINER_NAME -v $TEST_RESULTS_DIR:/app/test_results $IMAGE_NAME:$TAG bash -c \"...\""
# -e PYTHONPATH=/opt/bitnami/spark/python/:/opt/bitnami/spark/python/lib/py4j.zip: \
if ! docker run --rm \
    --name "$CONTAINER_NAME" \
    -v "$TEST_RESULTS_DIR:/app/test_results" \
    -e PYTHONPATH=/opt/bitnami/spark/python/:/opt/bitnami/spark/python/lib/py4j.zip: \
    "$IMAGE_NAME:$TAG" \
    bash -c "
echo '=== PYTHON ENVIRONMENT DIAGNOSTICS ==='
echo 'Which python:'
which python
echo 'Python version:'
python --version
echo 'Python path:'
python -c 'import sys; print(\"\\n\".join(sys.path))'
echo 'Environment variables:'
env | grep -i python
env | grep -i spark
echo 'Trying to import pyspark:'
python -c 'import pyspark; print(\"PySpark import successful\")' || echo 'PySpark import failed'
echo '=== END DIAGNOSTICS ==='
echo ''
$TEST_CMD && cp -r /app/htmlcov /app/test_results/ 2>/dev/null || true
"; then
    
    print_error "Tests failed in container"
    
    if [ "$CLEANUP" = true ]; then
        print_status "Cleaning up..."
        # docker rmi "$IMAGE_NAME:$TAG" 2>/dev/null || true
        rm -rf "$TEST_RESULTS_DIR"
    fi
    
    exit 1
fi

print_success "Tests completed successfully in container"

# Copy test results if they exist
if [ -d "$TEST_RESULTS_DIR/htmlcov" ]; then
    print_status "Copying coverage report..."
    cp -r "$TEST_RESULTS_DIR/htmlcov" ./coverage_report/ 2>/dev/null || true
    print_success "Coverage report saved to ./coverage_report/"
fi

# Cleanup
if [ "$CLEANUP" = true ]; then
    print_status "Cleaning up..."
    rm -rf "$TEST_RESULTS_DIR"
    print_success "Cleanup completed"
fi

echo "================================================================"

