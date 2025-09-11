IMAGE_NAME=eeg-spark-pipeline
TAG=latest
REGISTRY=nour333

# Clean → copy symlink target → build → clean approach
build: clean-config-handler copy-config-handler
	docker build -t $(IMAGE_NAME):$(TAG) .
	$(MAKE) clean-config-handler

build-no-cache: clean-config-handler copy-config-handler
	docker build --no-cache -t $(IMAGE_NAME):$(TAG) .
	$(MAKE) clean-config-handler

# Copy the real config-handler.py from parent directory (resolve symlink since symlink doesn't work in docker build)
copy-config-handler:
	@echo "📋 Copying unified config-handler.py to build context..."
	cp ./config_handler.py ./config_handler_temp.py
	@echo "✅ Config handler copied successfully"

# Clean up config handler
clean-config-handler:
	@rm -f ./config_handler_temp.py
	@echo "✅ Config handler cleaned"

run:
	docker run --rm $(IMAGE_NAME):$(TAG) $(ARGS)

shell:
	docker run -it --rm $(IMAGE_NAME):$(TAG) bash

push:
	docker tag $(IMAGE_NAME):$(TAG) $(REGISTRY)/$(IMAGE_NAME):$(TAG)
	docker push $(REGISTRY)/$(IMAGE_NAME):$(TAG)

# Test targets
test:
	@echo "🧪 Running PySpark pipeline tests..."
	python run_tests.py --suite unit

test-all:
	@echo "🧪 Running all PySpark pipeline tests..."
	python run_tests.py --suite all

test-unit:
	@echo "🧪 Running PySpark unit tests..."
	python run_tests.py --suite unit

test-integration:
	@echo "🧪 Running PySpark integration tests..."
	python run_tests.py --suite integration

test-transformers:
	@echo "🧪 Running PySpark transformer tests..."
	python run_tests.py --suite transformers

test-data-io:
	@echo "🧪 Running PySpark data I/O tests..."
	python run_tests.py --suite data_io

test-slow:
	@echo "🧪 Running PySpark slow tests..."
	python run_tests.py --suite slow

test-verbose:
	@echo "🧪 Running PySpark tests (verbose)..."
	python run_tests.py --suite all --verbose

test-coverage:
	@echo "🧪 Running PySpark tests with coverage..."
	python run_tests.py --suite all --coverage

test-parallel:
	@echo "🧪 Running PySpark tests in parallel..."
	python run_tests.py --suite all --parallel

test-containerized:
	@echo "🧪 Running containerized PySpark tests..."
	./run_tests_container.sh

# Development targets
setup:
	@echo "🔧 Setting up PySpark pipeline development environment..."
	@echo "📦 Installing dependencies..."
	pip install -r requirements/requirements.txt
	@echo "✅ PySpark pipeline development environment ready!"

# Utility targets
clean: clean-config-handler
	@echo "🧹 Cleaning up PySpark pipeline..."
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name ".pytest_cache" -delete
	find . -type d -name ".coverage" -delete
	@echo "✅ PySpark pipeline cleanup completed!"

help:
	@echo "🧪 PySpark Pipeline - Available Commands:"
	@echo ""
	@echo "📊 Testing Commands:"
	@echo "  make test                    - Run unit tests"
	@echo "  make test-all                - Run all tests"
	@echo "  make test-unit               - Run unit tests"
	@echo "  make test-integration        - Run integration tests"
	@echo "  make test-transformers       - Run transformer tests"
	@echo "  make test-data-io            - Run data I/O tests"
	@echo "  make test-slow               - Run slow tests"
	@echo "  make test-verbose            - Run tests with verbose output"
	@echo "  make test-coverage           - Run tests with coverage"
	@echo "  make test-parallel           - Run tests in parallel"
	@echo "  make test-containerized      - Run containerized tests"
	@echo ""
	@echo "🐳 Docker Commands:"
	@echo "  make build                   - Build Docker image"
	@echo "  make build-no-cache          - Build Docker image (no cache)"
	@echo "  make run                     - Run Docker container"
	@echo "  make shell                   - Open shell in Docker container"
	@echo "  make push                    - Push Docker image to registry"
	@echo ""
	@echo "🔧 Development Commands:"
	@echo "  make setup                   - Set up development environment"
	@echo "  make clean                   - Clean up temporary files"
	@echo "  make help                    - Show this help message"

.PHONY: build build-no-cache copy-config-handler clean-config-handler run shell push clean test test-all test-unit test-integration test-transformers test-data-io test-slow test-verbose test-coverage test-parallel test-containerized setup help

