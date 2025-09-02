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

# Utility targets
clean: clean-config-handler

.PHONY: build build-no-cache copy-config-handler clean-config-handler run shell push clean

