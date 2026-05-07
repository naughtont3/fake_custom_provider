
all: help

help:
	-@echo "Targets:"
	-@echo ""
	-@echo "  make build"
	-@echo "  make stop"
	-@echo "  make start"
	-@echo "  make test"
	-@echo ""
	-@echo "  LITELLM_PORT=4567 make test2"
	-@echo ""

build:
	docker build -t fake-provider:latest .

stop:
	docker stop fake-provider
	docker rm -v fake-provider

start:
	docker run -d -p 9000:8000 --name fake-provider fake-provider:latest

test:
	curl -X POST http://127.0.0.1:9000/v1/chat \
		-H "X-Nexus-Key: test-nexus-key" \
		-H "Content-Type: application/json" \
		-d '{"model":"nexus-ultra-v1","messages":[{"role":"user","content":"test"}]}' \
	&& (echo ; echo "SUCCESS") || (echo ; echo "ERROR")

test2:
	TEST_PORT=$${LITELLM_PORT:-1234}; \
	echo "TEST_PORT=$$TEST_PORT"; \
	curl -X POST http://127.0.0.1:$$TEST_PORT/v1/chat/completions \
		-H "X-Nexus-Key: test-nexus-key" \
		-H "Content-Type: application/json" \
		-d '{"model":"nexus-ultra-v1","messages":[{"role":"user","content":"test"}]}' \
	&& (echo ; echo "SUCCESS") || (echo ; echo "ERROR")
