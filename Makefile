# Variables
CONTAINER_NAME := ollama_service
MODEL := gemma3:4b

.PHONY: help install setup-docker run status clean

help: ## Show this help menu
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Install Python dependencies using uv
	@echo "🚀 Syncing dependencies with uv..."
	uv sync

setup-docker: ## Start Ollama and pull Gemma 3
	@echo "🐳 Checking Docker..."
	@docker info > /dev/null 2>&1 || (echo "Error: Docker is not running" && exit 1)
	@if [ ! "$$(docker ps -q -f name=$(CONTAINER_NAME))" ]; then \
		echo "Starting Ollama container..."; \
		docker run -d -v ollama_data:/root/.ollama -p 11434:11434 --name $(CONTAINER_NAME) ollama/ollama; \
	fi
	@echo "📥 Pulling $(MODEL)..."
	docker exec -it $(CONTAINER_NAME) ollama pull $(MODEL)

status: ## Show model and container status
	@docker ps -f name=$(CONTAINER_NAME)
	@docker exec -it $(CONTAINER_NAME) ollama list

run: ## Execute the LangChain Agent
	uv run python src/agent.py

clean: ## Remove container and environment
	docker stop $(CONTAINER_NAME) || true
	docker rm $(CONTAINER_NAME) || true
	rm -rf .venv/