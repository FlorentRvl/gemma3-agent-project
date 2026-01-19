# 💎 Gemma 3 AI Agent (Local CPU Edition)

This project implements a local AI Agent powered by **Google's Gemma 3 (4B)**. It uses **LangChain v1.0** for orchestration and **Ollama** (via Docker) to provide high-performance CPU inference without requiring a dedicated GPU.

---

## 📂 Project Structure

```text
gemma3-agent-project/
├── data/
│   ├── raw/                # Original CSV/JSON datasets
│   └── processed/          # Formatted JSONL for training (optional)
├── src/
│   ├── __init__.py
│   ├── agent.py            # Modern LangChain v1.0 Agent logic
│   └── preprocess.py       # Data formatting script
├── Makefile                # Command center for Docker & Python tasks
├── pyproject.toml          # UV project configuration
├── uv.lock                 # UV lockfile
└── README.md               # This guide

```

---

## 🚀 Step-by-Step Setup

### 1. Prerequisites

Ensure you have the following installed:

* **uv**: `curl -LsSf https://astral.sh/uv/install.sh | sh`
* **Docker**: Required for running the Ollama container.

### 2. Environment Setup

Sync your Python environment and dependencies:

```bash
make install

```

### 3. Start the Local Model

This command pulls the **Gemma 3 (4B)** model and starts the Ollama inference server inside a Docker container.

```bash
make setup-docker

```

*Note: This might take a few minutes depending on your internet speed (Model size: ~3.3GB).*

### 4. Run the Agent

Execute the agentic loop. The agent can "think" through problems and call Python tools (like inventory checks) to provide accurate answers.

```bash
make run

```

---

## 🧠 Technical Highlights

### LangChain v1.0 (2026 Standard)

This project uses the unified `create_agent` pattern. Unlike older versions, the agent is now a **Stateful Graph** that manages its own reasoning loop internally, reducing overhead for CPU-bound tasks.

### CPU-Optimized Inference

By using **Ollama**, we leverage `llama.cpp`'s quantization technology. The model is compressed to 4-bit, allowing it to run smoothly in standard system RAM (4GB-8GB) while maintaining high intelligence levels.

---

## 🛠 Available Commands

| Command | Description |
| --- | --- |
| `make install` | Installs all Python dependencies via `uv`. |
| `make setup-docker` | Starts Ollama in Docker and pulls Gemma 3. |
| `make run` | Launches the LangChain agent. |
| `make status` | Checks if the model and container are active. |
| `make clean` | Stops the Docker container and cleans temp files. |

---

## 📝 License

This project is open-source. Usage of Gemma 3 is subject to [Google's Gemma Terms of Use](https://ai.google.dev/gemma/terms).

```