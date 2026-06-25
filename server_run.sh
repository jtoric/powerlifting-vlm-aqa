#!/bin/bash
# Runs on the remote server via Apptainer (no root required).
# Called by run_on_server.ps1 over SSH.
set -e

REMOTE_DIR="${1:-$HOME/mipropaper}"
OLLAMA_SIF="$HOME/ollama.sif"
PYTHON_SIF="$HOME/python.sif"
PACKAGES_DIR="$HOME/packages"

cd "$REMOTE_DIR"

# Pull Apptainer images once; skip if already present.
if [ ! -f "$OLLAMA_SIF" ]; then
    echo ">> Pulling ollama image (one-time, may take a while)..."
    apptainer pull "$OLLAMA_SIF" docker://ollama/ollama:latest
fi
if [ ! -f "$PYTHON_SIF" ]; then
    echo ">> Pulling python image (one-time)..."
    apptainer pull "$PYTHON_SIF" docker://python:3.11-slim
fi

# Install Python packages into a local dir (no root needed).
if [ ! -d "$PACKAGES_DIR/ollama" ]; then
    echo ">> Installing Python packages..."
    apptainer exec "$PYTHON_SIF" pip install \
        --target="$PACKAGES_DIR" \
        ollama opencv-python-headless
fi

# Start Ollama server in the background.
echo ">> Starting Ollama server..."
mkdir -p "$HOME/.ollama"
apptainer exec --nv \
    --bind "$HOME/.ollama:/root/.ollama" \
    "$OLLAMA_SIF" ollama serve &
OLLAMA_PID=$!
trap "kill $OLLAMA_PID 2>/dev/null" EXIT

# Wait until server is ready.
until curl -s http://localhost:11434 > /dev/null 2>&1; do sleep 2; done
echo ">> Ollama ready."

# Run benchmark.
echo ">> Running benchmark..."
apptainer exec --nv \
    --env PYTHONPATH="$PACKAGES_DIR" \
    --bind "$REMOTE_DIR:/work" \
    "$PYTHON_SIF" python /work/benchmark.py

echo ">> Benchmark done."
