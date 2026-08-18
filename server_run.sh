#!/bin/bash
# Runs on the remote server. Called by run_on_server.ps1 over SSH.
#
# Two modes, picked automatically:
#   apptainer - Ollama + benchmark run inside Apptainer images.
#   native    - no containers needed: official Ollama tarball in ~/ollama
#               (GPU works directly through the NVIDIA driver) + user-level
#               pip for python deps. Used when apptainer is not installed.
set -e

log() { echo -e "\033[36m[$(date '+%H:%M:%S')]\033[0m $*"; }
ok()  { echo -e "\033[32m[$(date '+%H:%M:%S')] ✓ $*\033[0m"; }
err() { echo -e "\033[31m[$(date '+%H:%M:%S')] ✗ $*\033[0m" >&2; }

REMOTE_DIR="${1:-$HOME/mipropaper}"
shift || true
BENCH_ARGS=("$@")   # forwarded to benchmark.py (e.g. --force, --models ...)

cd "$REMOTE_DIR"

# ---------------------------------------------------------------------------
# Cleanup from a previous run
# ---------------------------------------------------------------------------

log "Stopping stale Ollama processes (ports 11434, 11435)..."
pkill -u "$(whoami)" -f "ollama serve" 2>/dev/null || true
sleep 3

# benchmark_results is deliberately NOT deleted: benchmark.py resumes (skips
# saved runs), so an interrupted run continues where it stopped. For a fresh
# run pass --force.

# ---------------------------------------------------------------------------
# Per-mode setup
# ---------------------------------------------------------------------------

if command -v apptainer >/dev/null 2>&1; then
    MODE=apptainer
else
    MODE=native
fi
log "Mode: $MODE"

if [ "$MODE" = apptainer ]; then
    OLLAMA_SIF="$HOME/ollama.sif"
    BENCHMARK_SIF="$HOME/benchmark.sif"

    if [ ! -f "$OLLAMA_SIF" ]; then
        log "Pulling the ollama image (one-time, may take a while)..."
        apptainer pull "$OLLAMA_SIF" docker://ollama/ollama:latest
        ok "Ollama image ready."
    fi
    if [ ! -f "$BENCHMARK_SIF" ]; then
        log "Building benchmark.sif (one-time, ~2 min)..."
        apptainer build --fakeroot "$BENCHMARK_SIF" "$REMOTE_DIR/benchmark.def"
        ok "benchmark.sif ready."
    fi
    mkdir -p "$HOME/.ollama/models"

    start_ollama() {  # $1 = GPU index, $2 = port
        NVIDIA_VISIBLE_DEVICES=$1 apptainer exec -c --nv --nvccli \
            --env OLLAMA_HOST=0.0.0.0:$2 \
            --env OLLAMA_MODELS=/ollama_models \
            --bind "$HOME/.ollama/models:/ollama_models" \
            "$OLLAMA_SIF" ollama serve > /dev/null 2>&1 &
    }
    run_benchmark() {
        apptainer exec -c --nv --nvccli \
            --env OLLAMA_HOSTS="http://localhost:11434,http://localhost:11435" \
            --bind "$REMOTE_DIR:/work" \
            --pwd /work \
            "$BENCHMARK_SIF" python benchmark.py "${BENCH_ARGS[@]}"
    }
else
    OLLAMA_BIN="$HOME/ollama/bin/ollama"
    if [ ! -x "$OLLAMA_BIN" ]; then
        log "Downloading the Ollama tarball (one-time, ~1.4 GB)..."
        mkdir -p "$HOME/ollama"
        curl -fL https://github.com/ollama/ollama/releases/latest/download/ollama-linux-amd64.tar.zst \
            | tar --zstd -x -C "$HOME/ollama"
        ok "Ollama installed in ~/ollama."
    fi

    # opencv-python-headless instead of opencv-python: servers have no libGL/X.
    if ! python3 -c "import ollama, cv2" >/dev/null 2>&1; then
        log "pip install --user ollama opencv-python-headless (one-time)..."
        python3 -m pip install --user --quiet ollama opencv-python-headless
        ok "Python packages installed."
    fi

    start_ollama() {  # $1 = GPU index, $2 = port
        CUDA_VISIBLE_DEVICES=$1 OLLAMA_HOST=127.0.0.1:$2 \
            "$OLLAMA_BIN" serve > /dev/null 2>&1 &
    }
    run_benchmark() {
        OLLAMA_HOSTS="http://localhost:11434,http://localhost:11435" \
            python3 benchmark.py "${BENCH_ARGS[@]}"
    }
fi

# ---------------------------------------------------------------------------
# Ollama servers - one per GPU
# ---------------------------------------------------------------------------

log "Starting Ollama on GPU 0 (port 11434)..."
start_ollama 0 11434
PID0=$!

log "Starting Ollama on GPU 1 (port 11435)..."
start_ollama 1 11435
PID1=$!

trap "kill $PID0 $PID1 2>/dev/null; wait $PID0 $PID1 2>/dev/null" EXIT

log "Waiting for both Ollama servers..."
until curl -s http://localhost:11434 > /dev/null 2>&1; do sleep 2; done
until curl -s http://localhost:11435 > /dev/null 2>&1; do sleep 2; done
ok "Both Ollama servers are ready."

# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

log "Starting the benchmark (2 GPUs in parallel)..."
run_benchmark

ok "Benchmark finished."
