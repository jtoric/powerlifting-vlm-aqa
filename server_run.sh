#!/bin/bash
# Runs on the remote server via Apptainer (no root required).
# Called by run_on_server.ps1 over SSH.
set -e

log() { echo -e "\033[36m[$(date '+%H:%M:%S')]\033[0m $*"; }
ok()  { echo -e "\033[32m[$(date '+%H:%M:%S')] ✓ $*\033[0m"; }
err() { echo -e "\033[31m[$(date '+%H:%M:%S')] ✗ $*\033[0m" >&2; }

REMOTE_DIR="${1:-$HOME/mipropaper}"
shift || true
BENCH_ARGS=("$@")   # proslijeđeno u benchmark.py (npr. --force, --models ...)
OLLAMA_SIF="$HOME/ollama.sif"
BENCHMARK_SIF="$HOME/benchmark.sif"

cd "$REMOTE_DIR"

# ---------------------------------------------------------------------------
# Cleanup od prethodnog runa
# ---------------------------------------------------------------------------

log "Čišćenje starih Ollama procesa (portovi 11434, 11435)..."
pkill -u "$(whoami)" -f "ollama serve" 2>/dev/null || true
sleep 3

# benchmark_results se NE briše: benchmark.py ima resume (preskače spremljene
# runove) pa prekinuti run nastavlja gdje je stao. Za svjež run: --force.

# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

if [ ! -f "$OLLAMA_SIF" ]; then
    log "Pulling ollama image (jednom, može potrajati)..."
    apptainer pull "$OLLAMA_SIF" docker://ollama/ollama:latest
    ok "Ollama image spreman."
else
    ok "Ollama image već postoji, preskačem pull."
fi

if [ ! -f "$BENCHMARK_SIF" ]; then
    log "Building benchmark.sif (jednom, ~2 min)..."
    apptainer build --fakeroot "$BENCHMARK_SIF" "$REMOTE_DIR/benchmark.def"
    ok "benchmark.sif spreman."
else
    ok "benchmark.sif već postoji, preskačem build."
fi

# ---------------------------------------------------------------------------
# Ollama serveri — po jedan GPU
# ---------------------------------------------------------------------------

mkdir -p "$HOME/.ollama"

log "Pokretanje Ollama na GPU 0 (port 11434)..."
NVIDIA_VISIBLE_DEVICES=0 apptainer exec -c --nv --nvccli \
    --env OLLAMA_HOST=0.0.0.0:11434 \
    --env OLLAMA_MODELS=/ollama_models \
    --bind "$HOME/.ollama/models:/ollama_models" \
    "$OLLAMA_SIF" ollama serve > /dev/null 2>&1 &
PID0=$!

log "Pokretanje Ollama na GPU 1 (port 11435)..."
NVIDIA_VISIBLE_DEVICES=1 apptainer exec -c --nv --nvccli \
    --env OLLAMA_HOST=0.0.0.0:11435 \
    --env OLLAMA_MODELS=/ollama_models \
    --bind "$HOME/.ollama/models:/ollama_models" \
    "$OLLAMA_SIF" ollama serve > /dev/null 2>&1 &
PID1=$!

trap "kill $PID0 $PID1 2>/dev/null; wait $PID0 $PID1 2>/dev/null" EXIT

log "Čekam oba Ollama servera..."
until curl -s http://localhost:11434 > /dev/null 2>&1; do sleep 2; done
until curl -s http://localhost:11435 > /dev/null 2>&1; do sleep 2; done
ok "Oba Ollama servera su spremna."

# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

log "Pokretanje benchmarka (2 GPU-a paralelno)..."
apptainer exec -c --nv --nvccli \
    --env OLLAMA_HOSTS="http://localhost:11434,http://localhost:11435" \
    --bind "$REMOTE_DIR:/work" \
    --pwd /work \
    "$BENCHMARK_SIF" python benchmark.py "${BENCH_ARGS[@]}"

ok "Benchmark završen."
