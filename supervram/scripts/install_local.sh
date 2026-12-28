#!/usr/bin/env bash
# Set up SuperVRAM on a Linux machine with an NVIDIA GPU, find its fastest settings and start the chat UI.
# Safe to run again: finished steps are skipped.
#
#   scripts/install_local.sh              everything
#   scripts/install_local.sh --no-start   stop after tuning
#
# Environment: SUPERVRAM_MODELS (default ~/models), SUPERVRAM_MODEL_URL, KIMI_API_KEY (optional, for Kimi K3.1 Pro).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA="$ROOT/third_party/llama.cpp"
BUILD="$LLAMA/build-3090"
export SUPERVRAM_MODELS="${SUPERVRAM_MODELS:-$HOME/models}"
MODEL=Qwen3-30B-A3B-Q8_0.gguf
URL="${SUPERVRAM_MODEL_URL:-https://huggingface.co/Qwen/Qwen3-30B-A3B-GGUF/resolve/main/$MODEL}"
START=1
case "${1:-}" in "") ;; --no-start) START=0 ;; *) sed -n '2,8p' "$0"; exit 2 ;; esac

step() { printf '\n== %s\n' "$*"; }
die() { printf '\nSTOPPED: %s\n' "$*" >&2; exit 1; }

step "Checking tools"
missing=()
for tool in git cmake g++ python3 curl nvidia-smi nvcc; do
    command -v "$tool" >/dev/null || missing+=("$tool")
done
if ((${#missing[@]})); then
    die "missing: ${missing[*]}
On Ubuntu: sudo apt install git cmake g++ python3 curl
nvidia-smi comes with the NVIDIA driver. nvcc comes with the CUDA toolkit; if it is installed, try:
  export PATH=/usr/local/cuda/bin:\$PATH"
fi
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv

step "Preparing llama.cpp"
if [[ ! -d "$LLAMA/.git" ]]; then
    "$ROOT/scripts/setup_llama_cpp.sh"
elif ! grep -q GGML_SCHED_EXPERT_CACHE_MAX_BATCH_ZC "$LLAMA/ggml/src/ggml-backend.cpp"; then
    # setup_llama_cpp.sh would wipe an existing checkout, so only add what is missing
    git -C "$LLAMA" apply "$ROOT/patches/0011-zero-copy-multi-token-batches.patch" ||
        die "$LLAMA is not at patch 0010. Move it away and run this again."
fi

step "Building llama-server (the first build takes a while)"
generator=()
if [[ ! -f "$BUILD/CMakeCache.txt" ]] && command -v ninja >/dev/null; then generator=(-G Ninja); fi
cmake -S "$LLAMA" -B "$BUILD" "${generator[@]}" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF
cmake --build "$BUILD" --target llama-server -j "$(nproc)"

step "Model: $SUPERVRAM_MODELS/$MODEL"
if [[ ! -f "$SUPERVRAM_MODELS/$MODEL" ]]; then
    mkdir -p "$SUPERVRAM_MODELS"
    curl -fsSLI -o /dev/null "$URL" || die "cannot reach $URL
Put $MODEL in $SUPERVRAM_MODELS yourself, or set SUPERVRAM_MODEL_URL."
    free_gib=$(($(df --output=avail -k "$SUPERVRAM_MODELS" | tail -1) / 1024 / 1024))
    ((free_gib >= 35)) || die "about 33 GB needed in $SUPERVRAM_MODELS, $free_gib GiB free"
    curl -fL -C - -o "$SUPERVRAM_MODELS/$MODEL.part" "$URL" # resumes if interrupted
    [[ "$(head -c 4 "$SUPERVRAM_MODELS/$MODEL.part")" == GGUF ]] || die "the download is not a GGUF file"
    mv "$SUPERVRAM_MODELS/$MODEL.part" "$SUPERVRAM_MODELS/$MODEL"
fi

step "Finding the fastest settings"
python3 "$ROOT/chat/tune.py" "$MODEL" || echo "Tuning did not finish; the UI will use its default settings."

if [[ -z "${KIMI_API_KEY:-}${MOONSHOT_API_KEY:-}" ]]; then
    echo "Kimi K3.1 Pro is off. To use it: export KIMI_API_KEY=... and start the chat server again."
fi
if ((START)); then
    step "Starting the chat UI (Ctrl+C stops it)"
    exec python3 "$ROOT/chat/server.py" --port 8788
fi
