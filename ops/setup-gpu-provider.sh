#!/usr/bin/env bash
# ============================================================================
# setup-gpu-provider.sh — provision a fresh Ubuntu/CUDA GPU box as an
# OpenHydra provider (builds the agent from source, sets up an engine, and
# launches `provide`). Idempotent-ish; safe to re-run.
#
# Distilled from bringing up an RTX PRO 6000 Blackwell Lightning Studio
# (2026-08-18). Bakes in the lessons learned so a fresh box goes green fast:
#   • protobuf-compiler IS REQUIRED — network/build.rs compiles peer.proto via
#     prost-build and hard-fails without `protoc` (the #1 fresh-box gotcha).
#   • rustup dislikes running under sudo when $HOME != euid home — install Rust
#     as the normal user, use sudo ONLY for apt.
#   • The repo is public, so the agent builds with no git credentials.
#   • vLLM on brand-new silicon (Blackwell / CUDA 13) is bleeding-edge and may
#     need a matching torch build; Ollama "just works" and is the safe default.
#
# USAGE:
#   OH_ENGINE=ollama OH_MODEL=qwen3-coder:30b-a3b-fp16 bash setup-gpu-provider.sh
#   OH_ENGINE=vllm   OH_VLLM_MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct bash setup-gpu-provider.sh
#   OH_SKIP_ENGINE=1 bash setup-gpu-provider.sh          # deps + agent only
#
# Everything is overridable via the OH_* env vars below.
# ============================================================================
set -uo pipefail

# --- Config (override via env) ----------------------------------------------
REPO="${OH_REPO:-https://github.com/samtroberts/openhydra}"
SRC="${OH_SRC:-$HOME/openhydra-src}"
ENGINE="${OH_ENGINE:-ollama}"                                   # ollama | vllm
MODEL="${OH_MODEL:-qwen3-coder:30b-a3b-fp16}"                   # ollama tag
VLLM_MODEL="${OH_VLLM_MODEL:-Qwen/Qwen3-Coder-30B-A3B-Instruct}" # HF repo id (vllm)
BOOTSTRAP="${OH_BOOTSTRAP:-/ip4/45.79.190.172/tcp/4001/p2p/12D3KooWEL5wEL3foSWUk1E1rXHLbveqTahoHKhAsEYhDsLUkyWb}"
LISTEN_PORT="${OH_LISTEN_PORT:-4001}"
IDENTITY="${OH_IDENTITY:-$HOME/.openhydra/gpu-provider.key}"    # stable → peer id doesn't churn
DB="${OH_DB:-$HOME/.openhydra/gpu-provider.redb}"
LOG_DIR="${OH_LOG_DIR:-/tmp}"
SKIP_ENGINE="${OH_SKIP_ENGINE:-0}"

log(){ echo "[setup $(date +%H:%M:%S)] $*"; }
die(){ echo "[setup ERROR] $*" >&2; exit 1; }

# --- 1. System deps (protoc is the one everyone forgets) --------------------
log "installing system deps (protobuf-compiler, build tools)..."
sudo apt-get update -qq || die "apt update failed"
sudo apt-get install -y protobuf-compiler build-essential cmake pkg-config libssl-dev git curl \
  || die "apt install failed"
command -v protoc >/dev/null || die "protoc still missing after install"

# --- 2. Rust (as the normal user — never under sudo) ------------------------
if [ ! -x "$HOME/.cargo/bin/cargo" ]; then
  log "installing Rust toolchain..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y || die "rustup failed"
fi
# shellcheck disable=SC1091
source "$HOME/.cargo/env"

# --- 3. Build the agent -----------------------------------------------------
if [ ! -d "$SRC/.git" ]; then
  log "cloning $REPO -> $SRC ..."
  git clone --depth 1 "$REPO" "$SRC" || die "git clone failed"
fi
log "building openhydra-agent (release; first build ~10-20 min)..."
( cd "$SRC" && cargo build --release -p openhydra-agent ) || die "agent build failed"
AGENT="$SRC/target/release/openhydra-agent"
[ -x "$AGENT" ] || die "agent binary not found at $AGENT"
log "agent ready: $("$AGENT" --version)"

# --- 4. Engine --------------------------------------------------------------
ENGINE_KIND=""; ENGINE_URL=""
if [ "$SKIP_ENGINE" != "1" ]; then
case "$ENGINE" in
  ollama)
    if ! command -v ollama >/dev/null; then
      log "installing Ollama..."; curl -fsSL https://ollama.com/install.sh | sh || die "ollama install failed"
    fi
    pgrep -x ollama >/dev/null || { nohup ollama serve > "$LOG_DIR/ollama-serve.log" 2>&1 & sleep 6; }
    log "pulling $MODEL (may be tens of GB)..."
    ollama pull "$MODEL" || die "ollama pull failed"
    ENGINE_KIND="ollama"; ENGINE_URL="http://127.0.0.1:11434"
    ;;
  vllm)
    # NOTE: on brand-new GPUs (Blackwell/sm_120, CUDA 13) the default vLLM/torch
    # wheel may not match the silicon. If serve fails, install a torch build that
    # supports your compute capability, then re-run with OH_ENGINE=vllm.
    sudo apt-get install -y python3-pip python3-venv || die "pip/venv install failed"
    [ -d "$HOME/vllm-env" ] || python3 -m venv "$HOME/vllm-env"
    # shellcheck disable=SC1091
    source "$HOME/vllm-env/bin/activate"
    pip install --upgrade pip >/dev/null
    log "installing vLLM (pulls torch)..."; pip install vllm || die "pip install vllm failed"
    log "starting vLLM serving $VLLM_MODEL (downloads from HF on first run)..."
    nohup vllm serve "$VLLM_MODEL" --host 127.0.0.1 --port 8000 \
      --max-model-len 32768 --gpu-memory-utilization 0.9 > "$LOG_DIR/vllm-serve.log" 2>&1 &
    log "waiting for vLLM /v1/models (up to ~10 min for model load)..."
    up=0; for i in $(seq 1 120); do curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1 && { up=1; break; }; sleep 5; done
    [ "$up" = "1" ] || die "vLLM did not come up — see $LOG_DIR/vllm-serve.log (likely a Blackwell/CUDA torch mismatch)"
    ENGINE_KIND="vllm"; ENGINE_URL="http://127.0.0.1:8000"
    ;;
  *) die "unknown OH_ENGINE=$ENGINE (use ollama|vllm)";;
esac
fi

# --- 5. Launch the OpenHydra provider ---------------------------------------
if [ -n "$ENGINE_KIND" ]; then
  mkdir -p "$(dirname "$IDENTITY")"
  log "launching OpenHydra provider ($ENGINE_KIND @ $ENGINE_URL)..."
  nohup "$AGENT" \
    --identity "$IDENTITY" \
    --listen "/ip4/0.0.0.0/tcp/$LISTEN_PORT" --listen "/ip4/0.0.0.0/udp/$LISTEN_PORT/quic-v1" \
    --bootstrap "$BOOTSTRAP" \
    --status-bind 127.0.0.1:9464 \
    provide --engine-kind "$ENGINE_KIND" --engine "$ENGINE_URL" --db "$DB" \
    > "$LOG_DIR/oh-provider.log" 2>&1 &
  sleep 8
  log "provider announce lines:"; grep -aE "announced" "$LOG_DIR/oh-provider.log" | tail -3 || true
  log "DONE. provider log: $LOG_DIR/oh-provider.log ; status: curl 127.0.0.1:9464/status"
else
  log "DONE (deps + agent only). Binary: $AGENT"
fi
