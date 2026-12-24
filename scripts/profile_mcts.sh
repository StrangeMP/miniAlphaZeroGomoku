#!/usr/bin/env bash
set -euo pipefail

MODE="Counters"
SIMS=1000
WARMUP_SIMS=100
THREADS=4
REPORT_NAME=""
THREAD_SWEEP=(1 2 4 6 8 12)

usage() {
  cat <<EOF
Usage: $0 [--mode Counters|Nsys] [--sims N] [--warmup-sims W] [--threads T] [--report-name PATH]

Examples:
  $0 --mode Counters --sims 2000 --warmup-sims 200
  $0 --mode Nsys --threads 4 --sims 2000 --warmup-sims 200
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --sims) SIMS="$2"; shift 2 ;;
    --warmup-sims) WARMUP_SIMS="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --report-name) REPORT_NAME="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [[ "$MODE" != "Counters" && "$MODE" != "Nsys" ]]; then
  echo "Invalid --mode: $MODE (expected Counters or Nsys)" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build-profile-${MODE}"

PROFILE_ENABLED="OFF"
NVTX_ENABLED="OFF"
if [[ "$MODE" == "Counters" ]]; then
  PROFILE_ENABLED="ON"
else
  NVTX_ENABLED="ON"
  if ! command -v nsys >/dev/null 2>&1; then
    echo "Nsight Systems CLI 'nsys' was not found on PATH." >&2
    exit 1
  fi
fi

cmake -S "$REPO_ROOT" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DMCTS_ENABLE_PROFILE="$PROFILE_ENABLED" \
  -DMCTS_ENABLE_NVTX="$NVTX_ENABLED"

cmake --build "$BUILD_DIR" --target profile_mcts -j "$(nproc)"

EXE_PATH="${BUILD_DIR}/profile_mcts"
if [[ ! -x "$EXE_PATH" ]]; then
  echo "Could not locate built executable: $EXE_PATH" >&2
  exit 1
fi

cd "$REPO_ROOT"

if [[ "$MODE" == "Counters" ]]; then
  for t in "${THREAD_SWEEP[@]}"; do
    printf '\n--- MCTS profiling: %d threads ---\n' "$t"
    "$EXE_PATH" --threads "$t" --sims "$SIMS" --warmup-sims "$WARMUP_SIMS"
  done
else
  if [[ -z "$REPORT_NAME" ]]; then
    REPORT_NAME="${REPO_ROOT}/profile/profile-mcts-$(date +%Y%m%d-%H%M%S)"
  fi
  nsys profile \
    --trace=cuda,nvtx,osrt \
    --sample=cpu \
    --cpuctxsw=process-tree \
    --capture-range=cudaProfilerApi \
    --cuda-memory-usage=true \
    --force-overwrite=true \
    -o "$REPORT_NAME" \
    "$EXE_PATH" \
    --threads "$THREADS" \
    --sims "$SIMS" \
    --warmup-sims "$WARMUP_SIMS"
  echo "Nsight report saved to: ${REPORT_NAME}.nsys-rep"
fi
