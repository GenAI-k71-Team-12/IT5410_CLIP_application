#!/usr/bin/env bash
# Start backend (real mode, port 8000) and frontend (static, port 3000).
# Usage: scripts/run_dev.sh [artifact_version]   (default: coco2017-val-vitb32-v1)
set -euo pipefail
cd "$(dirname "$0")/.."

VERSION="${1:-coco2017-val-vitb32-v1}"
PY=".venv/bin/python"
DEVICE="cpu"
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null && DEVICE="cuda"

export CLIP_MODE=real
export CLIP_ARTIFACT_DIR="artifacts/$VERSION"
export CLIP_DATASET_ROOT="${CLIP_DATASET_ROOT:-data/processed/coco2017}"
export CLIP_DEVICE="${CLIP_DEVICE:-$DEVICE}"
export CLIP_METHODS="${CLIP_METHODS:-clip,bm25}"

trap 'kill 0' EXIT
$PY -m http.server 3000 --bind 127.0.0.1 --directory frontend >/dev/null 2>&1 &
echo "Frontend: http://localhost:3000"
echo "Backend : http://localhost:8000/docs  (device=$CLIP_DEVICE, artifact=$VERSION)"
$PY -m uvicorn clip_retrieval.backend.app:app --host 127.0.0.1 --port 8000
