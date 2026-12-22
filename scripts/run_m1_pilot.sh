#!/usr/bin/env bash
set -euo pipefail

PY="/content/.venv/bin/python"
WORK="/content/pa9b_work"
DATA_DIR="$WORK/data/pilot_1k"
AUDIO_CACHE="$WORK/audio_cache"
FEAT_DIR="$WORK/feats_80ms"
OUT_DIR="$WORK/out_m1_pilot"
DRIVE_MIRROR=""
if [[ -d /content/drive/MyDrive ]]; then
  DRIVE_MIRROR="/content/drive/MyDrive/pa9b/m1_pilot"
  mkdir -p "$DRIVE_MIRROR"
  echo "[M1] Google Drive mounted -> will mirror checkpoints & reports to $DRIVE_MIRROR"
else
  echo "[M1] Google Drive not mounted -> saving locally to $OUT_DIR"
fi

export PYTHONPATH="$WORK/src:${PYTHONPATH:-}"
export AMPHION_FUSED_NORM=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== [1/4] Running pa9b unit tests (torch + arbiter + window likelihood + zero-init) ==="
"$PY" -m unittest "$WORK/tests/test_pa9b_core.py" -v

echo "=== [2/4] Generating 1,000-episode stratified bilingual branching pilot (250 families x 4) ==="
"$PY" -m pa9b.data_gen --out-dir "$DATA_DIR" --num-families 250 --seed 20261217

echo "=== [3/4] Synthesizing byte-identical shared-prefix audio + offline [56,0] 80ms extraction ==="
"$PY" -m pa9b.audio_pipeline \
  --manifest-dir "$DATA_DIR" \
  --cache-dir "$AUDIO_CACHE" \
  --feat-dir "$FEAT_DIR" \
  --amphion-root /content/AmphionLive \
  --encoder-path /content/weights/nemotron-3.5-asr-streaming-0.6b-extracted \
  --concurrency 12

echo "=== [4/4] Running M0 tail check + M1 Phase A/B training + Held-Out Bilingual Eval ==="
"$PY" -u "$WORK/src/pa9b/train_m1.py" \
  --amphion-root /content/AmphionLive \
  --config /content/m0_model.yaml \
  --checkpoint /content/weights/AmphionLive-1.0-9B-unmerged \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --drive-mirror "$DRIVE_MIRROR" \
  --phase-a-epochs 2 \
  --phase-b-epochs 2 \
  --grad-accum 8
