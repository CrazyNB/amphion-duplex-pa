#!/usr/bin/env bash
# Fast M0 environment & checkpoint bootstrap for Colab A100/H100.
# Creates an isolated Python 3.12 uv venv at /content/.venv so AmphionLive's
# exact pinned dependencies (torch 2.10.0, transformers 5.14.1, numpy 1.26.4,
# NeMo 097dfe9e2f) install cleanly in ~3-5 min without touching Colab's system env.
set -euo pipefail

echo "=== [M0-SETUP] Hardware Audit ==="
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv
free -h
df -h /content

mkdir -p /content/weights /content/m0_out

if ! command -v ffmpeg >/dev/null 2>&1; then
  apt-get -qq update && apt-get -qq install -y ffmpeg
fi

if ! command -v uv >/dev/null 2>&1; then
  pip install -q uv
fi

if [[ ! -d /content/AmphionLive/.git ]]; then
  echo "=== [M0-SETUP] Cloning AmphionLive (pinned commit 49e48cc8) ==="
  git clone --depth 1 https://github.com/AmphionTeam/AmphionLive.git /content/AmphionLive
fi
echo "AmphionLive HEAD: $(git -C /content/AmphionLive rev-parse HEAD)"

VENV="/content/.venv"
if [[ ! -x "$VENV/bin/python" ]]; then
  echo "=== [M0-SETUP] Creating uv Python 3.12 venv ==="
  uv venv --python 3.12 "$VENV"
fi
PY="$VENV/bin/python"

if ! "$PY" -c "import torch, transformers, nemo" >/dev/null 2>&1; then
  echo "=== [M0-SETUP] Installing pinned torch 2.10.0 + AmphionLive deps ==="
  uv pip install --python "$PY" \
    torch==2.10.0 torchaudio==2.10.0 \
    --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python "$PY" \
    -r /content/AmphionLive/model_serving/requirements.txt \
    -c /content/AmphionLive/model_serving/constraints.txt
  uv pip install --python "$PY" --no-deps \
    "nemo_toolkit @ git+https://github.com/NVIDIA-NeMo/Speech.git@097dfe9e2f"
  uv pip install --python "$PY" \
    -r /content/AmphionLive/model_serving/requirements-nemo.txt \
    -c /content/AmphionLive/model_serving/constraints.txt
  uv pip install --python "$PY" edge-tts
fi

echo "=== [M0-SETUP] Downloading M0 checkpoints (Thinker 9B + Unmerged LoRA + Nemotron Encoder) ==="
"$PY" - <<'PY'
import os, tarfile
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

mimo_dir = Path("/content/weights/MiMo-V2.6-Distill-Qwen-9B")
if not (mimo_dir / "config.json").is_file():
    print("[DL] Downloading XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B ...", flush=True)
    snapshot_download(
        repo_id="XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B",
        local_dir=str(mimo_dir),
    )

ckpt_unmerged = Path("/content/weights/AmphionLive-1.0-9B-unmerged")
if not (ckpt_unmerged / "lora.safetensors").is_file():
    print("[DL] Downloading AmphionLive/AmphionLive-1.0-9B @ unmerged c3f73fd9 ...", flush=True)
    snapshot_download(
        repo_id="AmphionLive/AmphionLive-1.0-9B",
        revision="c3f73fd9285e0d4fb47147bdaec71c29f2131299",
        local_dir=str(ckpt_unmerged),
    )

enc_dir = Path("/content/weights/nemotron-3.5-asr-streaming-0.6b-extracted")
if not (enc_dir / "model_weights.ckpt").is_file():
    print("[DL] Downloading nvidia/nemotron-3.5-asr-streaming-0.6b ...", flush=True)
    nemo_path = hf_hub_download(
        repo_id="nvidia/nemotron-3.5-asr-streaming-0.6b",
        filename="nemotron-3.5-asr-streaming-0.6b.nemo",
        local_dir="/content/weights/nemotron-raw",
    )
    enc_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(nemo_path) as tar:
        for member in tar.getmembers():
            base = Path(member.name).name
            if base in ("model_config.yaml", "model_weights.ckpt"):
                f = tar.extractfile(member)
                (enc_dir / base).write_bytes(f.read())
    print("[DL] Extracted encoder assets for mmap loading.", flush=True)

print("[DL] All M0 assets ready!", flush=True)
PY

cat > /content/m0_model.yaml <<'YAML'
mimo_path: /content/weights/MiMo-V2.6-Distill-Qwen-9B
encoder_path: /content/weights/nemotron-3.5-asr-streaming-0.6b-extracted
dots_path: /content/weights/dots.tts-soar
encoder_prime_frames: 76
att_context_size: [56, 1]
fusion_dim: 1024
fusion_window_frames: 38
thinker_hidden_size: 4096
header_frames: null
talker_number_words: false
YAML

echo "=== [M0-SETUP] Complete! ==="
ls -lh /content/weights/
