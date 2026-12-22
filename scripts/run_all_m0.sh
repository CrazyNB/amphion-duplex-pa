#!/usr/bin/env bash
set -euo pipefail
mkdir -p /content/m0_out
bash /content/m0_scripts/m0_setup_colab.sh
AMPHION_FUSED_NORM=1 /content/.venv/bin/python /content/m0_scripts/m0_probe_1_state_and_blocking.py \
  --amphion-root /content/AmphionLive \
  --config /content/m0_model.yaml \
  --checkpoint /content/weights/AmphionLive-1.0-9B-unmerged \
  --output /content/m0_out/m0_probe_1_report.json
/content/.venv/bin/python /content/m0_scripts/m0_make_bilingual_samples.py --out-dir /content/m0_audio
AMPHION_FUSED_NORM=1 /content/.venv/bin/python /content/m0_scripts/m0_probe_2_160ms_vs_80ms.py \
  --amphion-root /content/AmphionLive \
  --config /content/m0_model.yaml \
  --checkpoint /content/weights/AmphionLive-1.0-9B-unmerged \
  --manifest /content/m0_audio/manifest.json \
  --output /content/m0_out/m0_probe_2_report.json
python3 - <<'SUMMARY_PY'
import json
from pathlib import Path
p1 = json.loads(Path('/content/m0_out/m0_probe_1_report.json').read_text())
p2 = json.loads(Path('/content/m0_out/m0_probe_2_report.json').read_text())
print("\n================ COPY FROM HERE (M0 RESULT) ================")
print(json.dumps({
    "probe1": p1,
    "probe2": {
        "causality_160ms": p2.get("causality_160ms"),
        "causality_80ms": p2.get("causality_80ms"),
        "encoder_timing": p2.get("encoder_timing"),
        "feature_similarity": p2.get("feature_similarity"),
        "clips": p2.get("clips"),
    }
}, ensure_ascii=False, indent=2))
print("================ COPY END (M0 RESULT) ================")
SUMMARY_PY
