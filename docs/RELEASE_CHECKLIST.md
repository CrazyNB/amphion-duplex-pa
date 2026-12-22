# Open-Source Release Checklist (GitHub + Hugging Face)

Published repositories:
- **GitHub**: `https://github.com/CrazyNB/amphion-duplex-pa`
- **Hugging Face Model (Delta Weights Only)**: `https://huggingface.co/LanLanHuang/PA-9B-v4.2-Delta`
- **Hugging Face Showcase Dataset**: `https://huggingface.co/datasets/LanLanHuang/PA-9B-Duplex-Showcase`

---

## 1. Pre-Push Verification (GitHub)

```bash
# 1) Verify every published metric against results/*.json (0 GPU, <1s)
python3 scripts/reproduce_tables.py --verify

# 2) Verify M4 locked-vault zero-leakage test
PYTHONPATH=src python3 -m unittest tests/test_m4_zero_leakage.py -v

# 3) Confirm no local machine paths, tokens, or secrets are staged
git grep -nE "/Users/|file://|hf_[A-Za-z0-9]{10,}|gho_|ghp_|github_pat_" || echo "CLEAN"
```

---

## 2. Package & Upload Hugging Face Model (`LanLanHuang/PA-9B-v4.2-Delta`)

The exporter packages **delta weights only** (`adapter_lora.safetensors` + `pa9b_heads.pt`, ~350–450 MB), plus `README.md` (copied from `docs/MODEL_CARD.md`), `LICENSE`, `NOTICE`, `pa9b_config.json`, `images/case_F0.png`, `images/case_O3.png`, `benchmarks/*.json`, and SHA-256 `manifest.json`.

```bash
# 1) Export bundle from your v4.2 M2 directory
python3 scripts/export_hf_delta_bundle.py \
  --m2-dir /path/to/v4_2_run/m2 \
  --group G1 \
  --out-dir ./release_bundle/pa9b-v4.2-delta

# 2) Upload to Hugging Face Hub
hf upload LanLanHuang/PA-9B-v4.2-Delta ./release_bundle/pa9b-v4.2-delta . --repo-type model
```

---

## 3. Upload Hugging Face Showcase Dataset (`LanLanHuang/PA-9B-Duplex-Showcase`)

```bash
mkdir -p ./release_bundle/pa9b-duplex-showcase
cp docs/DATASET_CARD.md ./release_bundle/pa9b-duplex-showcase/README.md
cp LICENSE NOTICE ./release_bundle/pa9b-duplex-showcase/
cp test_suite_showcase/FEATURE_SHOWCASE_DATASET.md test_suite_showcase/showcase_results.json ./release_bundle/pa9b-duplex-showcase/
cp -r test_suite_showcase/wavs ./release_bundle/pa9b-duplex-showcase/wavs

hf upload LanLanHuang/PA-9B-Duplex-Showcase ./release_bundle/pa9b-duplex-showcase . --repo-type dataset
```
