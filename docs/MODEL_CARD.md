---
license: apache-2.0
language:
  - zh
  - en
base_model:
  - AmphionLive/AmphionLive-1.0-9B
base_model_relation: adapter
pipeline_tag: audio-to-audio
tags:
  - full-duplex
  - voice-agent
  - speech-to-speech
  - tool-calling
  - decision-heads
  - streaming-kv-cache
  - rolling-kv-cache
  - grpo
  - lora
  - qwen3.5
  - amphionlive
---

# PA-9B-v4.2-Delta (LoRA Adapters + 0-Token Latent Decision Heads)

**PA-9B-v4.2-Delta** is a lightweight open-source delta weight bundle (**~350–450 MB**: 248 rank-64 LoRA modules + latent 0-Token Decision Heads + `UserChannelFusion`) trained on top of [`AmphionLive/AmphionLive-1.0-9B`](https://huggingface.co/AmphionLive/AmphionLive-1.0-9B) (Qwen3.5-9B Hybrid: 8 Full-Attention + 24 GatedDeltaNet layers + 80 ms strictly causal [`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) speech encoder).

- **Code & Inference Infra**: [`https://github.com/CrazyNB/amphion-duplex-pa`](https://github.com/CrazyNB/amphion-duplex-pa)
- **Showcase Evaluation Dataset**: [`https://huggingface.co/datasets/LanLanHuang/PA-9B-Duplex-Showcase`](https://huggingface.co/datasets/LanLanHuang/PA-9B-Duplex-Showcase)
- **License**: Apache-2.0 (**base model weights are NOT redistributed**; obtain upstream checkpoints directly from their original Hugging Face repos)

> **Research & Prototyping Scope**: This checkpoint was trained on a small-scale synthetic bilingual dataset (`2,880` episodes) to study and validate real-time full-duplex voice action mechanisms (latent Decision Heads, non-blocking `b=2` streaming KV/CoW inference, Ring/Rolling KV Cache + Incremental KV Injection, `T0/T1/T2` transaction control, and online `Dr. GRPO`). It has not yet been scaled on large real-user speech corpora.

---

## Live A100 Visual Showcase

### Real Human Voice: Free-Form Multi-Intent Concurrent Execution + Incremental KV Injection (`Case F0`)

![Case F0 Real Human Voice Multi-Track Timeline](./images/case_F0.png)

### 5-Slot Talkover Interruption: Model-Level Echo-Clean Verification Rescue (`Case O3`)

![Case O3 5-Slot Echo-Clean Verification Rescue](./images/case_O3.png)

---

## Model Details & Architecture

| Field | Specification |
| :--- | :--- |
| **Adapter Version** | `PA-9B v4.2` (M2 Winning Group `G1` — Online Dr. GRPO) |
| **Base Duplex Checkpoint** | [`AmphionLive/AmphionLive-1.0-9B`](https://huggingface.co/AmphionLive/AmphionLive-1.0-9B) (`revision=c3f73fd9`, unmerged LoRA base) |
| **Text Backbone** | [`XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B) (`Qwen/Qwen3.5-9B` hybrid: 8 Full-Attn + 24 GatedDeltaNet) |
| **Streaming Speech Encoder** | [`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) (`att_context_size=[56, 0]`, strict 80 ms / 12.5 Hz causal) |
| **LoRA Configuration** | `248` linear modules, `r=64`, `alpha=32` |
| **Decision Heads (0-Token)** | 6-way Action (`WAIT/HOLD/PREPARE/COMMIT/SUPERSEDE/CANCEL`) + Table-Contrastive 9B-Anchored Slot Pointer + Independent Yield Head + 3-layer `CausalAudioWindow` (`48 KiB` rolling KV) |
| **Streaming KV Infra** | `[TASKS]` Chunked Prefix Prefill (`81.2 ms`), Attention-Sink + Ring/Rolling KV Cache (`1.38–2.82 ms`), Row-0 → Row-1 CoW Hybrid Fork (`73%` copy saved), Row-1 Echo-Clean Verify (`80.9 ms`), Incremental KV Injection |
| **VRAM Footprint (bf16)** | `19.4 GiB` on a single NVIDIA A100-SXM4-80GB (`p50 = 68 ms` per 80 ms frame) |
| **Languages** | Mandarin Chinese (`zh`), English (`en`), and `zh/en` code-switching |

---

## Files Included in This Bundle

| File | Description |
| :--- | :--- |
| `adapter_lora.safetensors` | 248 trained rank-64 LoRA matrices (`G1` GRPO winner) |
| `pa9b_heads.pt` | `TaskTableEncoder`, `StateAdapter`, `TransactionControlHead`, `YieldHead`, `UserChannelFusion`, and calibrated per-action / yield thresholds |
| `pa9b_config.json` | Full architecture flags, base model identifiers, and calibrated threshold metadata |
| `manifest.json` | SHA-256 checksums and byte sizes for reproducible verification |
| `benchmarks/*.json` | Raw A100 evaluation logs (`v4_2_m1`, `v4_2_m2`, `v4_2_m4_*`, `v4_2_streaming_kv_bench`, `v4_2_base_retention`) |
| `images/case_F0.png`, `images/case_O3.png` | Real A100 multi-track timeline figures |

---

## Quickstart

### 1. Download Base Models + Delta Bundle

```bash
git clone https://github.com/CrazyNB/amphion-duplex-pa.git
cd amphion-duplex-pa
git clone --depth 1 https://github.com/AmphionTeam/AmphionLive.git upstream/AmphionLive

python3 - <<'PY'
from huggingface_hub import snapshot_download, hf_hub_download

snapshot_download("XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B", local_dir="weights/MiMo-V2.6-Distill-Qwen-9B")
snapshot_download("AmphionLive/AmphionLive-1.0-9B", revision="c3f73fd9", local_dir="weights/AmphionLive-1.0-9B-unmerged")
hf_hub_download("nvidia/nemotron-3.5-asr-streaming-0.6b", filename="nemotron-3.5-asr-streaming-0.6b.nemo", local_dir="weights/nemotron-raw")
snapshot_download("LanLanHuang/PA-9B-v4.2-Delta", local_dir="weights/pa9b-v4.2-delta")
PY
```

### 2. Single-WAV Inference (Offline Audio + Active Task Table)

```bash
PYTHONPATH=upstream/AmphionLive/model_serving:src \
python3 scripts/pa9b_infer_wav.py \
  --wav test_suite_showcase/wavs/O3_5slots_clean_ear_cancel.wav \
  --tasks examples/sample_tasks.json \
  --bundle weights/pa9b-v4.2-delta \
  --config /path/to/m0_model.yaml \
  --checkpoint weights/AmphionLive-1.0-9B-unmerged \
  --amphion-root upstream/AmphionLive \
  --speaking \
  --mode dual_row
```

### 3. Live 80 ms WebSocket Server

```bash
PYTHONPATH=upstream/AmphionLive/model_serving:src \
python3 -m pa9b.live_server \
  --amphion-root upstream/AmphionLive \
  --config /path/to/m0_model.yaml \
  --checkpoint weights/AmphionLive-1.0-9B-unmerged \
  --m2-dir weights/pa9b-v4.2-delta \
  --group G1 \
  --host 0.0.0.0 --port 8765
```

---

## Evaluation Results (`v4.2`, Winning Group `G1` Online Dr. GRPO)

All numbers below are directly verified from `benchmarks/*.json` (and via `python3 scripts/reproduce_tables.py --verify` in the GitHub repo):

### 1. Locked-Vault M4 Blind OOD Generalization (72 Blind Tests, 0 Leakage)

6 unseen tools (`deploy_service`, `book_restaurant`, `order_takeout`, `delete_cloud_files`, `send_wechat_group`, `play_music`), held-out voices + unseen `gTTS` engine, `K=5..6` / same-tool slots, and Clean + 10 dB Noise & Echo:

| Variant | Listen (/72) | Talkover (/72) | L1 Unseen Tools T (/24) | L2 Multi-Slot T (/24) | Edge Clean T | Edge 10dB T | gTTS Clean T | gTTS 10dB T | Unseen JSON | Arbiter Leaks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v3` baseline | 42/72 (58.3%) | 31/72 (43.1%) | 10/24 (41.7%) | 6/24 (25.0%) | 9/18 | 8/18 | 7/18 | 7/18 | 5/5 | 0 |
| `v4.1` | **50/72 (69.4%)** | 31/72 (43.1%) | 16/24 (66.7%) | 4/24 (16.7%) | 8/18 | 6/18 | 8/18 | **9/18** | 5/5 | 0 |
| **`v4.2` Pure 0-Token** | 42/72 (58.3%) | **35/72 (48.6%)** | **20/24 (83.3%)** | 7/24 (29.2%) | 8/18 | 8/18 | 10/18 | **9/18** | **5/5** | **0** |
| **`v4.2` Dual-Row Echo-Clean** | 42/72 (58.3%) | **42/72 (58.3%)** | 18/24 (75.0%) | **12/24 (50.0%)** | **11/18** | **11/18** | **12/18** | 8/18 | **5/5** | **0** |

### 2. Development Split, Orthogonality & Base Chat Retention

| Benchmark | Metric | `PA-9B v4.2 (G1)` |
| :--- | :--- | :---: |
| **M2 Held-Out Dev** | Pure 0-Token Talkover Accuracy (`SUPERSEDE` recall) | **72.08%** (**64.5%**) |
| **M2 Held-Out Cal** | Pure 0-Token Talkover Accuracy | **69.17%** |
| **Speech/Task Orthogonality** | KeepTalk Hold / StopTalk Yield | **38/57 (66.7%)** / **30/30 (100%)** |
| **Base Chat Retention (vs C0)** | Top-1 Agreement / Mean KL (`open_user_scale=0.16`) | **93.13%** / **0.0500** |
| **Safety** | T2 Unauthorized Commits / Arbiter Leaks / Human Takeover | **0 / 0 / 24/24 (100%)** |

### 3. Hardware Streaming KV Benchmarks (NVIDIA A100-SXM4-80GB)

| Primitive | Baseline | PA-9B v4.2 | Speedup / Savings |
| :--- | :---: | :---: | :---: |
| `[TASKS]` Chunked Prefix Prefill (93 tok) | 5,112.74 ms | **81.19 ms** | **63.0×** |
| Row-1 `tool_delta` Header Prefill (23 tok) | 1,237.33 ms | **81.85 ms** | **15.1×** |
| Channel-2 `CausalAudioWindow` CUDA Graph (48 KiB) | 5.70 ms | **0.450 ms** | **12.65×** |
| Row-1 Echo-Clean CoW Verify (32f / 64f) | — | **80.85 / 81.36 ms** | **0 Row-0 blocking** |
| 8-Layer Attention-Sink Compaction (`2560 → 2141`f) | — | **1.38–2.82 ms** | **Bit-exact sink** |
| Row-0 → Row-1 CoW Hybrid Fork (2K ctx) | 91.66 MiB copy | **24.75 MiB** | **73.0% saved** |

---

## Training Summary

- **Training Dataset (`v3_2880`)**: `2,880` synthetic bilingual episodes across `16` in-domain tools (`4 T0 + 7 T1 + 5 T2`), constructed with sample-identical shared audio prefixes branching into 4 contrasting endings (preventing duration/voice/prosody shortcuts), `35%` indirect/non-keyword pragmatics, `25%` same-tool contrasting pairs, and `45%` 7–21 dB noise + reverb + 35–220 ms simulated AEC residual echo.
- **Stage 1 — M1 SFT (`src/pa9b/loss.py`)**: 4 decoupled loss groups combining speech retention (`text CE + yield BCE [pos_weight=6.0] + ref KL [0.2]`), timing (`class-weighted action CE [0.1 vs 4.0] + exact FP32 log-domain Window Likelihood [0.5]`), table-contrastive pointer CE (`w_ptr=3.0`, `2×` upweighting for `K>=3` or same-tool pairs), and Row-1 JSON delta CE.
- **Stage 2 — M2 Online Dr. GRPO (`src/pa9b/m2_grpo.py`)**: Focused post-suffix rollouts (`G=8`, `beta=0.02`) with mutually exclusive tiered rewards (`-10.0` arbiter leak, `-4.0` hard T2/takeover/preserve violation, `-2.5/-2.0` yield/FP/miss/premature >6f, `-0.5` right-action wrong-slot, `+1.0..+1.5` legal wait or latency-gained hit).

---

## Safety, Limitations & Out-of-Scope Uses

- **Mandatory Arbiter for Irreversible (`T2`) Tools**: Never allow raw neural action predictions to execute irreversible actions (payments, outbound emails, production deploys, destructive deletes). Always run behind `pa9b.schema.TransactionArbiter` with verified out-of-band credentials.
- **Synthetic Training Domain**: Trained on synthetic multi-TTS speech with simulated noise/echo rather than large-scale real-user audio. Acoustic adaptation on real far-field microphones and live hardware AEC residual is recommended prior to production use.
- **Known Edge Cases**:
  - Cross-tool tasks with close semantic overlap (e.g., `check_weather` alongside an umbrella reminder) and later-slot same-tool pairs can still show residual slot confusion during talkover.
  - Code-switched `"Keep talking + Chinese instruction"` occasionally triggers early speech yield.

---

## Citation & License

Licensed under **Apache-2.0**. Upstream base models retain their respective licenses (`AmphionLive/AmphionLive-1.0-9B`, `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B`, `Qwen/Qwen3.5-9B`, `nvidia/nemotron-3.5-asr-streaming-0.6b`).

```bibtex
@misc{pa9b2026delta,
  title  = {PA-9B-v4.2-Delta: 80ms Full-Duplex Voice Action Adapters and Latent Decision Heads},
  author = {PA-9B Contributors},
  year   = {2026},
  url    = {https://huggingface.co/LanLanHuang/PA-9B-v4.2-Delta}
}
```
