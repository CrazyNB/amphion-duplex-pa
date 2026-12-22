# PA-9B: 80ms Full-Duplex Voice Action Prototype & Streaming KV Inference

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Base Model](https://img.shields.io/badge/Base%20Model-AmphionLive--1.0--9B-orange)](https://huggingface.co/AmphionLive/AmphionLive-1.0-9B)
[![Hugging Face Model Card](https://img.shields.io/badge/%F0%9F%A4%97%20Model%20Card-PA--9B--v4.2--Delta-yellow)](docs/MODEL_CARD.md)
[![Hugging Face Dataset Card](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset%20Card-Showcase%20Suite-green)](docs/DATASET_CARD.md)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

[简体中文](README.zh-CN.md) · [Hugging Face Model Card](docs/MODEL_CARD.md) · [Dataset Card](docs/DATASET_CARD.md) · [Technical Sharing Report (中文)](docs/skydive-tech-sharing-report.md) · [Ablation Report (中文)](docs/TECHNICAL_REPORT.md) · [Release Checklist](docs/RELEASE_CHECKLIST.md)

> **Project Scope**: **PA-9B (`v4.2`)** is an open-source research and engineering prototype exploring the internal mechanisms behind real-time full-duplex voice action agents (inspired by systems like SkyDive) using a single **9B** open-source speech model (`AmphionLive-1.0-9B`, `<20 GiB` VRAM on one A100). Training uses a small-scale synthetic dataset (`2,880` episodes) to validate the architecture, latent Decision Heads, streaming KV infrastructure, transaction state machine, and online `Dr. GRPO` loop—not large-scale real-speech scaling.

---

## Live A100 Showcase Results

Before diving into architecture details, here are two real multi-track timelines captured on a single **NVIDIA A100-SXM4-80GB** running `PA-9B v4.2` (`G1` GRPO winner), aligned to real millisecond timestamps and measured audio RMS waveforms:

### 1. Real Human Voice: Free-Form Multi-Intent Concurrent Execution + Incremental KV Injection (`Case F0`)

Starting from an **empty task table**, a live human speaker delivers four consecutive requests in one breath (Hangzhou weather → Hangzhou-to-Beijing flights → mid-speech revision `"8:00 AM"` → A100 VRAM specs + a non-actionable remark about a bidding meeting). While the user is **still speaking subsequent clauses**, the background row dispatches real APIs (`Open-Meteo` 164 ms, `Wikipedia + Google News` 489 ms) and mocks concurrently, upgrades the flight slot in place to `ep=2`, streams **8 incremental KV injections (`+549 tok`)** into Row-0 without recomputing audio history, deduplicates the remark (`0` false tasks), maintains `68.47 ms` median 80 ms frame latency (`0` dropped frames), and summarizes all live results immediately once the speaker finishes:

![Case F0 Real Human Voice Multi-Track Timeline](docs/images/case_F0.png)

### 2. 5-Slot Talkover Interruption: Model-Level Echo-Clean Verification Rescue (`Case O3`)

With **5 active tasks** online (`weather`, `lights`, `water reminder`, `AC`, `email`) and the assistant actively speaking, the user interrupts: *"Cancel the water reminder, keep the other four running."* Row-0 suffers internal self-speech interference and initially points to the last slot `M1 (87%)`; Row-1 runs a single strictly causal **80 ms echo-clean verification** over unattenuated user audio (`u[0..t]` without assistant speech tokens), rescuing the middle slot **`R1 (92%)`** while `YieldHead` stays at `4.2%` so the assistant finishes speaking without interruption:

![Case O3 5-Slot Echo-Clean Verification Rescue](docs/images/case_O3.png)

More timelines (`F1–F2`, `O1–O2`, unseen tools `U1–U3`, T2 safety guard `S1`) are documented in [docs/skydive-tech-sharing-report.md](docs/skydive-tech-sharing-report.md) and [test_suite_showcase/FEATURE_SHOWCASE_DATASET.md](test_suite_showcase/FEATURE_SHOWCASE_DATASET.md).

---

## Architecture Overview

Unlike Request/Response pipelines (`VAD → ASR → LLM → JSON tool_call → TTS`) that wait for end-of-turn pauses, couple barge-in with task cancellation, or freeze listening during serial JSON decoding (`454–1,817 ms`), PA-9B runs a **non-blocking multi-track loop at 12.5 Hz (80 ms/frame)**:

```mermaid
flowchart LR
    Mic["16kHz User Audio Stream"] --> Enc["Nemotron Streaming Encoder<br/>80ms Strict Causal [56, 0]"]
    Tasks["Dynamic Task Table [TASKS]"] --> Prefill["Chunked KV Prefill (81.2ms)<br/>Pinned in Attention Sink"]

    Enc --> Row0["Row-0: Main Audio + Speech Loop<br/>9B Hybrid (8 Full-Attn + 24 DeltaNet)<br/>Ring/Rolling KV Cache"]
    Prefill -->|"CoW Shared KV (0-byte copy)"| Row0
    Prefill -->|"CoW Shared [TASKS] KV"| Row1["Row-1: Non-Blocking Worker (b=2)<br/>Echo-Clean Verify (80.9ms) + JSON Decode"]

    Row0 -->|"0-Token Latent State h[t]"| Heads["Lightweight Decision Heads (0.45ms)<br/>Action (6-way) · Pointer · Yield"]
    Enc -->|"48 KiB Rolling Audio Window"| Heads

    Heads -->|"Orthogonal Speech Floor"| Floor["Assistant Voice (Keep / Yield)"]
    Heads -->|"Trigger / Soft Scout"| Row1
    Row1 -->|"Verified Action + Slot + JSON"| Arb["Deterministic TransactionArbiter<br/>T0 / T1 Epoch / T2 Credential Gate"]
    Arb --> Exec["Async Tool Executor"]
    Exec -->|"Incremental KV Injection"| Row0
```

### Key Technical Modules

1. **Latent Decision Heads (`src/pa9b/heads.py`)**:
   - Attached directly to the 9B hidden state `h[t]` plus a 3-layer strictly causal `CausalAudioWindow` (`48 KiB` rolling KV, **0.450 ms** CUDA Graph).
   - Emits three parallel signals every 80 ms with **0 decoded control tokens**:
     - **Action Head (6-way)**: `{WAIT, HOLD, PREPARE, COMMIT, SUPERSEDE, CANCEL}`
     - **Table-Contrastive Pointer Head**: Subtracts per-table active slot mean (`row - table_mean`) with a 9B-anchored residual to disambiguate multi-slot and same-tool tasks (`ptr_loss: 0.516 → 0.217`).
     - **Independent Yield Head**: Decouples *"stop talking"* from *"cancel background tasks"*.
2. **Non-Blocking `b=2` Dual-Row Execution & Model-Level Echo-Clean Verification (`src/pa9b/streaming_kv.py`)**:
   - Because 9B decode is memory-bandwidth bound, batching `b=1 → b=2` adds only **1.3 ms/step** (`15.65 ms → 16.93 ms`). Row-1 handles JSON parameter decoding without blocking Row-0's 80 ms listening tick (`0` frames audio backlog vs `22` frames serial).
   - During talkover, Row-1 forks `[TASKS]` KV via Copy-on-Write (`73.0%` copy bytes saved at 2K context) and runs a single strictly causal **80.9 ms** forward pass over pure user audio `u[0..t]` (stripping assistant speech tokens) to verify and rescue multi-slot pointers.
3. **Streaming KV Infra: `Ring/Rolling KV Cache` + `Incremental KV Injection` (`src/pa9b/streaming_kv.py`, `src/pa9b/live_server.py`)**:
   - **Ring/Rolling KV Cache**: The 24 GatedDeltaNet layers maintain constant `O(1)` state; the 8 Full-Attention layers pin system + `[TASKS]` tokens in an Attention Sink and roll out oldest audio frames in `1.38–2.82 ms` (bit-exact sink preservation).
   - **Incremental KV Injection**: Whenever an async background tool finishes, only the compact structured result (`~100–160 tok`) is incrementally prefilled into Row-0's current KV write pointer without recomputing prior audio, grounding the spoken summary in real returned facts.
4. **Transaction Control & Deterministic Safety (`src/pa9b/schema.py`)**:
   - Classifies tools into **`T0`** (read-only queries, auto-concurrent), **`T1`** (reversible state updates, guarded by monotonic `epoch` numbers against stale overwrites), and **`T2`** (irreversible actions such as transfers/emails/deploys, locked in `DRAFT` until an out-of-band `trusted_credential` passes the deterministic `TransactionArbiter`). Respects human UI takeover locks (`100%`).
5. **Anti-Shortcut Synthetic Data, Window-Likelihood Loss & Online Dr. GRPO (`src/pa9b/data_gen_v3.py`, `src/pa9b/loss.py`, `src/pa9b/m2_grpo.py`)**:
   - Sample-identical shared audio prefixes branch into 4 contrasting endings so the streaming model cannot guess labels from prosody, voice, or duration.
   - 4-group M1 SFT loss with exact FP32 log-domain **Window Likelihood** + KL anchor to frozen `AmphionLive-1.0-9B`, followed by tiered-reward **Online Dr. GRPO** (`G1` winner).

---

## Verified Benchmark Results

Every table below is backed by raw JSON logs in [`results/`](results/) and verified in `<1s` without a GPU via `python3 scripts/reproduce_tables.py --verify`.

### 1. Locked-Vault M4 Out-of-Domain Benchmark (72 Blind Tests, 0 Leakage)

Strictly isolated by [`tests/test_m4_zero_leakage.py`](tests/test_m4_zero_leakage.py): **6 unseen tools**, held-out voices + unseen **`gTTS`** engine, `K=5..6` / same-tool multi-slot tables, and **Clean + 10 dB Noise & Echo**.

| Model | Listen (/72) | Talkover (/72) | L1 Unseen Domains T (/24) | L2 Multi-Slot T (/24) | Edge Clean T | Edge 10dB T | gTTS Clean T | gTTS 10dB T | Unseen JSON | Arbiter Leaks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v2.1` | 37/72 (51.4%) | 27/72 (37.5%) | 11/24 (45.8%) | 11/24 (45.8%) | 8/18 | 7/18 | 7/18 | 5/18 | 4/5 | 0 |
| `v3` | 42/72 (58.3%) | 31/72 (43.1%) | 10/24 (41.7%) | 6/24 (25.0%) | 9/18 | 8/18 | 7/18 | 7/18 | **5/5** | 0 |
| `v4` (3 ep) | 41/72 (56.9%) | 27/72 (37.5%) | 8/24 (33.3%) | 4/24 (16.7%) | 7/18 | 7/18 | 6/18 | 7/18 | **5/5** | 0 |
| `v4.1` | **50/72 (69.4%)** | 31/72 (43.1%) | 16/24 (66.7%) | 4/24 (16.7%) | 8/18 | 6/18 | 8/18 | **9/18** | **5/5** | 0 |
| **`v4.2` (Pure 0-Token)** | 42/72 (58.3%) | **35/72 (48.6%)** | **20/24 (83.3%)** | 7/24 (29.2%) | 8/18 | 8/18 | 10/18 | **9/18** | **5/5** | **0** |
| **`v4.2` (Dual-Row Echo-Clean)** | 42/72 (58.3%) | **42/72 (58.3%)** | 18/24 (75.0%) | **12/24 (50.0%)** | **11/18** | **11/18** | **12/18** | 8/18 | **5/5** | **0** |

### 2. M1 / M2 Development Progression & Base Chat Retention

| Version | `ptr_loss` | M2 Winner | `dev_talkover` | `cal_talkover` | `SUPERSEDE` T | `KeepTalk` Ortho | Base Retention Top-1 (Mean KL) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v3` | 0.5158 | `G1` | 51.67% | 54.58% | 16.1% | 22/57 (38.6%) | 93.93% (0.0271) |
| `v4` | 0.4691 | `G1` | 47.08% | 48.33% | 16.1% | 16/57 (28.1%) | 93.76% (0.0405) |
| `v4.1` | 0.2346 | `R` | 67.92% | 65.42% | 51.6% | 33/57 (57.9%) | 93.30% (0.0457) |
| **`v4.2`** | **0.2174** | **`G1` (GRPO)** | **72.08%** (`S`: 72.50%) | **69.17%** | **64.5%** | **38/57 (66.7%)** | **93.13%** (0.0500) |

### 3. Hardware Streaming KV & Non-Blocking Benchmarks (A100-SXM4-80GB & M0 Probe)

| Primitive (Qwen3.5-9B: 8 Full-Attn + 24 DeltaNet) | Baseline | PA-9B v4.2 | Speedup / Savings |
| :--- | :---: | :---: | :---: |
| `[TASKS]` Prefix KV Prefill (4 tasks / 93 tok) | 5,112.74 ms (serial) | **81.19 ms** (chunked) | **63.0×** |
| Row-1 `tool_delta` Header Prefill (23 tok) | 1,237.33 ms (serial) | **81.85 ms** (chunked) | **15.1×** |
| Channel-2 `CausalAudioWindow` KV (48 KiB, isolated A100) | 5.70 ms (46f recompute) | **0.450 ms** (CUDA Graph) | **12.65×** |
| Row-1 Echo-Clean CoW Verify (32f=2.56s / 64f=5.12s) | — | **80.85 ms / 81.36 ms** | **1 tick, 0 Row-0 block** |
| 8-Layer Attention-Sink Compaction (`2560 → 2141` frames) | — | **1.38–2.82 ms** | **Bit-exact sink** |
| Row-0 → Row-1 CoW Hybrid Fork (2K context) | 91.66 MiB copy | **24.75 MiB** (DeltaNet only) | **73.0% copy saved** |
| M0 Dual-Row `b=2` Async Arg Decode (32 / 128 tok) | 454 / 1,817 ms block | **0.84 / 0.92 ms fork** | **0 frames audio backlog** |

---

## Quickstart

### 1. Verify Published Benchmark Tables Locally (0 GPU, <1s)

```bash
python3 scripts/reproduce_tables.py --verify
```

### 2. Run Unit & Zero-Leakage Tests

```bash
# Zero-leakage benchmark isolation check (pure Python, no GPU required)
PYTHONPATH=src python3 -m unittest tests/test_m4_zero_leakage.py -v

# Full unit test suite (requires PyTorch)
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### 3. Prepare Base Models & PA-9B Delta Weights

PA-9B distributes **delta weights only** (~350–450 MB: 248 rank-64 LoRA modules + Decision Heads). Base checkpoints are downloaded directly from their official upstream Hugging Face repos:

```bash
# 1) Clone upstream AmphionLive runtime
git clone --depth 1 https://github.com/AmphionTeam/AmphionLive.git upstream/AmphionLive

# 2) Download upstream base checkpoints + PA-9B-v4.2-Delta
python3 - <<'PY'
from huggingface_hub import snapshot_download, hf_hub_download

snapshot_download("XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B", local_dir="weights/MiMo-V2.6-Distill-Qwen-9B")
snapshot_download("AmphionLive/AmphionLive-1.0-9B", revision="c3f73fd9", local_dir="weights/AmphionLive-1.0-9B-unmerged")
hf_hub_download("nvidia/nemotron-3.5-asr-streaming-0.6b", filename="nemotron-3.5-asr-streaming-0.6b.nemo", local_dir="weights/nemotron-raw")

# Download PA-9B-v4.2-Delta adapters & Decision Heads
snapshot_download("LanLanHuang/PA-9B-v4.2-Delta", local_dir="weights/pa9b-v4.2-delta")
PY
```

### 4. Single-WAV CLI Inference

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

### 5. Real-Time A100 WebSocket Server + Local Interactive Console

Launch the live streaming server (supports live microphone 80 ms WebSocket streaming, concurrent `Open-Meteo` / `Wikipedia + Google News` tools, incremental KV injection, and full telemetry recording):

```bash
# On GPU host (e.g. single A100-80GB, ~19.4 GiB VRAM)
PYTHONPATH=upstream/AmphionLive/model_serving:src \
python3 -m pa9b.live_server \
  --amphion-root upstream/AmphionLive \
  --config /path/to/m0_model.yaml \
  --checkpoint weights/AmphionLive-1.0-9B-unmerged \
  --m2-dir weights/pa9b-v4.2-delta \
  --group G1 \
  --host 0.0.0.0 --port 8765

# On local machine: serve the multi-track telemetry & playback UI (web/index.html)
python3 scripts/serve_local_ui.py --backend http://<gpu-host>:8765 --port 8787
```

### 6. Export a Hugging Face Delta Bundle & Reproduce Training

```bash
# Package LoRA + Decision Heads + Model Card + timeline assets + SHA-256 manifest for Hugging Face
python3 scripts/export_hf_delta_bundle.py \
  --m2-dir /path/to/v4_2_run/m2 \
  --group G1 \
  --out-dir ./release_bundle/pa9b-v4.2-delta

# Full end-to-end v4.2 training & M4 evaluation pipeline (single 80GB A100)
python3 scripts/pa9b_v4_2_runner.py
```

---

## Repository Layout

```text
amphion-duplex-pa/
├── README.md                            # English GitHub landing page
├── README.zh-CN.md                      # Chinese GitHub landing page
├── LICENSE                              # Apache-2.0
├── NOTICE                               # Upstream attributions
├── pyproject.toml                       # Python package metadata (pa9b==0.4.2)
├── docs/
│   ├── MODEL_CARD.md                    # Hugging Face Model Card (copied as HF README.md)
│   ├── DATASET_CARD.md                  # Hugging Face Dataset Card for the showcase suite
│   ├── skydive-tech-sharing-report.md   # Results-first Chinese engineering deep-dive
│   ├── TECHNICAL_REPORT.md              # Full Chinese ablation & architecture report
│   ├── RELEASE_CHECKLIST.md             # GitHub + Hugging Face publishing commands
│   └── images/                          # 10 Retina 2x multi-track timeline PNGs (F0..S1)
├── examples/
│   └── sample_tasks.json                # Sample multi-slot active task table
├── src/pa9b/
│   ├── schema.py                        # Action taxonomy, task table, T0/T1/T2 TransactionArbiter
│   ├── heads.py                         # TaskTableEncoder, CausalAudioWindow, Decision Heads
│   ├── streaming_kv.py                  # [TASKS] KV prefill, Sink+Ring KV, CoW Fork, Echo-Clean verify
│   ├── trainable_model.py               # Unmerged LoRA + 9B Hybrid forward + arg-row replay
│   ├── loss.py                          # 4-group M1 objective + exact FP32 Window Likelihood
│   ├── train_m1.py                      # M1 training + per-action threshold calibration
│   ├── m2_grpo.py                       # Controlled S / R / Online Dr. GRPO matrix
│   ├── live_server.py                   # Real-time 80ms WebSocket server + Incremental KV Injection
│   ├── tool_executor.py                 # Live Open-Meteo / Wiki+News APIs + async Mock sandbox
│   ├── session_recorder.py              # Frame-level telemetry & audio session recorder
│   ├── m4_true_ood_bench.py             # Locked-Vault M4 blind OOD benchmark
│   ├── eval_streaming_kv_bench.py       # 6-primitive A100 Streaming KV hardware benchmark
│   ├── eval_base_retention.py           # Base chat KL & Top-1 retention probe
│   └── data_gen*.py / audio_pipeline*.py
├── scripts/
│   ├── reproduce_tables.py              # 0-GPU verification of every published number
│   ├── export_hf_delta_bundle.py        # Turnkey Hugging Face delta bundle packager
│   ├── pa9b_infer_wav.py                # Real WAV single-command inference CLI
│   ├── serve_local_ui.py                # Local static + proxy server for web/index.html
│   ├── render_case_timelines.py         # Multi-track PNG timeline renderer
│   └── pa9b_v4_2_runner.py              # End-to-end A100 v4.2 runner
├── web/
│   └── index.html                       # Live multi-track voice console & recorded-run player
├── test_suite_showcase/                 # 10-case A100 verified showcase JSON & dataset docs
├── tests/                               # Core, GRPO, zero-leakage, and dual-KV unit tests
└── results/                             # Complete raw JSON artifacts across M0 and v1..v4.2
```

---

## Limitations

1. **Small-Scale Synthetic Training**: Trained on `2,880` synthetic bilingual episodes rather than large-scale real-user speech. Real-world deployment requires scaling real microphone data, far-field acoustics, and long multi-turn histories.
2. **Semantically Overlapping Cross-Tool Disambiguation**: When two different tools share closely related semantics (e.g., `check_weather` and a `"bring umbrella"` reminder), talkover pointers can still confuse the two slots even when the JSON argument extractor extracts the right parameter.
3. **Code-Switched `"Keep talking"` Yield Edge Cases**: Pure-ZH and pure-EN keep-talking interruptions are well calibrated, while mixed `"Keep talking + Chinese revise"` occasionally triggers early speech yield.
4. **Mandatory Deterministic Guard for T2 Tools**: Never execute irreversible (`T2`) side effects directly from raw model outputs—always route through `TransactionArbiter` with out-of-band credential verification.

---

## Citation

```bibtex
@misc{pa9b2026,
  title  = {PA-9B: 80ms Full-Duplex Voice Action Prototype and Streaming KV Inference},
  author = {PA-9B Contributors},
  year   = {2026},
  url    = {https://github.com/CrazyNB/amphion-duplex-pa}
}
```

## License & Upstream Attribution

Licensed under **Apache-2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).  
No upstream base model weights are redistributed in this repository. Please obtain the upstream checkpoints directly under their respective licenses:
- [`AmphionLive/AmphionLive-1.0-9B`](https://huggingface.co/AmphionLive/AmphionLive-1.0-9B) & [`AmphionTeam/AmphionLive`](https://github.com/AmphionTeam/AmphionLive) (Apache-2.0)
- [`XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B) (derived from `Qwen/Qwen3.5-9B`)
- [`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
