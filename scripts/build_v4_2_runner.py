#!/usr/bin/env python3
"""Package PA-9B v4.2 (Table-Contrastive + 9B-Anchored Pointer Routing + Dual-Row Clean-Ear CoW Verifier)
into a self-contained, disconnect-proof Colab runner: scripts/pa9b_v4_2_runner.py.
"""
from __future__ import annotations

import base64
import json
import lzma
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "src/pa9b/__init__.py",
    "src/pa9b/schema.py",
    "src/pa9b/streaming_kv.py",
    "src/pa9b/heads.py",
    "src/pa9b/loss.py",
    "src/pa9b/trainable_model.py",
    "src/pa9b/data_gen.py",
    "src/pa9b/data_gen_v2.py",
    "src/pa9b/data_gen_v2_1_extra.py",
    "src/pa9b/data_gen_v3.py",
    "src/pa9b/audio_pipeline.py",
    "src/pa9b/audio_pipeline_v2.py",
    "src/pa9b/audio_pipeline_v3.py",
    "src/pa9b/train_m1.py",
    "src/pa9b/m2_grpo.py",
    "src/pa9b/m3_ood_and_stream_demo.py",
    "src/pa9b/m4_true_ood_bench.py",
    "src/pa9b/eval_base_retention.py",
    "src/pa9b/eval_streaming_kv_bench.py",
    "tests/test_pa9b_core.py",
    "tests/test_m2_grpo.py",
    "tests/test_m4_zero_leakage.py",
    "tests/test_v4_dual_kv.py",
]

payload = {rel: (ROOT / rel).read_text(encoding="utf-8") for rel in FILES}
encoded = base64.b64encode(lzma.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8"))).decode("ascii")

RUNNER_TEMPLATE = r'''#!/usr/bin/env python3
"""PA-9B v4.2 Surgical Final Pipeline:
  1. Table-Contrastive TaskTableEncoder (zero-init key_diff_proj) + 9B-Anchored Decoupled Pointer Routing
     (zero-init ptr_h_proj + learnable ptr_a_damp) — 100% CUDA-Graph compatible!
  2. Warm-start from v4.1 M2 winner (Group R) for 2 pointer-focused convergence epochs (w_ptr=3.0,
     2.0x hard-slot multiplier on K>=3 & same-tool pairs, gentle LoRA lr=8e-6, KL-guarded @ open_user=0.16).
  3. Controlled M2 Matrix (S vs R vs G1) with balanced per-action threshold calibration.
  4. Real A100 6-primitive Streaming KV + CUDA-Graph + Row-1 Clean-Ear CoW Verification benchmark.
  5. M3 18-clip regression + STRICTLY LOCKED-VAULT M4 (reporting Listen, Pure 0-Token Talkover, AND
     Strictly-Causal Dual-Row Clean-Ear Talkover side-by-side!) + 30s Base Retention Probe.
"""
import base64, json, lzma, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

DRIVE_PA9B = Path("/content/drive/MyDrive/pa9b")
WORK = Path("/content/pa9b_work")
OUT_DRIVE = DRIVE_PA9B / "v4_2_run"
OUT_DRIVE.mkdir(parents=True, exist_ok=True)
LIVE_LOG = OUT_DRIVE / "live.log"
PY = "/content/.venv/bin/python"

def _append_log(buf: list[str]):
    if not buf:
        return
    try:
        with LIVE_LOG.open("a", encoding="utf-8") as f:
            f.write("".join(buf))
            f.flush()
            os.fsync(f.fileno())
    except Exception:
        pass
    buf.clear()

def run_cmd(cmd, env=None, allow_fail: bool = False):
    header = "\n$ " + " ".join(cmd) + "\n"
    sys.stdout.write(header)
    sys.stdout.flush()
    buf = [header]
    _append_log(buf)
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    last_sync = time.monotonic()
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        buf.append(line)
        now = time.monotonic()
        if (now - last_sync >= 15.0) or any(tag in line for tag in ("[PhaseB", "[DRIVE", "[EVAL", "[CALIBRATE]", "[FUSION-", "[M2-", "[M4", "[STREAM-DEMO]", "STREAMING KV-CACHE", "BASE MODEL RETENTION")):
            _append_log(buf)
            last_sync = now
    _append_log(buf)
    rc = p.wait()
    if rc != 0 and not allow_fail:
        raise RuntimeError(f"Command failed (rc={rc}): {cmd}")
    return rc

_append_log([f"\n=== PA-9B v4.2 Pointer-Routing + Dual-Row Clean-Ear Run Started ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n"])

DATA = "__ENCODED_DATA__"

for rel, txt in json.loads(lzma.decompress(base64.b64decode(DATA)).decode("utf-8")).items():
    p = WORK / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(txt, encoding="utf-8")
print(f"[BOOT] Extracted PA-9B v4.2 code into {WORK}", flush=True)

base_env = os.environ.copy()
base_env["PYTHONPATH"] = f"/content/AmphionLive/model_serving:{WORK}/src"
base_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
base_env["OMP_NUM_THREADS"] = "4"
base_env["MKL_NUM_THREADS"] = "4"

# Stage 0: Fail-Fast PyTorch Unit & Causal Dual-Row Parity Gate
run_cmd([PY, "-m", "unittest", "discover", "-s", str(WORK / "tests"), "-v"], env=base_env)

# Verify cached v3 2,880 audio features exist on local SSD
v3_data = WORK / "data/v3_2880"
if not (v3_data / "train_ready.jsonl").is_file():
    raise RuntimeError(f"Missing cached v3 dataset at {v3_data}!")
print(f"[DATA] Reusing cached 2,880 multi-TTS noisy episodes at {v3_data}", flush=True)

# Warm-start BOTH LoRA and heads directly from v4.1 M2 winner (Group R) or v4.1 M1!
init_lora, init_heads = "", ""
for l_cand, h_cand in [
    (WORK / "out_v4_1_m2/pa9b_m2_R_lora.safetensors", WORK / "out_v4_1_m2/pa9b_m2_R_heads.pt"),
    (WORK / "out_v4_1_m1/pa9b_m1_lora.safetensors", WORK / "out_v4_1_m1/pa9b_m1_heads.pt"),
    (DRIVE_PA9B / "v4_1_run/m2/pa9b_m2_R_lora.safetensors", DRIVE_PA9B / "v4_1_run/m2/pa9b_m2_R_heads.pt"),
    (DRIVE_PA9B / "v4_1_run/m1/pa9b_m1_lora.safetensors", DRIVE_PA9B / "v4_1_run/m1/pa9b_m1_heads.pt"),
]:
    if l_cand.is_file() and h_cand.is_file():
        init_lora, init_heads = str(l_cand), str(h_cand)
        break
assert init_lora and init_heads, "Missing v4.1 checkpoint for v4.2 warm-start!"
print(f"[WARMSTART] Resuming v4.2 directly from v4.1 winner: lora={init_lora}, heads={init_heads}", flush=True)

# Stage 1: M1 v4.2 — 2 Pointer-Focused Epochs (key_diff_proj + ptr_h_proj + 2x K>=3/same-tool ptr curriculum!)
v42_m1_out = WORK / "out_v4_2_m1"
v42_m1_drive = OUT_DRIVE / "m1"
if not (v42_m1_out / "m1_pilot_report.json").is_file():
    run_cmd([
        PY, "-u", str(WORK / "src/pa9b/train_m1.py"),
        "--amphion-root", "/content/AmphionLive",
        "--config", "/content/m0_model.yaml",
        "--checkpoint", "/content/weights/AmphionLive-1.0-9B-unmerged",
        "--data-dir", str(v3_data),
        "--out-dir", str(v42_m1_out),
        "--drive-mirror", str(v42_m1_drive),
        "--init-lora", init_lora,
        "--init-heads", init_heads,
        "--phase-a-epochs", "0",
        "--phase-b-epochs", "2",
        "--grad-accum", "8",
        "--arg-every", "2",
        "--head-lr", "1.5e-4",
        "--lora-lr", "8.0e-6",
        "--fusion-lr", "2.0e-5",
        "--unfreeze-fusion",
        "--open-user-init", "0.16",
        "--w-ptr", "3.0",
        "--hard-ptr-mult", "2.0",
        "--kl-every", "12",
        "--talkover-prob", "0.80",
        "--save-every-epoch",
        "--min-free-vram-gib", "22.0",
        "--skip-m0-tail",
    ], env=base_env)

# Stage 2: M2 v4.2 Controlled Matrix (S vs R vs G1 at temp=1.0, balanced threshold calibration)
v42_m2_out = WORK / "out_v4_2_m2"
v42_m2_drive = OUT_DRIVE / "m2"
if not (v42_m2_out / "m2_grpo_report.json").is_file():
    run_cmd([
        PY, "-u", str(WORK / "src/pa9b/m2_grpo.py"),
        "--amphion-root", "/content/AmphionLive",
        "--config", "/content/m0_model.yaml",
        "--checkpoint", "/content/weights/AmphionLive-1.0-9B-unmerged",
        "--m1-dir", str(v42_m1_out),
        "--data-dir", str(v3_data),
        "--out-dir", str(v42_m2_out),
        "--drive-mirror", str(v42_m2_drive),
        "--grpo-updates", "50",
        "--scenes-per-update", "4",
        "--group-size", "8",
        "--temperature", "1.0",
        "--min-free-vram-gib", "22.0",
        "--groups", "S", "R", "G1",
    ], env=base_env)

m2_rep = json.loads((v42_m2_out / "m2_grpo_report.json").read_text(encoding="utf-8"))
win_grp = m2_rep["selected_winner"]["group"]
win_th = float(m2_rep["groups"][win_grp]["eval"]["calibrated_th"])
win_yth = float(m2_rep["groups"][win_grp]["eval"]["calibrated_yth"])
print(f"[M2-WINNER] Selected group={win_grp} (th={win_th}, yth={win_yth}, by_act={m2_rep['groups'][win_grp]['eval'].get('calibrated_th_by_action')})", flush=True)

# Stage 3: M3 18-Clip Regression + Real-Time b=2 CUDA-Graph Streaming Demo (reuse cached M3 audio/feats)
v42_m3_out = WORK / "m3_ood_eval_v4_2"
v42_m3_out.mkdir(parents=True, exist_ok=True)
for prev_m3 in (WORK / "m3_ood_eval_v4_1", WORK / "m3_ood_eval_v4", WORK / "m3_ood_eval_v3"):
    for sub in ("audio", "feats"):
        src_s, dst_s = prev_m3 / sub, v42_m3_out / sub
        if src_s.is_dir() and not dst_s.exists():
            os.symlink(src_s, dst_s)
if not (v42_m3_out / "m3_ood_and_stream_report.json").is_file():
    run_cmd([
        PY, "-u", str(WORK / "src/pa9b/m3_ood_and_stream_demo.py"),
        "--amphion-root", "/content/AmphionLive",
        "--config", "/content/m0_model.yaml",
        "--checkpoint", "/content/weights/AmphionLive-1.0-9B-unmerged",
        "--m2-dir", str(v42_m2_out),
        "--heads-name", f"pa9b_m2_{win_grp}_heads.pt",
        "--lora-name", f"pa9b_m2_{win_grp}_lora.safetensors",
        "--act-th", str(win_th),
        "--yld-th", str(win_yth),
        "--work-dir", str(v42_m3_out),
        "--drive-mirror", str(OUT_DRIVE / "m3_ood"),
        "--min-free-vram-gib", "22.0",
    ], env=base_env)

# Stage 4: 20s Real A100 Streaming KV + CUDA-Graph + Row-1 Clean-Ear CoW Verification Benchmark
v42_kv_out = WORK / "streaming_kv_bench_v4_2"
if not (v42_kv_out / "streaming_kv_bench_report.json").is_file():
    run_cmd([
        PY, "-u", str(WORK / "src/pa9b/eval_streaming_kv_bench.py"),
        "--amphion-root", "/content/AmphionLive",
        "--config", "/content/m0_model.yaml",
        "--checkpoint", "/content/weights/AmphionLive-1.0-9B-unmerged",
        "--out-dir", str(v42_kv_out),
        "--drive-mirror", str(OUT_DRIVE / "streaming_kv_bench"),
    ], env=base_env, allow_fail=True)

# Stage 5: STRICTLY LOCKED-VAULT M4 (Listen + Pure 0-Token Talkover + Dual-Row Clean-Ear Talkover)
# Reuse cached locked-vault M4 wavs & 80ms features from v4_1/v4/v3 (zero network TTS flakiness!)
v42_m4_out = WORK / "m4_true_ood_v4_2"
v42_m4_out.mkdir(parents=True, exist_ok=True)
for prev_m4 in (WORK / "m4_true_ood_v4_1", WORK / "m4_true_ood_v4", WORK / "m4_true_ood_v3"):
    for sub in ("audio_edge_prosody_shift", "audio_gtts", "feats_edge_prosody_shift", "feats_gtts"):
        src_s, dst_s = prev_m4 / sub, v42_m4_out / sub
        if src_s.is_dir() and not dst_s.exists():
            os.symlink(src_s, dst_s)
for backend in ("edge_prosody_shift", "gtts"):
    if not (v42_m4_out / f"m4_true_ood_report_{backend}.json").is_file():
        run_cmd([
            PY, "-u", str(WORK / "src/pa9b/m4_true_ood_bench.py"),
            "--amphion-root", "/content/AmphionLive",
            "--config", "/content/m0_model.yaml",
            "--checkpoint", "/content/weights/AmphionLive-1.0-9B-unmerged",
            "--model-dir", str(v42_m2_out),
            "--heads-name", f"pa9b_m2_{win_grp}_heads.pt",
            "--lora-name", f"pa9b_m2_{win_grp}_lora.safetensors",
            "--act-th", str(win_th),
            "--yld-th", str(win_yth),
            "--tts-backend", backend,
            "--work-dir", str(v42_m4_out),
            "--drive-mirror", str(OUT_DRIVE / "m4_true_ood"),
            "--min-free-vram-gib", "22.0",
        ], env=base_env, allow_fail=True)

# Stage 6: 30s Base Model Retention Probe (PA-9B v4.2 vs Original AmphionLive-1.0-9B C0)
v42_ret_out = WORK / "base_retention_v4_2"
if not (v42_ret_out / "base_retention_report.json").is_file():
    run_cmd([
        PY, "-u", str(WORK / "src/pa9b/eval_base_retention.py"),
        "--amphion-root", "/content/AmphionLive",
        "--config", "/content/m0_model.yaml",
        "--checkpoint", "/content/weights/AmphionLive-1.0-9B-unmerged",
        "--model-dir", str(v42_m2_out),
        "--heads-name", f"pa9b_m2_{win_grp}_heads.pt",
        "--lora-name", f"pa9b_m2_{win_grp}_lora.safetensors",
        "--work-dir", str(v42_ret_out),
        "--drive-mirror", str(OUT_DRIVE / "base_retention"),
    ], env=base_env, allow_fail=True)

# Stage 7: Bundle ALL 7 JSON reports into /content/pa9b_v4_2_reports_final.zip for instant download
zip_path = Path("/content/pa9b_v4_2_reports_final.zip")
reports = {
    "v4_2_m1_report.json": v42_m1_out / "m1_pilot_report.json",
    "v4_2_m2_report.json": v42_m2_out / "m2_grpo_report.json",
    "v4_2_m3_ood_report.json": v42_m3_out / "m3_ood_and_stream_report.json",
    "v4_2_streaming_kv_bench.json": v42_kv_out / "streaming_kv_bench_report.json",
    "v4_2_m4_edge_prosody.json": v42_m4_out / "m4_true_ood_report_edge_prosody_shift.json",
    "v4_2_m4_gtts.json": v42_m4_out / "m4_true_ood_report_gtts.json",
    "v4_2_base_retention.json": v42_ret_out / "base_retention_report.json",
}
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for arcname, fp in reports.items():
        if fp.is_file():
            zf.write(fp, arcname)
shutil.copy2(zip_path, OUT_DRIVE / zip_path.name)
print(f"[BUNDLE] Packed {zip_path} ({zip_path.stat().st_size} bytes) + mirrored to Drive", flush=True)
print("\n=== PA-9B v4.2 POINTER ROUTING + DUAL-ROW CLEAN-EAR COMPLETE! ===", flush=True)
_append_log([f"\n=== PA-9B v4.2 COMPLETE ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n"])
'''

out = ROOT / "scripts/pa9b_v4_2_runner.py"
out.write_text(RUNNER_TEMPLATE.replace("__ENCODED_DATA__", encoded), encoding="utf-8")
print(f"Wrote {out} ({out.stat().st_size} bytes)")
