#!/usr/bin/env python3
"""Package PA-9B v4.2 Live A100 Server + Environment Bootstrap + Cloudflare Tunnel
into a single self-contained Colab runner: scripts/pa9b_live_server_colab.py.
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
    "src/pa9b/train_m1.py",
    "src/pa9b/m3_ood_and_stream_demo.py",
    "src/pa9b/live_server.py",
    "scripts/m0_setup_colab.sh",
]

payload = {rel: (ROOT / rel).read_text(encoding="utf-8") for rel in FILES}
encoded = base64.b64encode(lzma.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8"))).decode("ascii")

TEMPLATE = r'''#!/usr/bin/env python3
"""PA-9B v4.2 Live A100 Deployment Runner (Bootstrap + Server + Cloudflare HTTPS/WSS Tunnel)."""
import base64, json, lzma, os, re, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

WORK = Path("/content/pa9b_work")
DRIVE_M2 = Path("/content/drive/MyDrive/pa9b/v4_2_run/m2")
PY = "/content/.venv/bin/python"
PORT = 8765

DATA = "__ENCODED_DATA__"
for rel, txt in json.loads(lzma.decompress(base64.b64decode(DATA)).decode("utf-8")).items():
    p = WORK / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(txt, encoding="utf-8")
print(f"[DEPLOY] Extracted PA-9B v4.2 live server files into {WORK}", flush=True)

# 1. Bootstrap base AmphionLive venv + checkpoints if this is a fresh A100 VM
setup_sh = WORK / "scripts/m0_setup_colab.sh"
setup_sh.chmod(0o755)
if not (Path("/content/weights/MiMo-V2.6-Distill-Qwen-9B/config.json").is_file()
        and Path("/content/weights/AmphionLive-1.0-9B-unmerged/lora.safetensors").is_file()
        and Path("/content/weights/nemotron-3.5-asr-streaming-0.6b-extracted/model_weights.ckpt").is_file()
        and Path(PY).is_file()):
    print("[DEPLOY] Fresh VM detected — running m0_setup_colab.sh (~3-4 min)...", flush=True)
    subprocess.run(["bash", str(setup_sh)], check=True)
else:
    print("[DEPLOY] Reusing existing /content/.venv and /content/weights!", flush=True)

# 2. Ensure FastAPI / Uvicorn / WebSockets / python-multipart / edge-tts are installed in /content/.venv
subprocess.run([
    "uv", "pip", "install", "--python", PY,
    "fastapi", "uvicorn[standard]", "websockets", "python-multipart", "edge-tts", "soundfile",
], check=True)

# 3. Verify PA-9B v4.2 G1 checkpoint on Drive & copy to fast local SSD
local_m2 = Path("/content/pa9b_v4_2_live_ckpt")
local_m2.mkdir(parents=True, exist_ok=True)
for fname in ("pa9b_m2_G1_lora.safetensors", "pa9b_m2_G1_heads.pt"):
    src = DRIVE_M2 / fname
    dst = local_m2 / fname
    if not dst.is_file():
        assert src.is_file(), f"Missing {src}! Ensure Google Drive is mounted at /content/drive."
        print(f"[DEPLOY] Copying {src} -> {dst}...", flush=True)
        shutil.copy2(src, dst)

# 4. Install cloudflared binary for zero-signup HTTPS/WSS tunnel
cf_bin = Path("/usr/local/bin/cloudflared")
if not cf_bin.is_file():
    print("[DEPLOY] Downloading cloudflared tunnel binary...", flush=True)
    urllib.request.urlretrieve(
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
        str(cf_bin),
    )
    cf_bin.chmod(0o755)

# 5. Kill any stale live_server / cloudflared on port 8765
subprocess.run(["pkill", "-f", "pa9b/live_server.py"], check=False)
subprocess.run(["pkill", "-f", "cloudflared tunnel"], check=False)
time.sleep(1)

# 6. Start PA-9B v4.2 Live A100 Server in background & wait until /api/health == ready
env = os.environ.copy()
env["PYTHONPATH"] = f"/content/AmphionLive/model_serving:{WORK}/src"
env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
env["OMP_NUM_THREADS"] = "4"
env["MKL_NUM_THREADS"] = "4"

srv_log = Path("/content/pa9b_live_server.log")
srv_f = srv_log.open("wb")
srv_proc = subprocess.Popen(
    [
        PY, "-u", str(WORK / "src/pa9b/live_server.py"),
        "--amphion-root", "/content/AmphionLive",
        "--config", "/content/m0_model.yaml",
        "--checkpoint", "/content/weights/AmphionLive-1.0-9B-unmerged",
        "--m2-dir", str(local_m2),
        "--group", "G1",
        "--host", "0.0.0.0",
        "--port", str(PORT),
    ],
    env=env,
    stdout=srv_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
print(f"[DEPLOY] Started PA-9B live_server pid={srv_proc.pid}, waiting for CUDA Graph capture & readiness...", flush=True)

ready_info = None
for _ in range(180):
    if srv_proc.poll() is not None:
        tail = srv_log.read_text(errors="replace")[-2500:]
        raise RuntimeError(f"live_server exited early (rc={srv_proc.returncode})!\n{tail}")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=2) as r:
            ready_info = json.loads(r.read().decode("utf-8"))
            break
    except Exception:
        time.sleep(2)

assert ready_info is not None, "Timed out waiting for live_server /api/health!"
print("[DEPLOY] A100 Server READY:", json.dumps(ready_info, ensure_ascii=False), flush=True)

# 7. Launch Cloudflare Quick Tunnel (HTTPS + WSS -> localhost:8765)
cf_log = Path("/content/cloudflared.log")
cf_f = cf_log.open("wb")
cf_proc = subprocess.Popen(
    [str(cf_bin), "tunnel", "--url", f"http://127.0.0.1:{PORT}", "--no-autoupdate"],
    stdout=cf_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
tunnel_url = ""
for _ in range(45):
    txt = cf_log.read_text(errors="replace") if cf_log.is_file() else ""
    m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", txt)
    if m:
        tunnel_url = m.group(0)
        break
    time.sleep(1)

assert tunnel_url, f"Failed to obtain cloudflared tunnel URL! Log:\n{cf_log.read_text(errors='replace')[-1500:]}"

# Also save tunnel URL to Drive for effortless auto-discovery!
out_url = Path("/content/drive/MyDrive/pa9b/live_tunnel_url.json")
out_url.write_text(json.dumps({
    "tunnel_url": tunnel_url,
    "started_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    "server_pid": srv_proc.pid,
    "tunnel_pid": cf_proc.pid,
    "health": ready_info,
}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

print("\n" + "=" * 68, flush=True)
print(f"PA9B_LIVE_TUNNEL_URL={tunnel_url}", flush=True)
print("=" * 68 + "\n", flush=True)
'''

out = ROOT / "scripts/pa9b_live_server_colab.py"
out.write_text(TEMPLATE.replace("__ENCODED_DATA__", encoded), encoding="utf-8")
print(f"Wrote {out} ({out.stat().st_size} bytes)")
