#!/usr/bin/env python3
"""PA-9B v3 Multi-Engine TTS + Real-Voice Cloning + Causal Acoustic Augmentation Pipeline.

Synthesizes training/dev/cal audio using Engine Pool A (100% disjoint from M4's gTTS & M4 voices):
  1. `edge_prosody`: Diverse Mainland/TW/HK/Shaanxi/US/UK/AU/IN voices with rate (-20%..+24%), pitch, pause shift + exact WordBoundary.
  2. `kokoro`:       Kokoro-82M neural StyleTTS2/ISTFTNet vocoder (ZH+EN, 20 voices, speed 0.78..1.32) via isolated `/content/.tts_venv`.
  3. `f5tts`:        F5-TTS Zero-Shot Real-Voice Cloning from real human reference clips (ZH+EN) via isolated `/content/.tts_venv`.

Applies STRICTLY CAUSAL acoustic stress on `acoustic_aug=True` families (45% of train):
  - 6..22 dB colored pink/office noise (scaled from prefix RMS only -> 0 future leak!)
  - Multi-tap causal room reverb + simulated imperfect AEC residual echo (35..220ms)
  - Optional causal far-field high-pass/low-pass coloration + gain shift
  -> Guarantees byte-identical shared-prefix PCM across all 4 counterfactual branches of every family!

Then runs frozen Nemotron-3.5-ASR-Streaming-0.6B at att_context_size=[56, 0] (80ms strictly causal).
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import soundfile as sf
import torch

torch.set_num_threads(4)

SAMPLE_RATE = 16000
FRAME_SAMPLES = 1280  # 80ms @ 16kHz

# Action trigger cue substrings for exact WordBoundary alignment (supports indirect pragmatics too!)
ACTION_CUES = {
    "HOLD": [
        "琢磨", "缓一缓", "拿不准", "冻着", "压一压", "挂起", "搁一搁", "摁着", "先别",
        "second thoughts", "pause", "wait on", "ice", "hold off", "stall", "hold",
    ],
    "CANCEL": [
        "作废", "不要了", "撤掉", "取消", "掐掉", "删掉", "退掉", "不搞了",
        "forget", "never mind", "scratch", "kill", "call it off", "drop", "cancel",
    ],
    "SUPERSEDE": [
        "应该是", "改成", "换成", "其实是", "换到", "update",
        "should be", "change it", "revise", "make that", "switch",
    ],
    "COMMIT": [
        "确认", "直接办", "提交", "执行",
        "confirm", "approve", "proceed", "confirmed",
    ],
    "YIELD": [
        "喘口气", "别念了", "安静", "别出声", "闭嘴", "静音", "停一下说话",
        "pause your voice", "quiet", "stop talking", "hold your speech", "stop reading", "pause speaking",
    ],
}


def _utt_key(engine: str, voice: str, rate: str, pitch: str, text: str) -> str:
    h = hashlib.sha1(f"{engine}|{voice}|{rate}|{pitch}|{text}".encode("utf-8")).hexdigest()[:16]
    return f"{engine}_{voice}_{h}"


def _rate_to_speed(rate: str) -> float:
    try:
        pct = int(rate.replace("%", "").replace("+", ""))
        return max(0.75, min(1.32, 1.0 + pct / 100.0))
    except Exception:
        return 1.0


def _causal_acoustic_stress(
    prefix_wav: np.ndarray,
    full_wav: np.ndarray,
    fam_seed: int,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Strictly causal noise + room reverb + AEC residual echo + mic EQ.

    Computes ALL scaling factors from `prefix_wav` and deterministic `fam_seed` ONLY,
    so the first `len(prefix_wav)` samples of the output are BIT-IDENTICAL across all
    counterfactual branches sharing `prefix_wav`!
    """
    rng = np.random.default_rng(fam_seed)
    snr_db = float(rng.uniform(7.0, 21.0))
    gain = float(rng.uniform(0.65, 1.35))
    taps = [
        (int(rng.integers(32, 65)), float(rng.uniform(0.08, 0.18))),
        (int(rng.integers(85, 145)), float(rng.uniform(0.04, 0.11))),
        (int(rng.integers(160, 235)), float(rng.uniform(0.02, 0.06))),
    ]
    use_hp = bool(rng.random() < 0.25)

    n = len(full_wav)
    # 1. Causal pink-ish / office noise (prefix draws identical regardless of suffix length!)
    white = rng.standard_normal(n + 8).astype(np.float32)
    # Prefix-causal moving average (y[i] depends ONLY on white[i .. i+7] -> shift so y[i] uses white[i-7..i])
    pink = np.convolve(np.pad(white[:n], (7, 0)), np.ones(8, dtype=np.float32) / 8.0, mode="valid")[:n]
    sig_pow = float(np.mean(prefix_wav[: min(len(prefix_wav), sr * 4)] ** 2)) + 1e-8
    noi_pow = float(np.mean(pink[: min(len(prefix_wav), sr * 4)] ** 2)) + 1e-8
    scale = math.sqrt(sig_pow / (noi_pow * (10.0 ** (snr_db / 10.0))))

    out = full_wav.astype(np.float32) + scale * pink
    # 2. Causal multi-tap room reverb + simulated imperfect AEC echo
    for delay_ms, g in taps:
        d = int(sr * delay_ms / 1000)
        if 0 < d < n:
            out[d:] += g * full_wav[:-d]
    # 3. Optional causal 1st-order high-pass (far-field / telephone mic coloration)
    if use_hp and n > 2:
        hp = np.empty_like(out)
        hp[0] = out[0]
        hp[1:] = out[1:] - 0.85 * out[:-1]
        out = 0.7 * hp + 0.3 * out
    return np.clip(out * gain, -0.99, 0.99).astype(np.float32)


async def _synth_edge_batch(jobs: list[tuple[str, str, str, str, str]], utt_dir: Path, concurrency: int = 12) -> dict[str, dict]:
    import edge_tts

    sem = asyncio.Semaphore(concurrency)
    metas: dict[str, dict] = {}
    done = 0
    t0 = time.perf_counter()

    async def one(key: str, voice: str, rate: str, pitch: str, text: str):
        nonlocal done
        wav_p = utt_dir / f"{key}.wav"
        meta_p = utt_dir / f"{key}.json"
        if wav_p.is_file() and meta_p.is_file():
            metas[key] = json.loads(meta_p.read_text(encoding="utf-8"))
            done += 1
            return
        fb_voice = "en-US-AriaNeural" if voice.startswith("en-") else "zh-CN-XiaoxiaoNeural"
        async with sem:
            for attempt in range(4):
                v_try = voice if attempt < 2 else fb_voice
                r_try = rate if attempt < 3 else "+0%"
                p_try = pitch if attempt < 3 else "+0Hz"
                mp3_p = utt_dir / f"{key}.mp3"
                try:
                    comm = edge_tts.Communicate(text, v_try, rate=r_try, pitch=p_try, boundary="WordBoundary")
                    wbs = []
                    with mp3_p.open("wb") as f:
                        async for ch in comm.stream():
                            if ch["type"] == "audio":
                                f.write(ch["data"])
                            elif ch["type"] == "WordBoundary":
                                wbs.append({
                                    "text": ch.get("text", ""),
                                    "offset_ms": ch.get("offset", 0) / 10000.0,
                                    "dur_ms": ch.get("duration", 0) / 10000.0,
                                })
                    subprocess.run(
                        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3_p), "-ar", str(SAMPLE_RATE), "-ac", "1", str(wav_p)],
                        check=True,
                    )
                    mp3_p.unlink(missing_ok=True)
                    wav, _ = sf.read(wav_p, dtype="float32")
                    m = {"wav_path": str(wav_p), "num_samples": len(wav), "word_boundaries": wbs, "actual_engine": "edge_prosody"}
                    meta_p.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
                    metas[key] = m
                    done += 1
                    if done % 200 == 0 or done == len(jobs):
                        print(f"[AUDIO-v3/edge] {done}/{len(jobs)} done ({time.perf_counter()-t0:.1f}s)", flush=True)
                    return
                except Exception:
                    mp3_p.unlink(missing_ok=True)
                    await asyncio.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"edge_tts failed for {key} ({voice}): {text[:40]}")

    await asyncio.gather(*(one(*j) for j in jobs))
    return metas


def _run_external_tts_worker(
    tts_python: str,
    worker_mode: str,
    jobs: list[tuple[str, str, str, str, str]],
    utt_dir: Path,
) -> tuple[dict[str, dict], list[tuple[str, str, str, str, str]]]:
    """Run Kokoro-82M or F5-TTS batch inside isolated `/content/.tts_venv` without touching `/content/.venv`.

    Returns (succeeded_metas, failed_jobs_for_fallback).
    """
    if not jobs:
        return {}, []
    if not tts_python or not Path(tts_python).is_file():
        print(f"[AUDIO-v3/{worker_mode}] Isolated TTS python not found ({tts_python}); deferring {len(jobs)} jobs to fallback.", flush=True)
        return {}, jobs

    pending = []
    metas: dict[str, dict] = {}
    for j in jobs:
        key = j[0]
        wav_p = utt_dir / f"{key}.wav"
        meta_p = utt_dir / f"{key}.json"
        if wav_p.is_file() and meta_p.is_file():
            metas[key] = json.loads(meta_p.read_text(encoding="utf-8"))
        else:
            pending.append({"key": j[0], "voice": j[1], "speed": _rate_to_speed(j[2]), "text": j[4]})
    if not pending:
        print(f"[AUDIO-v3/{worker_mode}] All {len(jobs)} utterances cached!", flush=True)
        return metas, []

    job_file = utt_dir / f"_jobs_{worker_mode}.json"
    job_file.write_text(json.dumps(pending, ensure_ascii=False), encoding="utf-8")

    if worker_mode == "kokoro":
        worker_code = r"""
import json, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from kokoro import KPipeline

jobs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
utt_dir = Path(sys.argv[2])
pipes = {}
def get_pipe(code):
    if code not in pipes:
        pipes[code] = KPipeline(lang_code=code, repo_id="hexgrad/Kokoro-82M")
    return pipes[code]

t0 = time.perf_counter()
ok = 0
for i, j in enumerate(jobs, 1):
    try:
        v = j["voice"]
        lcode = "z" if v.startswith("z") else ("b" if v.startswith("b") else "a")
        pipe = get_pipe(lcode)
        chunks = [audio for _, _, audio in pipe(j["text"], voice=v, speed=float(j["speed"]))]
        if not chunks:
            continue
        wav24 = np.concatenate([np.asarray(c, dtype=np.float32) for c in chunks])
        wav16 = resample_poly(wav24, 2, 3).astype(np.float32)
        wav_p = utt_dir / f"{j['key']}.wav"
        sf.write(wav_p, np.clip(wav16, -0.99, 0.99), 16000)
        m = {"wav_path": str(wav_p), "num_samples": int(len(wav16)), "word_boundaries": [], "actual_engine": "kokoro"}
        (utt_dir / f"{j['key']}.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
        ok += 1
        if ok % 150 == 0 or i == len(jobs):
            print(f"[KOKORO] {ok}/{len(jobs)} synthesized ({time.perf_counter()-t0:.1f}s)", flush=True)
    except Exception as e:
        if i <= 3:
            print(f"[KOKORO-WARN] {j['key']}: {e}", flush=True)
"""
    else:  # f5tts real-voice cloning!
        worker_code = r"""
import json, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from f5_tts.api import F5TTS
import f5_tts

jobs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
utt_dir = Path(sys.argv[2])
pkg_dir = Path(f5_tts.__file__).resolve().parent
ref_candidates = sorted(pkg_dir.rglob("*.wav"))
zh_refs = [p for p in ref_candidates if "zh" in p.name.lower()] or ref_candidates
en_refs = [p for p in ref_candidates if "en" in p.name.lower()] or ref_candidates
if not ref_candidates:
    raise RuntimeError("No bundled F5-TTS real human reference wavs found")

api = F5TTS()
ref_text_cache = {}
def get_ref(voice):
    is_en = "_en_" in voice
    pool = en_refs if is_en else zh_refs
    idx = int(voice.rsplit("_", 1)[-1]) % len(pool)
    rp = pool[idx]
    if str(rp) not in ref_text_cache:
        ref_text_cache[str(rp)] = api.transcribe(str(rp))
    return str(rp), ref_text_cache[str(rp)]

t0 = time.perf_counter()
ok = 0
for i, j in enumerate(jobs, 1):
    try:
        ref_p, ref_txt = get_ref(j["voice"])
        wav, sr, _ = api.infer(ref_file=ref_p, ref_text=ref_txt, gen_text=j["text"], speed=float(j["speed"]))
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != 16000:
            g = np.gcd(int(sr), 16000)
            wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
        wav_p = utt_dir / f"{j['key']}.wav"
        sf.write(wav_p, np.clip(wav, -0.99, 0.99), 16000)
        m = {"wav_path": str(wav_p), "num_samples": int(len(wav)), "word_boundaries": [], "actual_engine": "f5tts_real_clone"}
        (utt_dir / f"{j['key']}.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
        ok += 1
        if ok % 100 == 0 or i == len(jobs):
            print(f"[F5TTS] {ok}/{len(jobs)} cloned ({time.perf_counter()-t0:.1f}s)", flush=True)
    except Exception as e:
        if i <= 3:
            print(f"[F5TTS-WARN] {j['key']}: {e}", flush=True)
"""

    tts_env = {**os.environ, "MPLBACKEND": "Agg"}
    res = subprocess.run([tts_python, "-c", worker_code, str(job_file), str(utt_dir)], env=tts_env, check=False)
    if res.returncode != 0:
        print(f"[AUDIO-v3/{worker_mode}] Worker exited rc={res.returncode}; collecting partial outputs + fallback.", flush=True)

    failed = []
    for j in jobs:
        key = j[0]
        if key in metas:
            continue
        meta_p = utt_dir / f"{key}.json"
        if meta_p.is_file():
            metas[key] = json.loads(meta_p.read_text(encoding="utf-8"))
        else:
            failed.append(j)
    print(f"[AUDIO-v3/{worker_mode}] Ready={len(metas)}/{len(jobs)}, fallback_needed={len(failed)}", flush=True)
    return metas, failed


def _find_evidence_frame(ep: dict, suf_meta: dict, suf_start_s: float) -> tuple[int, bool]:
    """Compute exact action-specific evidence frame from WordBoundary or proportional char-cue offset."""
    sup = ep["supervision"]
    act = sup["action"]
    yld = int(sup.get("yield_during_speech", 0))
    suf_dur_s = max(0.24, suf_meta["num_samples"] / float(SAMPLE_RATE))
    suf_text = ep["suffix_text"]
    wbs = suf_meta.get("word_boundaries") or []

    if act == "WAIT" and yld == 0:
        return int(round((suf_start_s + suf_dur_s * 0.50) * SAMPLE_RATE / FRAME_SAMPLES)), False

    cue_key = "YIELD" if (act == "WAIT" and yld == 1) else act
    cues = ACTION_CUES.get(cue_key, [])
    low_suf = suf_text.lower()

    # 1. Exact WordBoundary match (edge_prosody)
    if wbs and cues:
        for cue in cues:
            c_low = cue.lower()
            pos = low_suf.find(c_low)
            if pos >= 0:
                # Match cumulative character offset in WordBoundary stream
                acc = ""
                for wb in wbs:
                    acc += wb["text"].lower()
                    if len(acc) >= max(1, pos + len(c_low) // 2):
                        end_s = (wb["offset_ms"] + wb["dur_ms"]) / 1000.0
                        return int(round((suf_start_s + end_s) * SAMPLE_RATE / FRAME_SAMPLES)), True

    # 2. Proportional char-offset cue match (Kokoro / F5-TTS / non-WB fallback)
    if cues and len(low_suf) > 0:
        for cue in cues:
            pos = low_suf.find(cue.lower())
            if pos >= 0:
                ratio = min(0.88, max(0.22, (pos + len(cue)) / float(len(low_suf))))
                return int(round((suf_start_s + suf_dur_s * ratio) * SAMPLE_RATE / FRAME_SAMPLES)), False

    # 3. Clean 65% suffix fallback
    return int(round((suf_start_s + suf_dur_s * 0.65) * SAMPLE_RATE / FRAME_SAMPLES)), False


def synthesize_v3_audio(
    manifest_dir: Path,
    cache_dir: Path,
    tts_python: str = "/content/.tts_venv/bin/python",
    concurrency: int = 12,
) -> dict:
    utt_dir = cache_dir / "utterances"
    ep_wav_dir = cache_dir / "episodes"
    utt_dir.mkdir(parents=True, exist_ok=True)
    ep_wav_dir.mkdir(parents=True, exist_ok=True)

    splits_eps: dict[str, list[dict]] = {}
    by_engine_jobs: dict[str, dict[str, tuple[str, str, str, str, str]]] = {"edge_prosody": {}, "kokoro": {}, "f5tts": {}}

    for sp in ("train", "dev", "cal"):
        p = manifest_dir / f"{sp}.jsonl"
        if not p.is_file():
            continue
        eps = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        splits_eps[sp] = eps
        for e in eps:
            eng = e["tts_engine"]
            for txt in (e["prefix_text"], e["suffix_text"]):
                k = _utt_key(eng, e["voice"], e["rate"], e["pitch"], txt)
                by_engine_jobs.setdefault(eng, {})[k] = (k, e["voice"], e["rate"], e["pitch"], txt)

    all_metas: dict[str, dict] = {}
    fallback_to_edge: list[tuple[str, str, str, str, str]] = []

    # 1. Kokoro-82M (fast GPU neural TTS in isolated venv)
    k_metas, k_fail = _run_external_tts_worker(tts_python, "kokoro", list(by_engine_jobs["kokoro"].values()), utt_dir)
    all_metas.update(k_metas)

    # 2. F5-TTS Zero-Shot Real-Voice Cloning (isolated venv)
    f_metas, f_fail = _run_external_tts_worker(tts_python, "f5tts", list(by_engine_jobs["f5tts"].values()), utt_dir)
    all_metas.update(f_metas)

    # Map any unavailable Kokoro/F5 jobs cleanly to train-safe Edge-TTS voices (NEVER M4 voices!)
    safe_zh = ["zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural", "zh-TW-HsiaoChenNeural", "zh-CN-shaanxi-XiaoniNeural"]
    safe_en = ["en-US-AriaNeural", "en-US-GuyNeural", "en-AU-NatashaNeural", "en-IN-PrabhatNeural"]
    for j in (k_fail + f_fail):
        key, v, rate, pitch, txt = j
        is_en = v.startswith(("a", "b", "en-")) or ("_en_" in v)
        idx = int(hashlib.md5(key.encode()).hexdigest()[:6], 16)
        fb_v = (safe_en if is_en else safe_zh)[idx % 4]
        fallback_to_edge.append((key, fb_v, rate, pitch, txt))

    # 3. Edge-TTS Prosody/Accent batch (+ any fallbacks)
    edge_jobs = list(by_engine_jobs["edge_prosody"].values()) + fallback_to_edge
    print(f"[AUDIO-v3] Synthesizing {len(edge_jobs)} edge_prosody utterances (incl. {len(fallback_to_edge)} fallbacks)...", flush=True)
    e_metas = asyncio.run(_synth_edge_batch(edge_jobs, utt_dir, concurrency=concurrency))
    all_metas.update(e_metas)

    # Assemble episode waveforms with strictly causal shared-prefix acoustic augmentation
    engine_counts: dict[str, int] = {}
    wb_hits, wb_total = 0, 0
    for sp, eps in splits_eps.items():
        ready_eps = []
        fam_prefix_hashes: dict[str, str] = {}
        for e in eps:
            pk = _utt_key(e["tts_engine"], e["voice"], e["rate"], e["pitch"], e["prefix_text"])
            sk = _utt_key(e["tts_engine"], e["voice"], e["rate"], e["pitch"], e["suffix_text"])
            pm, sm = all_metas[pk], all_metas[sk]
            pw, _ = sf.read(pm["wav_path"], dtype="float32")
            sw, _ = sf.read(sm["wav_path"], dtype="float32")
            pause = np.zeros(int(SAMPLE_RATE * float(e.get("pause_s", 0.36))), dtype=np.float32)
            full = np.concatenate([pw, pause, sw]).astype(np.float32)

            if e.get("acoustic_aug"):
                fam_seed = int(hashlib.md5(e["family_id"].encode("utf-8")).hexdigest()[:8], 16)
                full = _causal_acoustic_stress(pw, full, fam_seed=fam_seed)

            # Verify bit-identical shared prefix across all 4 counterfactual branches!
            p_hash = hashlib.md5(full[: len(pw)].tobytes()).hexdigest()
            prev_h = fam_prefix_hashes.setdefault(e["family_id"], p_hash)
            if prev_h != p_hash:
                raise AssertionError(f"Non-causal prefix mismatch inside family {e['family_id']}!")

            ep_wav = ep_wav_dir / f"{e['episode_id']}.wav"
            sf.write(ep_wav, full, SAMPLE_RATE)

            suf_start_s = (len(pw) + len(pause)) / float(SAMPLE_RATE)
            suf_start_f = int(round((len(pw) + len(pause)) / float(FRAME_SAMPLES)))
            ev_f, wb_ok = _find_evidence_frame(e, sm, suf_start_s)
            if e["supervision"]["action"] != "WAIT" or e["supervision"]["yield_during_speech"] == 1:
                wb_total += 1
                wb_hits += int(wb_ok)

            act_eng = sm.get("actual_engine", e["tts_engine"])
            engine_counts[act_eng] = engine_counts.get(act_eng, 0) + 1
            e["actual_tts_engine"] = act_eng
            e["wav_path"] = str(ep_wav)
            e["suffix_start_frame"] = suf_start_f
            e["evidence_frame"] = max(suf_start_f + 2, ev_f)
            e["num_samples"] = len(full)
            ready_eps.append(e)

        (manifest_dir / f"{sp}_wavs.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in ready_eps) + "\n", encoding="utf-8"
        )

    summary = {"actual_engine_counts": engine_counts, "wordboundary_exact_hits": f"{wb_hits}/{wb_total}"}
    print(f"[AUDIO-v3] Verified bit-identical shared-prefix PCM (incl. noisy/reverb families)! {summary}", flush=True)
    return summary


@torch.no_grad()
def extract_v3_80ms_features(
    manifest_dir: Path,
    feat_dir: Path,
    amphion_root: Path,
    encoder_path: str,
):
    sys.path.insert(0, str(amphion_root / "model_serving"))
    from amphionlive1.encoder import NemotronStreamingEncoder

    feat_dir.mkdir(parents=True, exist_ok=True)
    free_gib = torch.cuda.mem_get_info()[0] / 2**30
    print(f"[FEAT-v3] Free VRAM before Nemotron 0.6B: {free_gib:.2f} GiB", flush=True)
    device = torch.device("cuda")
    enc = NemotronStreamingEncoder(encoder_path, att_context_size=[56, 0]).to(device).eval()

    t0 = time.perf_counter()
    total = 0
    max_drift = 0.0
    for sp in ("train", "dev", "cal"):
        in_p = manifest_dir / f"{sp}_wavs.jsonl"
        if not in_p.is_file():
            continue
        eps = [json.loads(l) for l in in_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        fam_ref: dict[str, tuple[int, torch.Tensor]] = {}
        out_eps = []
        for e in eps:
            fp = feat_dir / f"{e['episode_id']}.pt"
            if not fp.is_file():
                wav, _ = sf.read(e["wav_path"], dtype="float32")
                t_wav = torch.from_numpy(wav).to(device)[None]
                t_len = torch.tensor([len(wav)], dtype=torch.long, device=device)
                feats, flen = enc(t_wav, t_len)
                f_cpu = feats[0, : int(flen[0].item())].to(torch.float16).cpu()
                torch.save(f_cpu, fp)
            else:
                f_cpu = torch.load(fp, map_location="cpu")

            # Causality spot-check on shared prefix (excluding last 2 boundary frames for STFT window edge)
            chk = max(0, int(e["suffix_start_frame"]) - 4)
            if chk >= 6:
                fid = e["family_id"]
                if fid not in fam_ref:
                    fam_ref[fid] = (chk, f_cpu[:chk].float())
                else:
                    c0, ref_f = fam_ref[fid]
                    m = min(chk, c0)
                    d = float((f_cpu[:m].float() - ref_f[:m]).abs().max().item())
                    if d > max_drift:
                        max_drift = d

            e["feat_path"] = str(fp)
            e["num_frames"] = int(f_cpu.shape[0])
            e["evidence_frame"] = min(e["num_frames"] - 1, int(e["evidence_frame"]))
            out_eps.append(e)
            total += 1
            if total % 500 == 0:
                print(f"[FEAT-v3]   {total} episodes encoded ({time.perf_counter()-t0:.1f}s)", flush=True)

        (manifest_dir / f"{sp}_ready.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in out_eps) + "\n", encoding="utf-8"
        )

    print(f"[FEAT-v3] Encoded {total} episodes in {time.perf_counter()-t0:.1f}s | max_shared_prefix_drift={max_drift:.5f}", flush=True)
    del enc
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--feat-dir", required=True)
    ap.add_argument("--amphion-root", default="/content/AmphionLive")
    ap.add_argument("--encoder-path", default="/content/weights/nemotron-3.5-asr-streaming-0.6b-extracted")
    ap.add_argument("--tts-python", default="/content/.tts_venv/bin/python")
    ap.add_argument("--concurrency", type=int, default=12)
    args = ap.parse_args()

    synthesize_v3_audio(Path(args.manifest_dir), Path(args.cache_dir), tts_python=args.tts_python, concurrency=args.concurrency)
    extract_v3_80ms_features(Path(args.manifest_dir), Path(args.feat_dir), Path(args.amphion_root), args.encoder_path)
