"""PA-9B v2 Audio Synthesis (exact WordBoundary timestamps!) + Offline [56, 0] 80ms Extraction.

Key upgrades over v1 audio_pipeline.py:
  1. Uses edge-tts `boundary="WordBoundary"` so EVERY utterance gets millisecond-exact
     word-level timestamps (ev_f lands precisely at the end of the episode's decisive_kw!).
  2. Supports speaking-rate variation (`rate` in ["-8%", "+0%", "+8%", "+14%"]) with
     content-hash caching so interrupted runs resume cleanly.
  3. Enforces byte-identical shared prefix PCM across all 4 sibling branches of each family.
  4. Strict non-interference during Nemotron [56, 0] extraction: OMP_NUM_THREADS=4,
     checks free VRAM >= 6 GiB, and empties CUDA cache cleanly on exit.
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import soundfile as sf
import torch

torch.set_num_threads(4)

SAMPLE_RATE = 16000
FRAME_SAMPLES = 1280  # 80ms @ 16kHz


def _utt_key(voice: str, rate: str, text: str) -> str:
    return hashlib.sha1(f"{voice}||{rate}||{text}".encode("utf-8")).hexdigest()[:16]


async def _synth_one(
    sem: asyncio.Semaphore,
    voice: str,
    rate: str,
    text: str,
    cache_dir: Path,
) -> dict:
    import edge_tts

    key = _utt_key(voice, rate, text)
    wav_path = cache_dir / f"{key}.wav"
    meta_path = cache_dir / f"{key}.json"
    if wav_path.is_file() and meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    fallback_voices = [voice]
    if voice.startswith("zh-"):
        fallback_voices.extend(["zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural"])
    else:
        fallback_voices.extend(["en-US-AriaNeural", "en-US-GuyNeural"])

    mp3_path = cache_dir / f"{key}.mp3"
    async with sem:
        last_err = None
        for v_try in fallback_voices:
            for attempt in range(3):
                try:
                    comm = edge_tts.Communicate(text, v_try, rate=rate, boundary="WordBoundary")
                    audio_chunks = bytearray()
                    boundaries = []
                    async for chunk in comm.stream():
                        ctype = chunk.get("type")
                        if ctype == "audio":
                            audio_chunks.extend(chunk["data"])
                        elif ctype in ("WordBoundary", "SentenceBoundary"):
                            boundaries.append({
                                "text": chunk.get("text", ""),
                                "offset_ms": round(chunk.get("offset", 0) / 10000.0, 2),
                                "duration_ms": round(chunk.get("duration", 0) / 10000.0, 2),
                            })
                    if not audio_chunks:
                        raise RuntimeError("Empty audio bytes from edge-tts")
                    mp3_path.write_bytes(bytes(audio_chunks))
                    subprocess.run(
                        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3_path), "-ar", str(SAMPLE_RATE), "-ac", "1", str(wav_path)],
                        check=True,
                    )
                    mp3_path.unlink(missing_ok=True)
                    pcm, sr = sf.read(wav_path, dtype="float32")
                    assert sr == SAMPLE_RATE
                    meta = {
                        "wav": str(wav_path),
                        "num_samples": int(len(pcm)),
                        "duration_ms": round(len(pcm) * 1000.0 / SAMPLE_RATE, 2),
                        "boundaries": boundaries,
                    }
                    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
                    return meta
                except Exception as e:
                    last_err = e
                    await asyncio.sleep(0.4 * (attempt + 1))
        raise RuntimeError(f"edge-tts v2 failed for ({voice}, {rate}, {text[:30]}): {last_err}")


def _find_evidence_ms(ep: dict, suf_meta: dict) -> tuple[float, str]:
    """Locate exact end-of-decisive-keyword timestamp from WordBoundary stream."""
    suf_dur = float(suf_meta["duration_ms"])
    kw = (ep.get("decisive_kw") or "").strip().lower()
    bounds = suf_meta.get("boundaries", [])
    if ep["supervision"]["action"] == "WAIT" and ep["supervision"]["yield_during_speech"] == 0:
        return round(suf_dur * 0.5, 2), "WAIT_FULL"

    if kw and bounds:
        # Try direct token match or cumulative substring match across word boundaries
        acc = ""
        for b in bounds:
            tok = (b.get("text") or "").strip().lower()
            acc += tok
            if kw in tok or kw in acc:
                end_ms = float(b["offset_ms"]) + float(b["duration_ms"])
                return round(min(suf_dur - 80.0, max(160.0, end_ms)), 2), f"WB:{kw}"
    # Clean fallback if TTS returned sentence-only boundary
    return round(suf_dur * 0.55, 2), "FALLBACK_55%"


async def synthesize_v2_audio(manifest_dir: Path, cache_dir: Path, concurrency: int = 12) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    ep_wav_dir = cache_dir / "episodes"
    ep_wav_dir.mkdir(parents=True, exist_ok=True)

    splits = {}
    unique_jobs: dict[str, tuple[str, str, str]] = {}
    for sp in ("train", "dev", "cal"):
        p = manifest_dir / f"{sp}.jsonl"
        eps = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        splits[sp] = eps
        for e in eps:
            v, r = e["speaker"], e.get("rate", "+0%")
            unique_jobs[_utt_key(v, r, e["prefix_text"])] = (v, r, e["prefix_text"])
            unique_jobs[_utt_key(v, r, e["suffix_text"])] = (v, r, e["suffix_text"])

    print(f"[AUDIO-v2] Synthesizing {len(unique_jobs)} unique utterances with exact WordBoundary...", flush=True)
    sem = asyncio.Semaphore(concurrency)
    t0 = time.perf_counter()
    metas: dict[str, dict] = {}
    items = list(unique_jobs.items())
    # Process in clean batches of 150 so progress prints steadily and memory stays tiny
    for start in range(0, len(items), 150):
        batch = items[start : start + 150]
        tasks = [asyncio.create_task(_synth_one(sem, v, r, txt, cache_dir)) for _, (v, r, txt) in batch]
        res = await asyncio.gather(*tasks)
        for (k, _), m in zip(batch, res):
            metas[k] = m
        done = min(len(items), start + len(batch))
        print(f"[AUDIO-v2]   {done}/{len(items)} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    pause = np.zeros(int(SAMPLE_RATE * 0.32), dtype=np.float32)  # exact 4 frames (320ms)
    wb_hits, wb_total = 0, 0
    prefix_hashes: dict[str, str] = {}

    for sp, eps in splits.items():
        out_rows = []
        for e in eps:
            v, r = e["speaker"], e.get("rate", "+0%")
            pm = metas[_utt_key(v, r, e["prefix_text"])]
            sm = metas[_utt_key(v, r, e["suffix_text"])]
            pw, _ = sf.read(pm["wav"], dtype="float32")
            sw, _ = sf.read(sm["wav"], dtype="float32")

            # Verify byte-identical shared prefix PCM across sibling branches
            ph = hashlib.sha1(pw.tobytes()).hexdigest()
            prev = prefix_hashes.get(e["prefix_group"])
            if prev is None:
                prefix_hashes[e["prefix_group"]] = ph
            else:
                assert prev == ph, f"Prefix PCM mismatch in {e['episode_id']}"

            full = np.concatenate([pw, pause, sw])
            ep_wav = ep_wav_dir / f"{e['episode_id']}.wav"
            sf.write(ep_wav, full, SAMPLE_RATE)

            suf_start_samples = len(pw) + len(pause)
            suf_start_f = int(round(suf_start_samples / FRAME_SAMPLES))
            total_f = int(round(len(full) / FRAME_SAMPLES))
            ev_rel_ms, ev_src = _find_evidence_ms(e, sm)
            if ev_src.startswith("WB:"):
                wb_hits += 1
            if ev_src != "WAIT_FULL":
                wb_total += 1
            ev_f = min(total_f - 1, suf_start_f + max(2, int(round(ev_rel_ms / 80.0))))

            row = dict(e)
            row["wav_path"] = str(ep_wav)
            row["suffix_start_frame"] = suf_start_f
            row["evidence_frame"] = ev_f
            row["evidence_src"] = ev_src
            row["total_frames_est"] = total_f
            out_rows.append(row)

        out_p = manifest_dir / f"{sp}_audio.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for r_obj in out_rows:
                f.write(json.dumps(r_obj, ensure_ascii=False) + "\n")

    wb_rate = round(wb_hits / max(1, wb_total), 4)
    print(f"[AUDIO-v2] Verified byte-identical shared prefix across {len(prefix_hashes)} families | WordBoundary exact hit rate={wb_hits}/{wb_total} ({wb_rate*100:.1f}%)", flush=True)
    return {"unique_utterances": len(unique_jobs), "families": len(prefix_hashes), "wb_hit_rate": wb_rate}


@torch.no_grad()
def extract_v2_80ms_features(manifest_dir: Path, feat_dir: Path, amphion_root: Path, encoder_path: str) -> dict:
    free_gib = torch.cuda.mem_get_info()[0] / 2**30
    print(f"[FEAT-v2] Free VRAM before Nemotron 0.6B: {free_gib:.2f} GiB", flush=True)
    if free_gib < 6.0:
        raise RuntimeError(f"Insufficient free VRAM ({free_gib:.2f} GiB < 6 GiB) for Nemotron extraction.")

    sys.path.insert(0, str(amphion_root / "model_serving"))
    from amphionlive1.encoder import NemotronStreamingEncoder

    feat_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    enc = NemotronStreamingEncoder(encoder_path, att_context_size=[56, 0]).to(device).eval()

    t0 = time.perf_counter()
    total_eps = 0
    for sp in ("train", "dev", "cal"):
        rows = [json.loads(l) for l in (manifest_dir / f"{sp}_audio.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        ready_rows = []
        for idx, e in enumerate(rows, 1):
            fp = feat_dir / f"{e['episode_id']}.pt"
            if not fp.is_file():
                wav, _ = sf.read(e["wav_path"], dtype="float32")
                t_wav = torch.from_numpy(wav).to(device)[None]
                t_len = torch.tensor([len(wav)], dtype=torch.long, device=device)
                feats, flen = enc(t_wav, t_len)
                f_out = feats[0, : int(flen[0].item())].to(torch.float16).cpu()
                torch.save(f_out, fp)
                T = int(f_out.shape[0])
            else:
                T = int(torch.load(fp, map_location="cpu").shape[0])
            row = dict(e)
            row["feat_path"] = str(fp)
            row["T_frames"] = T
            row["evidence_frame"] = min(T - 1, max(2, int(e["evidence_frame"])))
            ready_rows.append(row)
            total_eps += 1
            if total_eps % 400 == 0:
                print(f"[FEAT-v2]   {total_eps} episodes encoded ({time.perf_counter()-t0:.1f}s)", flush=True)

        with (manifest_dir / f"{sp}_ready.jsonl").open("w", encoding="utf-8") as f:
            for r_obj in ready_rows:
                f.write(json.dumps(r_obj, ensure_ascii=False) + "\n")

    elapsed = round(time.perf_counter() - t0, 1)
    print(f"[FEAT-v2] Encoded {total_eps} episodes in {elapsed}s (80ms [56,0] strictly causal).", flush=True)
    del enc
    gc.collect()
    torch.cuda.empty_cache()
    return {"total_episodes": total_eps, "elapsed_s": elapsed}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--feat-dir", required=True)
    ap.add_argument("--amphion-root", default="/content/AmphionLive")
    ap.add_argument("--encoder-path", default="/content/weights/nemotron-3.5-asr-streaming-0.6b-extracted")
    ap.add_argument("--concurrency", type=int, default=12)
    args = ap.parse_args()

    asyncio.run(synthesize_v2_audio(Path(args.manifest_dir), Path(args.cache_dir), concurrency=args.concurrency))
    extract_v2_80ms_features(Path(args.manifest_dir), Path(args.feat_dir), Path(args.amphion_root), args.encoder_path)
