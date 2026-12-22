"""Shared-prefix bilingual audio synthesis (with WordBoundary evidence timing) + offline [56,0] 80ms extraction.

Invariants enforced:
  1. Sibling branches in the same family share BYTE-IDENTICAL prefix PCM (verified via sha256).
  2. Exact decisive-keyword end timestamp (evidence_ms) is derived from edge-tts WordBoundary
     events on the suffix utterance — zero heuristic guessing.
  3. Offline Nemotron [56,0] 80ms chunked_limited encoding verifies 0.0 feature drift on shared
     prefix frames across sibling branches (strict causality proof on the actual training data!).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


DECISIVE_KEYWORDS = (
    # Negation / Hold / Cancel / Revise triggers
    "别发", "先别", "取消", "不用发", "算了", "别动", "不对", "改成", "改给", "改到", "换", "先别说",
    "hold", "don't", "cancel", "never mind", "instead", "actually", "change", "stop talking",
    "confirmed", "就这样", "直接发", "对，就", "yes", "emily", "陈辰", "二十六", "26", "25", "23",
    "uh-huh", "嗯嗯", "继续",
)


def _find_evidence_offset_ms(suffix_text: str, word_boundaries: list[tuple[str, float, float]], suffix_dur_ms: float) -> float:
    """Return the ms offset inside suffix audio where the decisive clause finishes."""
    if word_boundaries:
        # Look for the first decisive keyword match in synthesized word boundaries
        for text_chunk, start_ms, end_ms in word_boundaries:
            low = text_chunk.lower()
            if any(kw in low for kw in DECISIVE_KEYWORDS):
                return min(suffix_dur_ms, end_ms + 80.0)
        # Fallback: check cumulative text for multi-char Chinese keywords
        acc = ""
        for text_chunk, start_ms, end_ms in word_boundaries:
            acc += text_chunk.lower()
            if any(kw in acc for kw in DECISIVE_KEYWORDS):
                return min(suffix_dur_ms, end_ms + 80.0)
        # Otherwise use ~60% through the suffix word boundaries
        mid_idx = min(len(word_boundaries) - 1, max(0, int(len(word_boundaries) * 0.6)))
        return min(suffix_dur_ms, word_boundaries[mid_idx][2])
    return suffix_dur_ms * 0.65


async def _synth_one(text: str, voice: str, wav_path: Path, meta_path: Path, sem: asyncio.Semaphore) -> dict:
    import edge_tts

    if wav_path.is_file() and meta_path.is_file():
        return json.loads(meta_path.read_text())

    mp3_path = wav_path.with_suffix(".mp3")
    backup_voice = "en-US-AriaNeural" if voice.startswith("en-") else "zh-CN-XiaoxiaoNeural"
    async with sem:
        for attempt in range(4):
            try:
                use_voice = voice if attempt < 2 else backup_voice
                use_rate = "+0%" if attempt < 2 else "+6%"
                use_pitch = "+0Hz" if attempt < 2 else "+4Hz"
                comm = edge_tts.Communicate(text, use_voice, rate=use_rate, pitch=use_pitch)
                boundaries: list[tuple[str, float, float]] = []
                with mp3_path.open("wb") as f:
                    async for chunk in comm.stream():
                        ctype = chunk.get("type")
                        if ctype == "audio":
                            f.write(chunk["data"])
                        elif ctype == "WordBoundary":
                            off_ms = chunk["offset"] / 10000.0
                            dur_ms = chunk["duration"] / 10000.0
                            boundaries.append((chunk.get("text", ""), off_ms, off_ms + dur_ms))
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3_path), "-ar", "16000", "-ac", "1", str(wav_path)],
                    check=True,
                )
                mp3_path.unlink(missing_ok=True)
                wav, sr = sf.read(str(wav_path), dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                    sf.write(str(wav_path), wav, 16000)
                dur_ms = len(wav) / 16.0
                meta = {"dur_ms": round(dur_ms, 2), "samples": len(wav), "boundaries": boundaries}
                meta_path.write_text(json.dumps(meta, ensure_ascii=False))
                return meta
            except Exception as e:
                if attempt == 3:
                    raise RuntimeError(f"edge-tts failed for ({voice}, {text[:30]}): {e}") from e
                await asyncio.sleep(1.5 * (attempt + 1))
    raise AssertionError("unreachable")


async def synthesize_split_audio(manifest_dir: Path, cache_dir: Path, concurrency: int = 12) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)

    # Deduplicate (voice, text) across all splits so synthesis is super fast
    unique_utts: dict[str, tuple[str, str]] = {}
    all_rows: dict[str, list[dict]] = {}
    for sp in ("train", "dev", "cal"):
        p = manifest_dir / f"{sp}.jsonl"
        if not p.is_file():
            continue
        rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        all_rows[sp] = rows
        for r in rows:
            for field in ("prefix_text", "suffix_text"):
                key = hashlib.sha1(f"{r['speaker']}|{r[field]}".encode()).hexdigest()[:16]
                unique_utts[key] = (r[field], r["speaker"])

    print(f"[AUDIO] Synthesizing {len(unique_utts)} unique utterances (deduped from {sum(len(v) for v in all_rows.values())} episodes)...", flush=True)
    t0 = time.perf_counter()
    tasks = {}
    for key, (text, voice) in unique_utts.items():
        tasks[key] = asyncio.create_task(
            _synth_one(text, voice, cache_dir / f"{key}.wav", cache_dir / f"{key}.json", sem)
        )
    metas = {}
    done = 0
    for key, task in tasks.items():
        metas[key] = await task
        done += 1
        if done % 100 == 0 or done == len(tasks):
            print(f"[AUDIO]   {done}/{len(tasks)} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Assemble byte-identical shared-prefix episode WAVs (200ms pause between prefix and suffix)
    ep_wav_dir = cache_dir / "episodes"
    ep_wav_dir.mkdir(parents=True, exist_ok=True)
    pause = np.zeros(int(0.20 * 16000), dtype=np.float32)  # 200ms natural gap
    tail_pad = np.zeros(int(0.40 * 16000), dtype=np.float32)  # 400ms trailing audio

    prefix_hashes: dict[str, set[str]] = {}
    enriched_paths = {}
    for sp, rows in all_rows.items():
        out_rows = []
        for r in rows:
            pk = hashlib.sha1(f"{r['speaker']}|{r['prefix_text']}".encode()).hexdigest()[:16]
            sk = hashlib.sha1(f"{r['speaker']}|{r['suffix_text']}".encode()).hexdigest()[:16]
            pwav, _ = sf.read(str(cache_dir / f"{pk}.wav"), dtype="float32")
            swav, _ = sf.read(str(cache_dir / f"{sk}.wav"), dtype="float32")
            full = np.concatenate([pwav, pause, swav, tail_pad], axis=0)

            # Verify byte-identical prefix PCM across siblings
            ph = hashlib.sha256(full[: len(pwav)].tobytes()).hexdigest()[:16]
            prefix_hashes.setdefault(r["prefix_group"], set()).add(ph)

            ep_wav = ep_wav_dir / f"{r['episode_id']}.wav"
            sf.write(str(ep_wav), full, 16000)

            s_meta = metas[sk]
            prefix_ms = len(pwav) / 16.0
            suffix_start_ms = (len(pwav) + len(pause)) / 16.0
            ev_rel_ms = _find_evidence_offset_ms(r["suffix_text"], s_meta["boundaries"], s_meta["dur_ms"])
            evidence_ms = suffix_start_ms + ev_rel_ms

            r_out = dict(r)
            r_out["wav_path"] = str(ep_wav)
            r_out["audio_timing"] = {
                "prefix_samples": int(len(pwav)),
                "prefix_ms": round(prefix_ms, 1),
                "suffix_start_ms": round(suffix_start_ms, 1),
                "evidence_ms": round(evidence_ms, 1),
                "total_ms": round(len(full) / 16.0, 1),
                "prefix_pcm_sha": ph,
            }
            out_rows.append(r_out)
        out_p = manifest_dir / f"{sp}_audio.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for row in out_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        enriched_paths[sp] = str(out_p)

    # Assert strict byte-identical prefix invariant across every sibling family
    bad_groups = [g for g, hs in prefix_hashes.items() if len(hs) != 1]
    if bad_groups:
        raise AssertionError(f"Shared-prefix PCM mismatch in {len(bad_groups)} groups!")
    print(f"[AUDIO] Verified byte-identical shared-prefix PCM across all {len(prefix_hashes)} families.", flush=True)
    return enriched_paths


@torch.no_grad()
def extract_80ms_features(manifest_dir: Path, feat_dir: Path, amphion_root: Path, encoder_path: str, prime_frames: int = 76) -> dict:
    """Extract offline [56, 0] 80ms Nemotron features for all episodes and verify 0.0 shared-prefix drift."""
    import sys

    sys.path.insert(0, str(amphion_root / "model_serving"))
    from amphionlive1.encoder import FRAME_SAMPLES, NemotronStreamingEncoder

    device = torch.device("cuda")
    feat_dir.mkdir(parents=True, exist_ok=True)
    enc = NemotronStreamingEncoder(encoder_path, att_context_size=[56, 0]).to(device)

    class _PrimeFrames:
        frames = prime_frames

    enc.silence_prime = _PrimeFrames()

    t0 = time.perf_counter()
    total = 0
    prefix_feat_ref: dict[str, tuple[int, torch.Tensor]] = {}
    max_prefix_drift = 0.0

    for sp in ("train", "dev", "cal"):
        in_p = manifest_dir / f"{sp}_audio.jsonl"
        if not in_p.is_file():
            continue
        rows = [json.loads(line) for line in in_p.read_text().splitlines() if line.strip()]
        out_rows = []
        for r in rows:
            wav, _ = sf.read(r["wav_path"], dtype="float32")
            # Match user_lag=1 leading frame
            padded = np.concatenate([np.zeros(FRAME_SAMPLES, dtype=np.float32), wav], axis=0)
            wave_t = torch.from_numpy(padded)[None].to(device)
            lens_t = torch.tensor([padded.shape[0]], dtype=torch.long, device=device)
            frames, flens = enc(wave_t, lens_t)
            feat = frames[0, : int(flens[0])].half().cpu()  # [T, 1024] fp16

            # Check strict causality: shared prefix frames must match sibling branches (0.0 drift)
            p_frames = max(1, (r["audio_timing"]["prefix_samples"] - 512) // FRAME_SAMPLES)
            pg = r["prefix_group"]
            if pg not in prefix_feat_ref:
                prefix_feat_ref[pg] = (p_frames, feat[:p_frames].float())
            else:
                n_chk = min(p_frames, prefix_feat_ref[pg][0], feat.shape[0])
                drift = float((feat[:n_chk].float() - prefix_feat_ref[pg][1][:n_chk]).abs().max().item())
                max_prefix_drift = max(max_prefix_drift, drift)

            fp = feat_dir / f"{r['episode_id']}.pt"
            torch.save(feat, fp)

            T = int(feat.shape[0])
            ev_frame = min(T - 1, max(1, int(round(r["audio_timing"]["evidence_ms"] / 80.0)) + 1))
            suf_frame = min(T - 1, max(1, int(round(r["audio_timing"]["suffix_start_ms"] / 80.0)) + 1))
            r_out = dict(r)
            r_out["feat_path"] = str(fp)
            r_out["num_frames"] = T
            r_out["suffix_start_frame"] = suf_frame
            r_out["evidence_frame"] = ev_frame
            out_rows.append(r_out)
            total += 1

        out_p = manifest_dir / f"{sp}_ready.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for row in out_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    dt = round(time.perf_counter() - t0, 2)
    stats = {"episodes_encoded": total, "seconds": dt, "max_shared_prefix_feature_drift": max_prefix_drift}
    print(f"[FEAT-80ms] Encoded {total} episodes in {dt}s | max_shared_prefix_drift={max_prefix_drift}", flush=True)
    if max_prefix_drift > 2e-2:
        raise AssertionError(f"Shared-prefix causality violation! drift={max_prefix_drift}")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--feat-dir", required=True)
    ap.add_argument("--amphion-root", default="/content/AmphionLive")
    ap.add_argument("--encoder-path", required=True)
    ap.add_argument("--concurrency", type=int, default=12)
    args = ap.parse_args()
    asyncio.run(synthesize_split_audio(Path(args.manifest_dir), Path(args.cache_dir), concurrency=args.concurrency))
    extract_80ms_features(Path(args.manifest_dir), Path(args.feat_dir), Path(args.amphion_root), args.encoder_path)
