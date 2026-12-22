#!/usr/bin/env python3
"""M0 Probe 2: [56,1] (160ms) vs [56,0] (80ms) streaming encoder & bilingual Thinker audit.

Diagnoses NeMo's exact streaming_cfg for [56,1] vs [56,0], verifies strict
future-invariance (causality) on both via chunked_limited encoder forward,
benchmarks [56,1] LiveUserEncoder streaming step latency, and compares
AmphionLive-1.0-9B Thinker bilingual responses on 12 CN / EN / Code-Switch clips.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import yaml


def load_wav_16k(path: Path) -> torch.Tensor:
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        import torchaudio
        wav = torchaudio.functional.resample(torch.from_numpy(wav), sr, 16000).numpy()
    return torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))


@torch.no_grad()
def encode_chunked_limited(enc, wav_16k: torch.Tensor, user_lag: int = 1) -> tuple[torch.Tensor, float]:
    """Run NemotronStreamingEncoder.forward() with exact chunked_limited att_context_size."""
    from amphionlive1.encoder import FRAME_SAMPLES

    device = next(enc.parameters()).device
    # Match LiveUserEncoder's user_lag leading silence frames
    padded = torch.cat([torch.zeros(user_lag * FRAME_SAMPLES), wav_16k])
    wave = padded[None].to(device)
    lengths = torch.tensor([padded.numel()], dtype=torch.long, device=device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    frames, flens = enc(wave, lengths)
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return frames[0, : int(flens[0])].float(), dt_ms


@torch.no_grad()
def stream_encode_160_timing(enc_160, wav_16k: torch.Tensor) -> tuple[torch.Tensor, list[float]]:
    from amphionlive1.live_encoder import LiveUserEncoder
    from amphionlive1.encoder import FRAME_SAMPLES

    live = LiveUserEncoder(enc_160, user_lag=1, cuda_graph=False, use_prime=True)
    chunk_times_ms = []
    n = wav_16k.numel()
    for off in range(0, n, FRAME_SAMPLES):
        blk = wav_16k[off : off + FRAME_SAMPLES]
        if blk.numel() < FRAME_SAMPLES:
            blk = F.pad(blk, (0, FRAME_SAMPLES - blk.numel()))
        before = len(live.frames)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        live.push(blk)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if len(live.frames) > before:
            chunk_times_ms.append(dt_ms)
    live.push(torch.zeros(4 * FRAME_SAMPLES))
    return torch.stack(live.frames, dim=0), chunk_times_ms


def check_causality(enc, wav_16k: torch.Tensor, cutoff_frames: int = 20) -> dict:
    """Mutate PCM strictly after cutoff_frames*1280 + 256 samples; verify frames [0..safe_n-1] unchanged."""
    from amphionlive1.encoder import FRAME_SAMPLES
    from amphionlive1.live_encoder import HALF_WINDOW

    # Note: encode_chunked_limited prepends user_lag=1 frame, so mic frame (cutoff_frames-1) sits at index cutoff_frames-1
    mutate_start = cutoff_frames * FRAME_SAMPLES + HALF_WINDOW + 160
    if wav_16k.numel() <= mutate_start + 1600:
        wav_16k = F.pad(wav_16k, (0, mutate_start + 3200 - wav_16k.numel()))
    wav_alt = wav_16k.clone()
    wav_alt[mutate_start:] = torch.randn_like(wav_alt[mutate_start:]) * 0.3

    f1, _ = encode_chunked_limited(enc, wav_16k, user_lag=1)
    f2, _ = encode_chunked_limited(enc, wav_alt, user_lag=1)
    # With user_lag=1, output frame k covers mic block k-1 (samples [(k-1)*1280 .. k*1280))
    safe_n = min(cutoff_frames, f1.shape[0], f2.shape[0])
    if enc.att_context_size[1] == 1 and safe_n % 2 == 1:
        safe_n -= 1
    diff = float((f1[:safe_n] - f2[:safe_n]).abs().max().item())
    # Also verify frame AFTER mutation actually changes (non-triviality check)
    post_diff = float((f1[safe_n + 2 : min(f1.shape[0], f2.shape[0])] - f2[safe_n + 2 : min(f1.shape[0], f2.shape[0])]).abs().max().item())
    return {
        "att_context_size": enc.att_context_size,
        "cutoff_frames_checked": safe_n,
        "max_abs_diff_before_mutation": diff,
        "max_abs_diff_after_mutation": round(post_diff, 5),
        "strict_causal": diff < 1e-5,
    }


def transcribe_via_thinker(model, thinker, tokenizer, frames: torch.Tensor, prompt: str, max_new_tokens: int = 96) -> str:
    device = next(model._causal().parameters()).device
    thinker.reset_row(0)
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    embeds = model._causal().get_input_embeddings()(torch.tensor([ids], dtype=torch.long, device=device))
    thinker.prefill(0, embeds, first=True)

    for t in range(frames.shape[0]):
        thinker.step(
            [{"row": 0, "token": model.pad_id, "yield_in": False, "user": frames[t], "closed": True, "bias": 0.0}],
            n_rows=1,
            graph=False,
        )

    reply_prefix = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    rep_embeds = model._causal().get_input_embeddings()(torch.tensor([reply_prefix], dtype=torch.long, device=device))
    thinker.prefill(0, rep_embeds, first=False)

    out_ids = []
    tok = reply_prefix[-1]
    for _ in range(max_new_tokens):
        toks, _, _, _, _ = thinker.step(
            [{"row": 0, "token": tok, "yield_in": False, "user": None, "closed": False, "bias": 0.0}],
            n_rows=1,
            graph=False,
        )
        tok = toks[0]
        if tok == model.im_end or tok == tokenizer.eos_token_id:
            break
        if tok != model.pad_id:
            out_ids.append(tok)
    return tokenizer.decode(out_ids, skip_special_tokens=True).strip()


def run_probe(args):
    sys.path.insert(0, str(Path(args.amphion_root) / "model_serving"))
    from amphionlive1.batched_thinker import BatchedThinker
    from amphionlive1.encoder import NemotronStreamingEncoder
    from amphionlive1.live_encoder import build_silence_prime
    from amphionlive1.model import load_model

    device = torch.device("cuda")
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.mimo_path:
        cfg["mimo_path"] = args.mimo_path
    if args.encoder_path:
        cfg["encoder_path"] = args.encoder_path

    audio_manifest = json.loads(Path(args.manifest).read_text())
    print(f"[M0-2] Loaded {len(audio_manifest)} audio clips from {args.manifest}", flush=True)

    # Phase 1: Inspect streaming_cfg and encode all clips under [56,1] (160ms) and [56,0] (80ms)
    enc_160 = NemotronStreamingEncoder(cfg["encoder_path"], att_context_size=[56, 1]).to(device)
    enc_160.encoder.setup_streaming_params()
    scfg_160 = str(enc_160.encoder.streaming_cfg)
    enc_160.silence_prime = build_silence_prime(enc_160, cfg.get("encoder_prime_frames", 76))

    enc_80 = NemotronStreamingEncoder(cfg["encoder_path"], att_context_size=[56, 0]).to(device)
    enc_80.encoder.setup_streaming_params()
    scfg_80 = str(enc_80.encoder.streaming_cfg)
    # Note: upstream build_silence_prime assumes 2-frame [56,1] chunks; set prime_frames via forward() prefix padding
    # Match 76 silence frames via a lightweight proxy object holding .frames = 76
    class _PrimeFrames:
        frames = int(cfg.get("encoder_prime_frames", 76))
    enc_80.silence_prime = _PrimeFrames()

    print(f"[M0-2] NeMo streaming_cfg [56,1]: {scfg_160}", flush=True)
    print(f"[M0-2] NeMo streaming_cfg [56,0]: {scfg_80}", flush=True)

    first_wav = load_wav_16k(Path(audio_manifest[0]["wav"]))
    # Verify streaming vs chunked_limited offline parity on [56,1]
    f160_stream, times160_first = stream_encode_160_timing(enc_160, first_wav)
    f160_fwd, _ = encode_chunked_limited(enc_160, first_wav, user_lag=1)
    T_cmp = min(f160_stream.shape[0], f160_fwd.shape[0])
    parity_160_diff = float((f160_stream[:T_cmp] - f160_fwd[:T_cmp]).abs().max().item())
    print(f"[M0-2] [56,1] LiveUserEncoder vs forward() max_abs_diff={parity_160_diff:.6f}", flush=True)

    report = {
        "schema": "m0_probe_2_v2",
        "num_clips": len(audio_manifest),
        "nemo_streaming_cfg_160ms": scfg_160,
        "nemo_streaming_cfg_80ms": scfg_80,
        "parity_160ms_stream_vs_fwd_max_diff": round(parity_160_diff, 6),
        "causality_160ms": check_causality(enc_160, first_wav),
        "causality_80ms": check_causality(enc_80, first_wav),
        "encoder_timing": {},
        "feature_similarity": {},
        "clips": [],
    }
    print(f"[M0-2] Causality 160ms: {report['causality_160ms']}", flush=True)
    print(f"[M0-2] Causality  80ms: {report['causality_80ms']}", flush=True)

    t160_stream_all, cos_all = [], []
    cached_feats = []
    for item in audio_manifest:
        wav = load_wav_16k(Path(item["wav"]))
        _, t_s = stream_encode_160_timing(enc_160, wav)
        t160_stream_all.extend(t_s)
        f160, _ = encode_chunked_limited(enc_160, wav, user_lag=1)
        f80, _ = encode_chunked_limited(enc_80, wav, user_lag=1)
        T = min(f160.shape[0], f80.shape[0])
        cos = float(F.cosine_similarity(f160[:T], f80[:T], dim=-1).mean().item())
        cos_all.append(cos)
        cached_feats.append((item, round(wav.numel() / 16000.0, 2), f160.cpu(), f80.cpu(), cos))

    del enc_160, enc_80
    gc.collect()
    torch.cuda.empty_cache()

    # Phase 2: Load 9B Thinker once and decode all 12 clips under both [56,1] and [56,0]
    model, tokenizer = load_model(cfg, args.checkpoint, device, with_dots=False)
    model.thinker.encoder.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    thinker = BatchedThinker(model, max_rows=1, max_len=2048, row_buckets=(1,), len_buckets=(2048,), cuda_graph=False)

    sys_prompt = (
        "<|im_start|>system\nYou are a bilingual speech assistant. "
        "Repeat accurately what the user asked and note any entities, numbers, or cancellations.<|im_end|>\n"
    )

    for idx, (item, dur_s, f160_cpu, f80_cpu, cos) in enumerate(cached_feats):
        f160 = f160_cpu.to(device)
        f80 = f80_cpu.to(device)
        resp160 = transcribe_via_thinker(model, thinker, tokenizer, f160, sys_prompt)
        resp80 = transcribe_via_thinker(model, thinker, tokenizer, f80, sys_prompt)
        rec = {
            "id": item["id"],
            "lang": item["lang"],
            "ref_text": item["text"],
            "duration_s": dur_s,
            "frames_160": int(f160.shape[0]),
            "frames_80": int(f80.shape[0]),
            "cosine_sim_160_vs_80": round(cos, 4),
            "resp_160ms": resp160,
            "resp_80ms": resp80,
        }
        report["clips"].append(rec)
        print(f"[{idx+1}/{len(audio_manifest)}] {item['id']} ({item['lang']}) cos={cos:.4f}", flush=True)
        print(f"   REF  : {item['text']}", flush=True)
        print(f"   160ms: {resp160[:140]}", flush=True)
        print(f"    80ms: {resp80[:140]}", flush=True)

    report["encoder_timing"] = {
        "160ms_live_chunk_p50_ms": round(statistics.median(t160_stream_all), 2) if t160_stream_all else 0.0,
    }
    report["feature_similarity"] = {
        "mean_cosine": round(statistics.mean(cos_all), 4),
        "min_cosine": round(min(cos_all), 4),
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"[M0-2] Report saved to {out_path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--amphion-root", default="/content/AmphionLive")
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--mimo-path", default="")
    p.add_argument("--encoder-path", default="")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", default="/content/m0_probe_2_report.json")
    run_probe(p.parse_args())
