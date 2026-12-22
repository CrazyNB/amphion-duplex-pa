#!/usr/bin/env python3
"""30-Second Base Model Retention Probe: Original AmphionLive-1.0-9B (C0) vs Trained PA-9B.

Directly answers: "Did training PA-9B (LoRA + open_user_scale + heads) hurt original bilingual chat / ASR quality?"
Measures on 6 diverse bilingual (ZH/EN/Mix) open-domain speech clips:
  1. Mean token-level KL divergence KL(PA-9B || C0) during assistant speech generation.
  2. Top-1 next-token agreement rate on C0's greedy spoken reply.
  3. Side-by-side generated bilingual replies (C0 Base vs PA-9B) for human inspection.
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import soundfile as sf
import torch
import torch.nn.functional as F
import yaml

torch.set_num_threads(4)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pa9b.train_m1 import load_unmerged_trainable_pa9b
from pa9b.trainable_model import iter_lora_modules, reference_lora_context

BASE_CLIPS = [
    {"id": "zh_chat_weather", "voice": "zh-CN-XiaoxiaoNeural", "text": "明天周末去杭州西湖玩，有什么穿衣和出行建议吗？"},
    {"id": "zh_chat_explain", "voice": "zh-CN-YunxiNeural", "text": "用两句话给我解释一下什么是全双工语音对话。"},
    {"id": "en_chat_travel", "voice": "en-US-AriaNeural", "text": "Can you recommend two quiet coffee shops to work from in Tokyo?"},
    {"id": "en_chat_math", "voice": "en-US-GuyNeural", "text": "If a train leaves at nine fifteen and the ride takes forty-five minutes, when does it arrive?"},
    {"id": "mix_chat_coding", "voice": "zh-CN-XiaoyiNeural", "text": "帮我用中文简要说说 Python 里 asyncio 和 threading 的主要区别。"},
    {"id": "mix_chat_plan", "voice": "zh-CN-YunjianNeural", "text": "下周一 morning 我有个 presentation，帮我列三个开场准备要点。"},
]


async def _synth_clips(work_dir: Path) -> list[dict]:
    import edge_tts
    adir = work_dir / "audio"
    adir.mkdir(parents=True, exist_ok=True)
    out = []
    for c in BASE_CLIPS:
        wp = adir / f"{c['id']}.wav"
        if not wp.is_file():
            mp3 = wp.with_suffix(".mp3")
            await edge_tts.Communicate(c["text"], c["voice"]).save(str(mp3))
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp3), "-ar", "16000", "-ac", "1", str(wp)], check=True)
            mp3.unlink(missing_ok=True)
        out.append({**c, "wav_path": str(wp)})
    return out


@torch.inference_mode()
def run_probe(args):
    sys.path.insert(0, str(Path(args.amphion_root) / "model_serving"))
    from safetensors.torch import load_file
    from amphionlive1 import fused_norm
    if fused_norm.installed():
        fused_norm.uninstall()

    free_b, total_b = torch.cuda.mem_get_info()
    cap_frac = min(0.92, 32.0 / (total_b / 2**30)) if (total_b / 2**30) >= 75.0 else 0.92
    torch.cuda.set_per_process_memory_fraction(cap_frac)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(args.config).read_text())
    device = torch.device("cuda")

    clips = asyncio.run(_synth_clips(work_dir))

    # Extract 80ms [56,0] audio features once
    sys.path.insert(0, str(Path(args.amphion_root) / "model_serving"))
    from amphionlive1.encoder import NemotronStreamingEncoder
    enc = NemotronStreamingEncoder(cfg["encoder_path"], att_context_size=[56, 0]).to(device).eval()
    for c in clips:
        wav, _ = sf.read(c["wav_path"], dtype="float32")
        feats, flen = enc(torch.from_numpy(wav).to(device)[None], torch.tensor([len(wav)], device=device))
        c["feats"] = feats[0, : int(flen[0].item())].float().cpu()
    del enc
    gc.collect()
    torch.cuda.empty_cache()

    # Load C0 base unmerged model, snapshot C0 LoRA + fusion, then load trained PA-9B weights
    pa_model, tokenizer, _ = load_unmerged_trainable_pa9b(cfg, Path(args.checkpoint), Path(args.amphion_root), device)
    c0_lora = {n: m.snapshot_ab_cpu() for n, m in iter_lora_modules(pa_model.causal_lm)}
    c0_fusion_sd = {k: v.detach().cpu().clone() for k, v in pa_model.fusion.state_dict().items()}

    trained_lora = load_file(Path(args.model_dir) / args.lora_name)
    for n, m in iter_lora_modules(pa_model.causal_lm):
        m.lora_A.copy_(trained_lora[f"base_model.model.{n}.lora_A.weight"].to(device=m.lora_A.device, dtype=m.lora_A.dtype))
        m.lora_B.copy_(trained_lora[f"base_model.model.{n}.lora_B.weight"].to(device=m.lora_B.device, dtype=m.lora_B.dtype))
    hs = torch.load(Path(args.model_dir) / args.heads_name, map_location=device)
    trained_fusion_sd = hs.get("fusion")
    pa_model.eval()

    pad_id = int(tokenizer.pad_token_id)
    im_end = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    embed_fn = pa_model.causal_lm.get_input_embeddings()
    asst_prefix = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def greedy_reply(feats_gpu: torch.Tensor, max_toks: int = 44) -> tuple[str, list[int]]:
        T = feats_gpu.shape[0]
        u_proj = pa_model.audio_proj(feats_gpu.unsqueeze(0)).to(torch.bfloat16)
        in_ids = torch.full((1, T), pad_id, dtype=torch.long, device=device)
        e_listen = embed_fn(in_ids)
        fused_listen, _ = pa_model.fusion(e_listen, u_proj, torch.ones((1, T), dtype=torch.bool, device=device), history=None)
        gen = list(asst_prefix)
        for _ in range(max_toks):
            e_gen = embed_fn(torch.tensor([gen], dtype=torch.long, device=device))
            # Open-channel speaking tokens (user silent during reply)
            x = torch.cat([fused_listen, e_gen], dim=1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = pa_model.causal_lm.lm_head(pa_model.causal_lm.model(inputs_embeds=x, use_cache=False).last_hidden_state[:, -1:])
            nxt = int(lg[0, 0].argmax().item())
            if nxt == tokenizer.eos_token_id or nxt == im_end:
                break
            gen.append(nxt)
        reply_toks = gen[len(asst_prefix):]
        return tokenizer.decode(reply_toks, skip_special_tokens=True).strip(), gen

    results = []
    kls, top1s = [], []
    for c in clips:
        fg = c["feats"].to(device)
        # 1. Original Base AmphionLive-1.0-9B (C0)
        pa_model.fusion.load_state_dict({k: v.to(device) for k, v in c0_fusion_sd.items()})
        with reference_lora_context(pa_model.causal_lm, c0_lora):
            base_txt, base_gen = greedy_reply(fg)
            # Get C0 logits over base_gen
            T = fg.shape[0]
            u_proj = pa_model.audio_proj(fg.unsqueeze(0)).to(torch.bfloat16)
            fused_l0, _ = pa_model.fusion(embed_fn(torch.full((1, T), pad_id, dtype=torch.long, device=device)), u_proj, torch.ones((1, T), dtype=torch.bool, device=device), history=None)
            x0 = torch.cat([fused_l0, embed_fn(torch.tensor([base_gen], dtype=torch.long, device=device))], dim=1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg0 = pa_model.causal_lm.lm_head(pa_model.causal_lm.model(inputs_embeds=x0, use_cache=False).last_hidden_state[:, T - 1 : -1]).float()

        # 2. Trained PA-9B
        if trained_fusion_sd is not None:
            pa_model.fusion.load_state_dict(trained_fusion_sd)
        pa_txt, _ = greedy_reply(fg)
        u_proj = pa_model.audio_proj(fg.unsqueeze(0)).to(torch.bfloat16)
        fused_l1, _ = pa_model.fusion(embed_fn(torch.full((1, T), pad_id, dtype=torch.long, device=device)), u_proj, torch.ones((1, T), dtype=torch.bool, device=device), history=None)
        x1 = torch.cat([fused_l1, embed_fn(torch.tensor([base_gen], dtype=torch.long, device=device))], dim=1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg1 = pa_model.causal_lm.lm_head(pa_model.causal_lm.model(inputs_embeds=x1, use_cache=False).last_hidden_state[:, T - 1 : -1]).float()

        p0 = F.softmax(lg0, dim=-1)
        kl = float(F.kl_div(F.log_softmax(lg1, dim=-1), p0, reduction="batchmean").item() / max(1, lg0.shape[1]))
        top1 = float((lg1.argmax(-1) == lg0.argmax(-1)).float().mean().item())
        kls.append(kl)
        top1s.append(top1)
        results.append({"id": c["id"], "prompt": c["text"], "kl_vs_c0": round(kl, 4), "top1_agree_c0": round(top1, 4), "base_c0_reply": base_txt, "pa9b_reply": pa_txt})

    report = {
        "mean_kl_vs_c0": round(sum(kls) / max(1, len(kls)), 4),
        "mean_top1_agree_c0": round(sum(top1s) / max(1, len(top1s)), 4),
        "fusion_open_user_scale": round(float(pa_model.fusion.open_user_scale.detach().item()), 6),
        "clips": results,
    }
    out_p = work_dir / "base_retention_report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.drive_mirror:
        dm = Path(args.drive_mirror)
        dm.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_p, dm / out_p.name)
    print("\n=== BASE MODEL RETENTION PROBE (PA-9B vs Original C0) ===", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--amphion-root", default="/content/AmphionLive")
    ap.add_argument("--config", default="/content/m0_model.yaml")
    ap.add_argument("--checkpoint", default="/content/weights/AmphionLive-1.0-9B-unmerged")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--heads-name", required=True)
    ap.add_argument("--lora-name", required=True)
    ap.add_argument("--work-dir", default="/content/pa9b_work/base_retention")
    ap.add_argument("--drive-mirror", default="/content/drive/MyDrive/pa9b/v3_run/base_retention")
    args = ap.parse_args()
    run_probe(args)
