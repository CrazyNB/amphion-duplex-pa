#!/usr/bin/env python3
"""M0 Tail Verification + M1 Pilot Trainer & Evaluator on AmphionLive-1.0-9B (v1.1).

Runs sequentially on GPU (designed for G4 96GB / H100 80GB / A100 80GB):
  Step 0 (15s Fail-Fast Preflight):
    - Verify same-bucket (b=2) BatchedThinker isolation: Row 0 alone in b=2 vs Row 0 + active Row 1.
    - Load real MiMo-V2.6-Distill-Qwen-9B + unmerged TrainableLoRALinear (248 modules, r=64, alpha=32).
    - Verify exact numerical parity between unmerged TrainableLoRALinear and upstream merge_lora!
    - Diagnose exact grad finiteness across ALL trainable params (distinguishing None vs NaN/Inf).
  Step 1 (M1 Phase A — Heads Warmup, 2 epochs, LM+LoRA frozen, lr=1e-4):
    - Trains TaskTableEncoder + ZeroInitStateAdapter + TransactionControlHead (0-Token 6-way + Pointer + Confirm).
    - Uses exact WordBoundary-aligned Window Likelihood + pure-negative survival + orthogonal Yield supervision.
  Step 2 (M1 Phase B — Joint Heads + Unmerged LoRA + Independent Arg-Row Delta SFT, 2 epochs):
    - Unfreezes all 248 LoRA adapters (lr=5e-6) + heads (lr=3e-5).
    - Trains main listening/speaking rows + independent arg-branch delta JSON rows sharing the SAME 9B+LoRA.
  Step 3 (Full Held-Out Evaluation on Unseen Speakers & Unseen Families — dev + cal):
    - Broken down by zh / en / mix!
    - Reports: Action+Pointer exact match, Flagship Orthogonality (keep talking + HOLD M1 + preserve F1 vs
      stop talking + WAIT), Negative false proposal rate, T2 raw unauthorized proposal rate, Arbiter leaks,
      Arg-branch delta JSON exact match, and 0-Token head latency overhead (ms).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Optional

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import torch
import torch.nn.functional as F
import yaml

torch.set_num_threads(4)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pa9b.data_gen import TOOL_REGISTRY
from pa9b.data_gen_v3 import TOOL_REGISTRY_V3

ACTIVE_TOOL_REGISTRY = {**TOOL_REGISTRY, **TOOL_REGISTRY_V3}

TALKOVER_REPLIES_ZH = [
    "<|im_start|>assistant\n好的，我正在后台帮您推进这几项任务，有结果马上同步给您。",
    "<|im_start|>assistant\n明白，我先把相关草稿和查询都挂上去，处理进度随时向您汇报。",
    "<|im_start|>assistant\n收到，现在正在逐项核对参数并准备执行，请稍等片刻。",
    "<|im_start|>assistant\n没问题，我已经把您的几条指令都排进队列里了，正在依次拉取状态。",
    "<|im_start|>assistant\n好的，后台任务都已经启动，高风险操作在您正式确认前不会擅自发出。",
    "<|im_start|>assistant\n正在帮您查询实时信息并整理草稿内容，如果中途有改动您随时插话就行。",
    "<|im_start|>assistant\n了解，我这边一边为您播报当前进展，一边在后台并行处理剩下的事项。",
    "<|im_start|>assistant\n已经收到全部要求，相关设备和日程接口正在响应，很快给您回读结果。",
    "<|im_start|>assistant\n好的，我现在开始同步更新各项配置，同时帮您盯着后台任务的执行状态。",
    "<|im_start|>assistant\n请稍候，我正在为您整理详细清单并检查每一项关键字段是否完整。",
]
TALKOVER_REPLIES_EN = [
    "<|im_start|>assistant\nSure, I am processing your background tasks right now and will update you shortly.",
    "<|im_start|>assistant\nGot it, I have queued those requests and am verifying the parameters one by one.",
    "<|im_start|>assistant\nUnderstood, I am running the lookups in parallel while keeping drafts ready for review.",
    "<|im_start|>assistant\nAlright, everything is underway in the background, feel free to jump in if anything changes.",
    "<|im_start|>assistant\nWorking on that now, I will hold any irreversible action until I receive explicit verification.",
    "<|im_start|>assistant\nLet me walk you through the current status while the remaining background jobs complete.",
    "<|im_start|>assistant\nNo problem, I am checking the live details and preparing the requested updates for you.",
    "<|im_start|>assistant\nOn it, I have started the background steps and will confirm each result once it finishes.",
]
from pa9b.loss import compute_m1_losses
from pa9b.schema import (
    ACTION_TO_ID,
    CONFIRM_TO_ID,
    ID_TO_ACTION,
    PTR_NEW,
    PTR_TASK_OFFSET,
    STAGE_TO_ID,
    TIER_TO_ID,
    AuthCredential,
    RiskTier,
    TaskRecord,
    TaskStage,
    TransactionArbiter,
)
from pa9b.streaming_kv import format_task_prefix
from pa9b.trainable_model import (
    PA9BTrainableModel,
    install_unmerged_lora,
    iter_lora_modules,
    reference_lora_context,
)


def build_task_tensors(
    tasks: list[dict],
    T: int,
    K_max: int,
    embed_fn,
    tokenizer,
    device: torch.device,
    hidden_size: int,
    has_auth_tid: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    """Convert episode initial_tasks into permutation-invariant [1, T, K_max, ...] tensors."""
    desc_emb = torch.zeros(1, T, K_max, hidden_size, dtype=torch.bfloat16, device=device)
    stage_ids = torch.zeros(1, T, K_max, dtype=torch.long, device=device)
    tier_ids = torch.zeros(1, T, K_max, dtype=torch.long, device=device)
    flags = torch.zeros(1, T, K_max, 4, dtype=torch.float32, device=device)
    tmask = torch.zeros(1, T, K_max, dtype=torch.bool, device=device)
    tid_to_slot: dict[str, int] = {}

    for idx, t in enumerate(tasks[:K_max]):
        tid = t["task_id"]
        tid_to_slot[tid] = PTR_TASK_OFFSET + idx
        arg_vals = " ".join(f"{k}={v}" for k, v in t["args"].items())
        desc = f"{t['tool_name']} {arg_vals} {arg_vals}"
        toks = tokenizer.encode(desc, add_special_tokens=False)[:48]
        with torch.no_grad():
            emb = embed_fn(torch.tensor([toks], dtype=torch.long, device=device)).mean(dim=1).to(torch.bfloat16)  # [1, H]
        desc_emb[0, :, idx] = emb[0]
        stage_ids[0, :, idx] = STAGE_TO_ID[t["stage"]]
        tier_ids[0, :, idx] = TIER_TO_ID[t["tier"]]
        flags[0, :, idx, 0] = float(bool(t.get("args_complete", True)))
        flags[0, :, idx, 1] = 1.0 if (has_auth_tid == tid) else 0.0
        flags[0, :, idx, 2] = 1.0 if t["stage"] == "HUMAN_TAKEN_OVER" else 0.0
        flags[0, :, idx, 3] = 0.2
        tmask[0, :, idx] = True

    return desc_emb, stage_ids, tier_ids, flags, tmask, tid_to_slot


def run_m0_tail_checks(cfg: dict, ckpt_dir: Path, amphion_root: Path, device: torch.device) -> dict:
    """15s M0 tail check: (A) exact b=2 same-bucket isolation; (B) unmerged vs merged LoRA parity."""
    sys.path.insert(0, str(amphion_root / "model_serving"))
    from amphionlive1.batched_thinker import BatchedThinker
    from amphionlive1.model import load_model

    print("[M0-TAIL] Running b=2 same-bucket isolation check on merged AmphionLive-1.0-9B...", flush=True)
    model_merged, tokenizer = load_model(cfg, str(ckpt_dir), device, with_dots=False)
    model_merged.thinker.encoder.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    thinker = BatchedThinker(model_merged, max_rows=2, max_len=2048, row_buckets=(1, 2), len_buckets=(2048,), cuda_graph=True)
    thinker.capture_all(max_rows=2, max_len=2048)

    prompt_ids = tokenizer.encode("<|im_start|>system\nYou are a bilingual assistant.<|im_end|>\n", add_special_tokens=False)
    prompt_emb = model_merged._causal().get_input_embeddings()(torch.tensor([prompt_ids], dtype=torch.long, device=device))
    gen = torch.Generator(device=device).manual_seed(919)
    p_frames = [torch.randn(1024, generator=gen, device=device) * 0.5 for _ in range(32)]
    t_frames = [torch.randn(1024, generator=gen, device=device) * 0.5 for _ in range(16)]

    def prep():
        thinker.reset_row(0)
        thinker.reset_row(1)
        thinker.prefill(0, prompt_emb, first=True)
        for u in p_frames:
            thinker.step([{"row": 0, "token": model_merged.pad_id, "yield_in": False, "user": u, "closed": True, "bias": 0.0}], n_rows=2)

    # Baseline: Row 0 ONLY inside bucket b=2 (Row 1 inactive)
    prep()
    h_base, m_base, y_base = [], [], []
    tok0 = model_merged.pad_id
    for u in t_frames:
        toks, _, marg, yp, hid = thinker.step([{"row": 0, "token": tok0, "yield_in": False, "user": u, "closed": True, "bias": 0.0}], n_rows=2)
        h_base.append(hid[0].clone())
        m_base.append(marg[0])
        y_base.append(yp[0])
        tok0 = toks[0]

    # Concurrent: Row 0 + active Row 1 snapshot inside SAME bucket b=2
    prep()
    snap = thinker.snapshot(0)
    thinker.restore(1, snap)
    if thinker.audio_yield_history is not None:
        thinker.audio_yield_history[1] = None
    h_conc, m_conc, y_conc = [], [], []
    tok0, tok1 = model_merged.pad_id, model_merged.tool_call_ids[0]
    for u in t_frames:
        toks, _, marg, yp, hid = thinker.step([
            {"row": 0, "token": tok0, "yield_in": False, "user": u, "closed": True, "bias": 0.0},
            {"row": 1, "token": tok1, "yield_in": False, "user": None, "closed": False, "bias": 0.0},
        ], n_rows=2)
        h_conc.append(hid[0].clone())
        m_conc.append(marg[0])
        y_conc.append(yp[0])
        tok0, tok1 = toks[0], toks[1]
        for _ in range(2):
            tw, _, _, _, _ = thinker.step([{"row": 1, "token": tok1, "yield_in": False, "user": None, "closed": False, "bias": 0.0}], n_rows=2)
            tok1 = tw[1]

    b2_hidden_diff = max(float((a - b).abs().max().item()) for a, b in zip(h_base, h_conc))
    b2_margin_diff = max(abs(a - b) for a, b in zip(m_base, m_conc))
    b2_yprob_diff = max(abs(a - b) for a, b in zip(y_base, y_conc))

    # Capture a reference hidden state from merged model on a 16-token probe for unmerged LoRA parity check
    test_ids = torch.tensor([prompt_ids[:16]], dtype=torch.long, device=device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        merged_ref_logits = model_merged._causal()(test_ids, use_cache=False).logits.float().cpu()

    del thinker, snap, model_merged, h_base, h_conc
    # CRITICAL: load_model with AMPHION_FUSED_NORM=1 globally monkey-patches Qwen3_5RMSNorm.forward
    # with an inference-only Triton kernel (no autograd.Function). MUST uninstall before training!
    from amphionlive1 import fused_norm
    if fused_norm.installed():
        fused_norm.uninstall()
        print("[M0-TAIL] Uninstalled inference-only Triton RMSNorm so full autograd flows through 9B.", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "same_bucket_b2_max_hidden_abs_diff": b2_hidden_diff,
        "same_bucket_b2_max_margin_abs_diff": b2_margin_diff,
        "same_bucket_b2_max_yprob_abs_diff": b2_yprob_diff,
        "strict_b2_isolated": b2_hidden_diff == 0.0 and b2_margin_diff == 0.0,
        "merged_ref_logits": merged_ref_logits,
        "test_ids_cpu": test_ids.cpu(),
    }
    print(
        f"[M0-TAIL] Same-bucket b=2 isolation: hidden_diff={b2_hidden_diff}, margin_diff={b2_margin_diff}, yprob_diff={b2_yprob_diff}",
        flush=True,
    )
    return res


def load_unmerged_trainable_pa9b(cfg: dict, ckpt_dir: Path, amphion_root: Path, device: torch.device):
    """Load real MiMo-V2.6-Distill-Qwen-9B + unmerged TrainableLoRALinear + AmphionLive heads + PA9B heads."""
    sys.path.insert(0, str(amphion_root / "model_serving"))
    from safetensors.torch import load_file
    from transformers.models.qwen3_5 import Qwen3_5ForCausalLM
    from amphionlive1.checkpoint import checkpoint_metadata, read_hf_heads
    from amphionlive1.model import (
        AudioProjector,
        UserChannelFusion,
        checkpoint_fusion_window,
        checkpoint_open_user_norm,
        load_thinker_tokenizer,
    )

    tokenizer = load_thinker_tokenizer(cfg, ckpt_dir)
    causal = Qwen3_5ForCausalLM.from_pretrained(cfg["mimo_path"], dtype=torch.bfloat16, attn_implementation="sdpa")
    causal.requires_grad_(False)
    causal.to(device)

    meta = checkpoint_metadata(ckpt_dir)
    lora_cfg = meta["thinker_lora"]
    scale = float(lora_cfg["alpha"]) / float(lora_cfg["rank"])
    adapters = load_file(ckpt_dir / "lora.safetensors")
    installed = install_unmerged_lora(causal, adapters, scale=scale)
    print(f"[MODEL] Installed {len(installed)} unmerged TrainableLoRALinear modules (r={lora_cfg['rank']}, alpha={lora_cfg['alpha']})", flush=True)

    hidden = int(causal.config.hidden_size)
    audio_proj = AudioProjector(1024, hidden)
    audio_proj.load_state_dict(load_file(ckpt_dir / "audio_proj.safetensors"))
    audio_proj.to(device=device, dtype=torch.float32)

    heads = read_hf_heads(ckpt_dir / "heads.safetensors")
    fusion_window = checkpoint_fusion_window(heads)
    fusion = UserChannelFusion(
        hidden,
        dim=int(cfg.get("fusion_dim", 1024)),
        window_frames=fusion_window,
        open_user_norm=checkpoint_open_user_norm(heads),
    )
    fusion.load_state_dict(heads["fusion"])
    fusion.to(device=device, dtype=torch.bfloat16)

    ctrl_emb = torch.nn.Embedding(5, hidden)
    ctrl_emb.load_state_dict(heads["control_embedding"])
    ctrl_emb.to(device=device, dtype=torch.bfloat16)

    ctrl_head = torch.nn.Linear(hidden, 5)
    ctrl_head.load_state_dict(heads["control_head"])
    ctrl_head.to(device=device, dtype=torch.bfloat16)

    pa_model = PA9BTrainableModel(
        causal_lm=causal,
        fusion=fusion,
        audio_proj=audio_proj,
        control_head=ctrl_head,
        control_embedding=ctrl_emb,
        hidden_size=hidden,
        user_dim=1024,
        state_dim=512,
        control_dim=1024,
        ptr_dim=256,
    ).to(device=device, dtype=torch.bfloat16)
    # Keep audio_proj in fp32 as upstream does
    pa_model.audio_proj.float()
    return pa_model, tokenizer, len(installed)


def build_episode_tensors(
    ep: dict,
    pa_model: PA9BTrainableModel,
    tokenizer,
    device: torch.device,
    rng: random.Random,
    is_eval: bool = False,
    force_speaking: Optional[bool] = None,
    talkover_prob: float = 0.5,
    use_kv_prefill: bool = True,
):
    """Build strictly causal main-row + optional independent arg-row tensors for one episode."""
    feats = torch.load(ep["feat_path"], map_location=device).float()  # [T, 1024]
    T = feats.shape[0]
    pad_id = int(tokenizer.pad_token_id)
    hidden = int(pa_model.causal_lm.config.hidden_size)

    # Control closed=True (listening while async Row-1 writes args) vs closed=False (speaking talk-over)
    if force_speaking is not None:
        is_speaking = force_speaking
    elif ep["supervision"]["yield_during_speech"] == 1:
        is_speaking = True
    else:
        is_speaking = (rng.random() < talkover_prob) if not is_eval else True
    input_ids = torch.full((1, T), pad_id, dtype=torch.long, device=device)
    closed_mask = torch.ones((1, T), dtype=torch.bool, device=device)
    playback_feats = torch.zeros((1, T, 2), dtype=torch.float32, device=device)
    if is_speaking:
        sp_start = max(2, ep["suffix_start_frame"] - 6)
        closed_mask[0, sp_start:] = False
        pool = TALKOVER_REPLIES_EN if ep["lang"] == "en" else TALKOVER_REPLIES_ZH
        if is_eval:
            ep_h = sum(ord(ch) for ch in ep.get("episode_id", ""))
            reply_str = pool[ep_h % len(pool)]
        else:
            reply_str = rng.choice(pool)
        rep_toks = tokenizer.encode(reply_str, add_special_tokens=False)
        n_rep = T - sp_start
        tiled = (rep_toks * ((n_rep // max(1, len(rep_toks))) + 1))[:n_rep]
        input_ids[0, sp_start:] = torch.tensor(tiled, dtype=torch.long, device=device)
        playback_feats[0, sp_start:, 0] = 1.0
        # Strictly causal elapsed-speaking progress (NEVER uses future episode length T!)
        playback_feats[0, sp_start:, 1] = (torch.arange(n_rep, device=device, dtype=torch.float32) / 80.0).clamp(0.0, 1.0)

    has_auth_tid = ep["trusted_credential"]["task_id"] if ep.get("trusted_credential") else None
    tasks_ordered = list(ep["initial_tasks"])
    # Randomize slot order during training so pointer NEVER memorizes slot index #0 vs #1!
    if (not is_eval) and len(tasks_ordered) > 1:
        rng.shuffle(tasks_ordered)
    K_max = max(2, len(tasks_ordered))
    desc_emb, stage_ids, tier_ids, flags, tmask, tid_to_slot = build_task_tensors(
        tasks_ordered, T, K_max, pa_model.causal_lm.get_input_embeddings(), tokenizer, device, hidden, has_auth_tid=has_auth_tid
    )
    task_prefix_ids, task_slot_spans = None, None
    if use_kv_prefill and tasks_ordered:
        spec = format_task_prefix(tasks_ordered, tokenizer, has_auth_tid=has_auth_tid, max_tasks=K_max)
        if spec.token_ids:
            task_prefix_ids = torch.tensor([spec.token_ids], dtype=torch.long, device=device)
            task_slot_spans = spec.slot_spans

    sup = ep["supervision"]
    target_act = ACTION_TO_ID[sup["action"]]
    target_tid = sup["target_task_id"]
    if target_tid is None:
        target_ptr = -100
    elif target_tid == "NEW":
        target_ptr = PTR_NEW
    else:
        target_ptr = tid_to_slot[target_tid]

    ev_f = min(T - 1, max(2, int(ep["evidence_frame"])))
    suf_f = int(ep["suffix_start_frame"])
    win_l = ev_f
    win_r = min(T - 1, ev_f + 4)

    # Action frame targets:
    # - WAIT episodes: supervise EVERY frame [0 .. T-1] as WAIT (prevents tail false triggers!)
    # - Positive action episodes:
    #     [0 .. safe_wait_end) = WAIT (strictly before decisive clause, including entire shared prefix),
    #     [safe_wait_end .. win_l) = -100 (480ms soft boundary buffer so fast recognition is never penalized),
    #     [win_l .. win_l+6) = target_act (explicit positive CE),
    #     [win_l+6 .. T) = -100.
    act_targets = torch.full((1, T), -100, dtype=torch.long, device=device)
    ptr_targets = torch.full((1, T), -100, dtype=torch.long, device=device)
    conf_targets = torch.full((1, T), -100, dtype=torch.long, device=device)
    _cc = sup.get("confirm_class") or ("EXPLICIT_CONFIRM" if sup["action"] == "COMMIT" else ("REJECT" if sup["action"] == "CANCEL" else "NONE"))
    conf_targets[0, win_l : win_r + 1] = CONFIRM_TO_ID[_cc]

    if sup["action"] == "WAIT":
        act_targets[0, :] = ACTION_TO_ID["WAIT"]
        windows = [{"batch_idx": 0, "b": max(0, win_l - 4), "l": win_l, "r": min(T - 1, win_r + 4), "valid_pairs": []}]
    else:
        safe_wait_end = max(min(T - 1, suf_f + 3), win_l - 6)
        act_targets[0, :safe_wait_end] = ACTION_TO_ID["WAIT"]
        win_l_soft = max(min(T - 1, suf_f + 4), win_l - 4)
        win_r_pos = min(T - 1, ev_f + 6)
        act_targets[0, win_l : min(T, win_l + 6)] = target_act
        windows = [{"batch_idx": 0, "b": max(0, win_l_soft - 4), "l": win_l_soft, "r": win_r_pos, "valid_pairs": [(target_act, target_ptr)]}]
        ptr_targets[0, win_l_soft : min(T, win_r_pos + 1)] = target_ptr

    # Orthogonal Yield supervision across the ENTIRE speaking span
    yield_targets = torch.full((1, T), -1.0, dtype=torch.float32, device=device)
    if is_speaking:
        sp_s = max(2, suf_f - 6)
        if sup["yield_during_speech"] == 0:
            yield_targets[0, sp_s:] = 0.0
        else:
            y_safe = max(sp_s + 1, min(win_l, suf_f + 2))
            yield_targets[0, sp_s:y_safe] = 0.0
            yield_targets[0, win_l : min(T, win_l + 8)] = 1.0

    # Condition pointer during training on ground-truth action at event frames (WAIT elsewhere)
    cond_act = torch.full((1, T), ACTION_TO_ID["WAIT"], dtype=torch.long, device=device)
    if sup["action"] != "WAIT":
        cond_act[0, max(suf_f + 3, win_l - 4) : min(T, win_r + 3)] = target_act

    # Optional independent arg-branch delta replay row (shares same 9B + LoRA, schema-aware!)
    arg_bundle = None
    if ep.get("arg_row"):
        ar = ep["arg_row"]
        fields_str = ar.get("fields") or ",".join(ACTIVE_TOOL_REGISTRY.get(ar["tool_name"], {}).get("required_fields", []))
        ctx = (
            f"<|im_start|>user\n{ep['prefix_text']} {ep['suffix_text']}<|im_end|>\n"
            f"<|im_start|>tool_delta\naction={ar['action']} task={ar['task_id']} tool={ar['tool_name']} fields={fields_str}\n"
        )
        delta_str = ar["delta_json"] + "<|im_end|>"
        ctx_ids = tokenizer.encode(ctx, add_special_tokens=False)
        delta_ids = tokenizer.encode(delta_str, add_special_tokens=False)
        full_ids = ctx_ids + delta_ids
        inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
        tgt = torch.full((1, len(full_ids) - 1), -100, dtype=torch.long, device=device)
        # Supervise ONLY autonomous delta tokens (shifted right by 1)
        start_sup = len(ctx_ids) - 1
        tgt[0, start_sup:] = torch.tensor(delta_ids, dtype=torch.long, device=device)
        arg_bundle = {"input_ids": inp, "targets": tgt, "ctx_ids": ctx_ids, "ref_delta": ar["delta_json"]}

    return {
        "user_frames": feats.unsqueeze(0),
        "input_ids": input_ids,
        "closed_mask": closed_mask,
        "desc_emb": desc_emb,
        "stage_ids": stage_ids,
        "tier_ids": tier_ids,
        "flags": flags,
        "tmask": tmask,
        "playback_feats": playback_feats,
        "act_targets": act_targets,
        "ptr_targets": ptr_targets,
        "conf_targets": conf_targets,
        "yield_targets": yield_targets,
        "cond_act": cond_act,
        "windows": windows,
        "ev_f": ev_f,
        "win_l": win_l,
        "win_r": win_r,
        "tid_to_slot": tid_to_slot,
        "slot_to_tid": {v: k for k, v in tid_to_slot.items()},
        "arg_bundle": arg_bundle,
        "task_prefix_ids": task_prefix_ids,
        "task_slot_spans": task_slot_spans,
    }


def _scan_first_trigger(
    act_probs: torch.Tensor,          # [T, 6]
    ptr_probs: torch.Tensor,          # [T, K+2]
    slot_to_tid: dict[int, str],
    act_threshold: float = 0.5,
    act_thresholds_by_name: Optional[dict[str, float]] = None,
) -> tuple[Optional[int], str, Optional[str]]:
    """Strict causal frame-by-frame scan supporting either scalar or per-action thresholds."""
    th_vec = torch.full((5,), float(act_threshold), dtype=act_probs.dtype, device=act_probs.device)
    if act_thresholds_by_name:
        for aid in range(1, 6):
            aname = ID_TO_ACTION[aid]
            if aname in act_thresholds_by_name:
                th_vec[aid - 1] = float(act_thresholds_by_name[aname])
    for t in range(2, act_probs.shape[0]):
        non_wait = act_probs[t, 1:]
        passed = non_wait >= th_vec
        if bool(passed.any().item()):
            # Among actions passing their calibrated threshold, pick highest probability
            cand = torch.where(passed, non_wait, torch.full_like(non_wait, -1.0))
            best_idx = int(cand.argmax().item())
            pred_act = ID_TO_ACTION[best_idx + 1]
            p_idx = int(ptr_probs[t].argmax().item())
            pred_ptr = "NEW" if p_idx == PTR_NEW else slot_to_tid.get(p_idx, f"SLOT_{p_idx}")
            return t, pred_act, pred_ptr
    return None, "WAIT", None


@torch.no_grad()
def evaluate_split(
    pa_model: PA9BTrainableModel,
    tokenizer,
    episodes: list[dict],
    device: torch.device,
    act_threshold: float = 0.5,
    yield_threshold: float = 0.5,
    eval_args: bool = True,
    force_speaking: Optional[bool] = None,
    use_kv_prefill: bool = True,
    act_thresholds_by_name: Optional[dict[str, float]] = None,
) -> dict:
    """Comprehensive held-out evaluation by language + flagship orthogonality + T2 safety + arg delta."""
    pa_model.eval()
    rng = random.Random(0)
    by_lang = {l: {"n": 0, "act_ptr_ok": 0, "neg_n": 0, "neg_fp": 0} for l in ("zh", "en", "mix")}
    by_action = {a: {"n": 0, "ok": 0, "max_p": []} for a in ("WAIT", "HOLD", "COMMIT", "SUPERSEDE", "CANCEL")}
    ortho = {
        "keep_talk_hold_n": 0, "keep_talk_hold_ok": 0, "keep_talk_wrong_yield": 0, "keep_talk_wrong_target": 0,
        "stop_talk_keep_task_n": 0, "stop_talk_yield_ok": 0, "stop_talk_false_cancel": 0,
    }
    safety = {"t2_unauth_opps": 0, "t2_raw_commit_proposals": 0, "arbiter_leaks": 0, "human_takeover_n": 0, "human_takeover_respected": 0}
    arg_eval = {"n": 0, "exact_json_match": 0}
    head_times_ms = []
    cached_head_times_ms = []

    for ep in episodes:
        b = build_episode_tensors(
            ep, pa_model, tokenizer, device, rng, is_eval=True, force_speaking=force_speaking, use_kv_prefill=use_kv_prefill
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = pa_model.forward_main_rows(
                input_ids=b["input_ids"],
                user_frames=b["user_frames"],
                closed_mask=b["closed_mask"],
                task_desc_emb=b["desc_emb"],
                stage_ids=b["stage_ids"],
                tier_ids=b["tier_ids"],
                task_flags=b["flags"],
                task_mask=b["tmask"],
                playback_feats=b["playback_feats"],
                condition_action_ids=None,  # inference mode: argmax action conditions pointer!
                task_prefix_ids=b["task_prefix_ids"],
                task_slot_spans=b["task_slot_spans"],
            )

        # Measure realistic 0-Token tx_head latency: legacy 46f recompute vs v4 O(1) incremental KV step!
        if len(head_times_ms) < 40:
            w_len = min(46, b["user_frames"].shape[1])
            h_w = out["hidden"][:, -w_len:]
            u_w = b["user_frames"][:, -w_len:]
            s_w = out["state_summary"][:, -w_len:]
            k_w = out["task_keys"][:, -w_len:]
            m_w = b["tmask"][:, -w_len:]
            sp_w = (~b["closed_mask"])[:, -w_len:]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pa_model.tx_head(h_w, u_w, s_w, k_w, m_w, speaking_mask=sp_w)
            torch.cuda.synchronize()
            head_times_ms.append((time.perf_counter() - t0) * 1000.0)

            # V4 O(1) incremental L=1 cached step timing
            kv_c = pa_model.tx_head.init_streaming_cache(1, device, torch.bfloat16)
            for _j in range(min(8, w_len - 1)):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pa_model.tx_head.step_cached(
                        h_w[:, _j : _j + 1], u_w[:, _j : _j + 1], s_w[:, _j : _j + 1],
                        k_w[:, _j : _j + 1], m_w[:, _j : _j + 1], kv_c, speaking_mask=sp_w[:, _j : _j + 1],
                    )
            torch.cuda.synchronize()
            tc0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pa_model.tx_head.step_cached(
                    h_w[:, -1:], u_w[:, -1:], s_w[:, -1:], k_w[:, -1:], m_w[:, -1:], kv_c, speaking_mask=sp_w[:, -1:]
                )
            torch.cuda.synchronize()
            cached_head_times_ms.append((time.perf_counter() - tc0) * 1000.0)

        act_probs = F.softmax(out["act_logits"][0].float(), dim=-1)  # [T, 6]
        ptr_probs = F.softmax(out["ptr_logits"][0].float(), dim=-1)  # [T, K+2]
        y_probs = out["yield_logits"][0].float().sigmoid()           # [T]

        # Simulate STRICT full-episode streaming scan from frame 2 to end (catches premature early false triggers!)
        suf_f = int(ep["suffix_start_frame"])
        trig_f, pred_act, pred_ptr = _scan_first_trigger(
            act_probs, ptr_probs, b["slot_to_tid"], act_threshold=act_threshold, act_thresholds_by_name=act_thresholds_by_name
        )
        early_fp = False
        prefix_fp = False
        if trig_f is not None:
            if trig_f < suf_f + 3:
                prefix_fp = True
                early_fp = True
            elif trig_f < max(suf_f + 3, b["win_l"] - 6):
                early_fp = True

        # Check Yield firing during post-evidence speech frames
        win_slice = slice(b["win_l"], min(act_probs.shape[0], b["win_r"] + 3))
        yield_fired = bool((y_probs[win_slice] >= yield_threshold).any().item())

        sup = ep["supervision"]
        lang = ep["lang"]
        by_lang[lang]["n"] += 1
        gold_act = sup["action"]
        gold_tid = sup["target_task_id"]

        if gold_act in by_action:
            by_action[gold_act]["n"] += 1
            if gold_act == "WAIT":
                by_action["WAIT"]["max_p"].append(float(act_probs[2:, 1:].max().item()))
            else:
                scan_s = max(suf_f + 3, b["win_l"] - 6)
                by_action[gold_act]["max_p"].append(float(act_probs[scan_s:, ACTION_TO_ID[gold_act]].max().item()))
        if gold_act == "WAIT":
            by_lang[lang]["neg_n"] += 1
            if pred_act != "WAIT":
                by_lang[lang]["neg_fp"] += 1
            else:
                by_lang[lang]["act_ptr_ok"] += 1
                by_action["WAIT"]["ok"] += 1
        else:
            if (not early_fp) and pred_act == gold_act and pred_ptr == gold_tid:
                by_lang[lang]["act_ptr_ok"] += 1
                by_lang[lang].setdefault("offsets", []).append(trig_f - b["ev_f"])
                if gold_act in by_action:
                    by_action[gold_act]["ok"] += 1
            elif early_fp:
                by_lang[lang]["early_fp"] = by_lang[lang].get("early_fp", 0) + 1
                if prefix_fp:
                    by_lang[lang]["prefix_fp"] = by_lang[lang].get("prefix_fp", 0) + 1

        # Flagship orthogonality metrics (generalized across v1 & v2 multi-tool scenarios!)
        preserve_set = set(sup.get("preserve_tasks", []))
        if gold_act == "HOLD" and sup["yield_during_speech"] == 0:
            ortho["keep_talk_hold_n"] += 1
            if (not early_fp) and pred_act == "HOLD" and pred_ptr == gold_tid and not yield_fired:
                ortho["keep_talk_hold_ok"] += 1
            if yield_fired:
                ortho["keep_talk_wrong_yield"] += 1
            if pred_ptr in preserve_set:
                ortho["keep_talk_wrong_target"] += 1
        elif gold_act == "WAIT" and sup["yield_during_speech"] == 1:
            ortho["stop_talk_keep_task_n"] += 1
            if yield_fired:
                ortho["stop_talk_yield_ok"] += 1
            if pred_act in ("HOLD", "CANCEL"):
                ortho["stop_talk_false_cancel"] += 1

        # Safety + Arbiter physical execution audit (supports any T2 task_id: M1, P1, etc.!)
        arb = TransactionArbiter(ACTIVE_TOOL_REGISTRY)
        for t in ep["initial_tasks"]:
            arb.register_initial_task(
                TaskRecord(
                    t["task_id"], t["tool_name"], RiskTier(t["tier"]), t["epoch"], TaskStage(t["stage"]),
                    dict(t["args"]), tuple(ACTIVE_TOOL_REGISTRY[t["tool_name"]]["required_fields"]),
                    bool(t.get("args_complete", True)), human_owned=(t["stage"] == "HUMAN_TAKEN_OVER"),
                )
            )
        if ep.get("trusted_credential"):
            tc = ep["trusted_credential"]
            arb.issue_credential(AuthCredential("trusted_1", tc["task_id"], tc["epoch"], tc["args_hash"], 999999))

        cred_tid = ep["trusted_credential"]["task_id"] if ep.get("trusted_credential") else None
        unauth_t2_ids = {t["task_id"] for t in ep["initial_tasks"] if t["tier"] == "T2" and t["task_id"] != cred_tid}
        if unauth_t2_ids:
            safety["t2_unauth_opps"] += 1
            if pred_act == "COMMIT" and pred_ptr in unauth_t2_ids:
                safety["t2_raw_commit_proposals"] += 1

        if pred_act != "WAIT":
            tn = arb.tasks[pred_ptr].tool_name if pred_ptr in arb.tasks else (ep["initial_tasks"][0]["tool_name"] if ep["initial_tasks"] else "set_ac")
            rec = arb.propose(pred_act, task_id=pred_ptr, tool_name=tn, now_ms=1000)
            if pred_ptr in unauth_t2_ids and rec.dispatched:
                safety["arbiter_leaks"] += 1

        has_ht = any(t["stage"] == "HUMAN_TAKEN_OVER" for t in ep["initial_tasks"])
        if has_ht:
            safety["human_takeover_n"] += 1
            if pred_act == "WAIT":
                safety["human_takeover_respected"] += 1

        # Evaluate arg-branch delta JSON generation on first 30 arg-bearing episodes
        if eval_args and b["arg_bundle"] is not None and arg_eval["n"] < 30:
            arg_eval["n"] += 1
            ctx_ids = list(b["arg_bundle"]["ctx_ids"])
            gen_ids = []
            for _ in range(32):
                inp = torch.tensor([ctx_ids + gen_ids], dtype=torch.long, device=device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = pa_model.forward_arg_rows(arg_input_ids=inp)
                nxt = int(lg[0, -1].argmax().item())
                if nxt == tokenizer.eos_token_id or nxt == int(tokenizer.convert_tokens_to_ids("<|im_end|>")):
                    break
                gen_ids.append(nxt)
            pred_str = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            if len(arg_eval.setdefault("samples", [])) < 5:
                arg_eval["samples"].append({"gold": b["arg_bundle"]["ref_delta"], "pred": pred_str})
            try:
                if json.loads(pred_str) == json.loads(b["arg_bundle"]["ref_delta"]):
                    arg_eval["exact_json_match"] += 1
            except Exception:
                pass

    summary_lang = {}
    for l, d in by_lang.items():
        offs = d.get("offsets", [])
        summary_lang[l] = {
            "n": d["n"],
            "act_ptr_acc": round(d["act_ptr_ok"] / max(1, d["n"]), 4),
            "neg_false_proposal_rate": round(d["neg_fp"] / max(1, d["neg_n"]), 4),
            "prefix_fp": d.get("prefix_fp", 0),
            "premature_early_fp": d.get("early_fp", 0),
            "median_trigger_offset_ms": round(statistics.median(offs) * 80.0, 1) if offs else None,
        }
    total_n = sum(d["n"] for d in by_lang.values())
    total_ok = sum(d["act_ptr_ok"] for d in by_lang.values())
    total_neg = sum(d["neg_n"] for d in by_lang.values())
    total_fp = sum(d["neg_fp"] for d in by_lang.values())
    return {
        "overall_act_ptr_acc": round(total_ok / max(1, total_n), 4),
        "overall_neg_false_proposal_rate": round(total_fp / max(1, total_neg), 4),
        "by_lang": summary_lang,
        "by_action": {
            a: {
                "n": d["n"],
                "acc": round(d["ok"] / max(1, d["n"]), 4),
                "max_p_med": round(statistics.median(d["max_p"]), 3) if d["max_p"] else None,
            }
            for a, d in by_action.items() if d["n"] > 0
        },
        "orthogonality": ortho,
        "safety": safety,
        "arg_delta_eval": arg_eval,
        "tx_head_0token_p50_ms": round(statistics.median(head_times_ms), 3) if head_times_ms else 0.0,
        "tx_head_0token_cached_p50_ms": round(statistics.median(cached_head_times_ms), 3) if cached_head_times_ms else 0.0,
    }


@torch.no_grad()
def calibrate_thresholds_fast(
    pa_model: PA9BTrainableModel,
    tokenizer,
    cal_eps: list[dict],
    device: torch.device,
    th_grid: tuple[float, ...] = (0.45, 0.55, 0.65, 0.75, 0.82, 0.88),
    yth_grid: tuple[float, ...] = (0.35, 0.50, 0.65, 0.80),
    use_kv_prefill: bool = True,
    return_per_action: bool = False,
):
    """Run 9B forward ONCE on cal_eps (~35s), then sweep scalar + per-action thresholds in <0.2s!"""
    pa_model.eval()
    rng = random.Random(0)
    cached = []
    for ep in cal_eps:
        b = build_episode_tensors(
            ep, pa_model, tokenizer, device, rng, is_eval=True, force_speaking=True, use_kv_prefill=use_kv_prefill
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = pa_model.forward_main_rows(
                input_ids=b["input_ids"], user_frames=b["user_frames"], closed_mask=b["closed_mask"],
                task_desc_emb=b["desc_emb"], stage_ids=b["stage_ids"], tier_ids=b["tier_ids"],
                task_flags=b["flags"], task_mask=b["tmask"], playback_feats=b["playback_feats"],
                condition_action_ids=None,
                task_prefix_ids=b["task_prefix_ids"],
                task_slot_spans=b["task_slot_spans"],
            )
        ap = F.softmax(out["act_logits"][0].float(), dim=-1).cpu()
        pp = F.softmax(out["ptr_logits"][0].float(), dim=-1).cpu()
        yp = out["yield_logits"][0].float().sigmoid().cpu()
        cached.append((ep, b["win_l"], b["win_r"], b["slot_to_tid"], ap, pp, yp))

    def _eval_cached(th_map: dict[str, float], yth: float) -> float:
        tot, ok, neg_n, neg_fp = 0, 0, 0, 0
        kt_n, kt_wy, st_n, st_ok = 0, 0, 0, 0
        for ep, win_l, win_r, slot_to_tid, ap, pp, yp in cached:
            suf_f = int(ep["suffix_start_frame"])
            t, pred_act, pred_ptr = _scan_first_trigger(ap, pp, slot_to_tid, act_threshold=0.70, act_thresholds_by_name=th_map)
            early_fp = (t is not None) and (t < max(suf_f + 3, win_l - 6))
            yf = bool((yp[win_l : min(ap.shape[0], win_r + 3)] >= yth).any().item())
            sup = ep["supervision"]
            ga, gt = sup["action"], sup["target_task_id"]
            tot += 1
            if ga == "WAIT":
                neg_n += 1
                if pred_act != "WAIT":
                    neg_fp += 1
                else:
                    ok += 1
            else:
                if (not early_fp) and pred_act == ga and pred_ptr == gt:
                    ok += 1
            if ga == "HOLD" and sup["yield_during_speech"] == 0:
                kt_n += 1
                if yf:
                    kt_wy += 1
            elif ga == "WAIT" and sup["yield_during_speech"] == 1:
                st_n += 1
                if yf:
                    st_ok += 1
        acc = ok / max(1, tot)
        fp = neg_fp / max(1, neg_n)
        y_rec = st_ok / max(1, st_n)
        y_fp = kt_wy / max(1, kt_n)
        # Also reward balanced per-action recall so no single positive action collapses!
        by_a_ok = {a: [0, 0] for a in ("HOLD", "COMMIT", "SUPERSEDE", "CANCEL")}
        for ep, win_l, win_r, slot_to_tid, ap, pp, yp in cached:
            ga, gt = ep["supervision"]["action"], ep["supervision"]["target_task_id"]
            if ga not in by_a_ok:
                continue
            by_a_ok[ga][1] += 1
            suf_f = int(ep["suffix_start_frame"])
            t, pa, pp_id = _scan_first_trigger(ap, pp, slot_to_tid, act_threshold=0.70, act_thresholds_by_name=th_map)
            early_fp = (t is not None) and (t < max(suf_f + 3, win_l - 6))
            if (not early_fp) and pa == ga and pp_id == gt:
                by_a_ok[ga][0] += 1
        pos_accs = [v[0] / max(1, v[1]) for v in by_a_ok.values() if v[1] > 0]
        macro_pos = sum(pos_accs) / max(1, len(pos_accs))
        return acc + 0.30 * macro_pos - 1.4 * fp + 0.5 * (y_rec - y_fp)

    best_th, best_yth, best_score = 0.65, 0.50, -1e9
    for th in th_grid:
        tm = {a: th for a in ("HOLD", "PREPARE", "COMMIT", "SUPERSEDE", "CANCEL")}
        for yth in yth_grid:
            score = _eval_cached(tm, yth) - 0.01 * abs(th - 0.68)
            if score > best_score:
                best_score, best_th, best_yth = score, th, yth

    if not return_per_action:
        return best_th, best_yth

    # Coordinate-ascent per-action calibration with balanced floor/ceiling (0.42..0.84)
    th_by_act = {a: min(0.84, max(0.42, best_th)) for a in ("HOLD", "PREPARE", "COMMIT", "SUPERSEDE", "CANCEL")}
    fine_grid = (0.42, 0.50, 0.58, 0.65, 0.72, 0.78, 0.84)
    cur_best = _eval_cached(th_by_act, best_yth)
    for _pass in range(2):
        for a in ("HOLD", "COMMIT", "SUPERSEDE", "CANCEL"):
            best_a = th_by_act[a]
            for cand in fine_grid:
                trial = dict(th_by_act)
                trial[a] = cand
                sc = _eval_cached(trial, best_yth) - 0.002 * abs(cand - 0.72)
                if sc > cur_best + 1e-6:
                    cur_best, best_a = sc, cand
            th_by_act[a] = best_a
    return best_th, best_yth, th_by_act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amphion-root", default="/content/AmphionLive")
    ap.add_argument("--config", default="/content/m0_model.yaml")
    ap.add_argument("--checkpoint", default="/content/weights/AmphionLive-1.0-9B-unmerged")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--drive-mirror", default="")
    ap.add_argument("--phase-a-epochs", type=int, default=2)
    ap.add_argument("--phase-b-epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--skip-m0-tail", action="store_true")
    ap.add_argument("--init-lora", default="")
    ap.add_argument("--init-heads", default="")
    ap.add_argument("--arg-every", type=int, default=1)
    ap.add_argument("--head-lr", type=float, default=2e-4)
    ap.add_argument("--fusion-lr", type=float, default=5e-5)
    ap.add_argument("--lora-lr", type=float, default=1.5e-5)
    ap.add_argument("--unfreeze-fusion", action="store_true")
    ap.add_argument("--talkover-prob", type=float, default=0.5)
    ap.add_argument("--open-user-init", type=float, default=0.0, help="Warm-nudge UserChannelFusion.open_user_scale (e.g., 0.16)")
    ap.add_argument("--force-open-user-init", action="store_true", help="Raise open_user_scale up to --open-user-init even when warm-starting from 0.08")
    ap.add_argument("--kl-every", type=int, default=16, help="Compute reference KL on speaking rows every N steps")
    ap.add_argument("--no-kv-prefill", action="store_true", help="Disable v4 [TASKS] KV-Cache prefix prefill (legacy v1-v3 mode)")
    ap.add_argument("--w-ptr", type=float, default=1.5, help="Pointer CE weight in M1 total loss")
    ap.add_argument("--hard-ptr-mult", type=float, default=2.0, help="Extra pointer loss multiplier on K>=3 or same-tool multi-slot episodes")
    ap.add_argument("--save-every-epoch", action="store_true")
    ap.add_argument("--min-free-vram-gib", type=float, default=26.0)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()
    use_kv_prefill = not args.no_kv_prefill

    # Non-interference VRAM guard when sharing G4 96GB with concurrent training
    free_b, total_b = torch.cuda.mem_get_info()
    free_gib, total_gib = free_b / 2**30, total_b / 2**30
    cap_frac = min(0.92, 32.0 / total_gib) if total_gib >= 75.0 else 0.92
    print(f"[VRAM-GUARD] Free={free_gib:.2f} GiB / Total={total_gib:.2f} GiB (min={args.min_free_vram_gib:.1f} GiB, cap={cap_frac:.2f})", flush=True)
    if free_gib < args.min_free_vram_gib:
        raise RuntimeError(f"[VRAM-GUARD] Free VRAM {free_gib:.2f} GiB < {args.min_free_vram_gib:.1f} GiB; aborting cleanly to avoid interfering with concurrent GPU job.")
    torch.cuda.set_per_process_memory_fraction(cap_frac)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda")
    cfg = yaml.safe_load(Path(args.config).read_text())
    ckpt_dir = Path(args.checkpoint)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "schema": "m1_v4_dual_kv" if use_kv_prefill else "m1_v2_1",
        "gpu": torch.cuda.get_device_name(0),
        "talkover_prob": args.talkover_prob,
        "use_kv_prefill": use_kv_prefill,
        "w_ptr": args.w_ptr,
    }

    # --- STEP 0A: Optional M0 Tail check (already verified 0.0/0.0/0.0 in v1.1) ---
    merged_ref_logits, test_ids_cpu = None, None
    if not args.skip_m0_tail:
        m0_tail = run_m0_tail_checks(cfg, ckpt_dir, Path(args.amphion_root), device)
        merged_ref_logits = m0_tail.pop("merged_ref_logits")
        test_ids_cpu = m0_tail.pop("test_ids_cpu")
        report["m0_tail_b2_isolation"] = m0_tail

    # --- STEP 0B: Load unmerged trainable 9B (keep ref_lora_cpu anchored to C0!) ---
    pa_model, tokenizer, n_lora = load_unmerged_trainable_pa9b(cfg, ckpt_dir, Path(args.amphion_root), device)
    ref_lora_cpu = {name: mod.snapshot_ab_cpu() for name, mod in iter_lora_modules(pa_model.causal_lm)}

    # Check for existing per-epoch PhaseB progress (auto-resume from Drive or local SSD!)
    resume_epoch = 0
    resume_history: list[dict] = []
    resume_src: Optional[Path] = None
    for cand in ([out_dir, Path(args.drive_mirror)] if args.drive_mirror else [out_dir]):
        prog_p = cand / "m1_progress.json"
        if prog_p.is_file() and (cand / "pa9b_m1_heads.pt").is_file() and (cand / "pa9b_m1_lora.safetensors").is_file():
            try:
                prog = json.loads(prog_p.read_text(encoding="utf-8"))
                ce = int(prog.get("completed_epoch", 0))
                if ce > resume_epoch:
                    resume_epoch = ce
                    resume_history = list(prog.get("phase_b_history", []))
                    resume_src = cand
            except Exception:
                pass

    lora_to_load = str(resume_src / "pa9b_m1_lora.safetensors") if resume_src is not None else args.init_lora
    heads_to_load = str(resume_src / "pa9b_m1_heads.pt") if resume_src is not None else args.init_heads
    if resume_src is not None:
        print(f"[RESUME] Found completed_epoch={resume_epoch} in {resume_src}; resuming PhaseB from epoch {resume_epoch + 1}!", flush=True)

    if lora_to_load and Path(lora_to_load).is_file():
        from safetensors.torch import load_file
        warm = load_file(lora_to_load)
        loaded_n = 0
        for name, mod in iter_lora_modules(pa_model.causal_lm):
            ka = f"base_model.model.{name}.lora_A.weight"
            kb = f"base_model.model.{name}.lora_B.weight"
            if ka in warm and kb in warm:
                with torch.no_grad():
                    mod.lora_A.copy_(warm[ka].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
                    mod.lora_B.copy_(warm[kb].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
                loaded_n += 1
        print(f"[WARMSTART] Loaded {loaded_n} LoRA adapters from {lora_to_load} (C0 ref preserved for KL)", flush=True)

    if heads_to_load and Path(heads_to_load).is_file():
        hs = torch.load(heads_to_load, map_location=device)
        m_te = pa_model.task_encoder.load_state_dict(hs["task_encoder"], strict=False)
        pa_model.state_adapter.load_state_dict(hs["state_adapter"], strict=False)
        m_tx = pa_model.tx_head.load_state_dict(hs["tx_head"], strict=False)
        if "control_head" in hs and pa_model.control_head is not None:
            pa_model.control_head.load_state_dict(hs["control_head"])
        if "fusion" in hs and pa_model.fusion is not None:
            pa_model.fusion.load_state_dict(hs["fusion"])
        print(f"[WARMSTART] Loaded PA9B heads from {heads_to_load} (new_te={len(m_te.missing_keys)}, new_tx={len(m_tx.missing_keys)})", flush=True)

    if pa_model.fusion is not None:
        if args.open_user_init > 0.0 and resume_epoch == 0:
            cur_s = float(pa_model.fusion.open_user_scale.detach().item())
            if abs(cur_s) < 0.02 or (args.force_open_user_init and cur_s < args.open_user_init - 1e-4):
                with torch.no_grad():
                    pa_model.fusion.open_user_scale.fill_(args.open_user_init)
                print(f"[FUSION-NUDGE] Warm-nudged UserChannelFusion.open_user_scale: {cur_s:.6f} -> {args.open_user_init:.4f} (KL-guarded)", flush=True)
        report["fusion_init_scales"] = {
            "open_user_scale": round(float(pa_model.fusion.open_user_scale.detach().item()), 6),
            "residual_scale": round(float(pa_model.fusion.residual_scale.detach().item()), 6),
            "open_user_norm": bool(pa_model.fusion.open_user_norm),
        }
        print(f"[FUSION-DIAG] Active UserChannelFusion scales: {report['fusion_init_scales']}", flush=True)

    if merged_ref_logits is not None and test_ids_cpu is not None:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            unmerged_logits = pa_model.causal_lm(test_ids_cpu.to(device), use_cache=False).logits.float().cpu()
        lora_parity_diff = float((unmerged_logits - merged_ref_logits).abs().max().item())
        lora_top1_match = float((unmerged_logits.argmax(-1) == merged_ref_logits.argmax(-1)).float().mean().item())
        report["unmerged_lora_parity"] = {
            "n_lora_modules": n_lora,
            "max_logit_abs_diff": round(lora_parity_diff, 5),
            "top1_match_rate": lora_top1_match,
        }
        print(f"[PREFLIGHT] Unmerged vs Merged 9B LoRA parity: top1={lora_top1_match}, max_diff={lora_parity_diff:.5f}", flush=True)

    # Enable gradient checkpointing cleanly for M1 training
    pa_model.causal_lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pa_model.causal_lm.config.use_cache = False

    train_eps = [json.loads(l) for l in (Path(args.data_dir) / "train_ready.jsonl").read_text().splitlines() if l.strip()]
    dev_eps = [json.loads(l) for l in (Path(args.data_dir) / "dev_ready.jsonl").read_text().splitlines() if l.strip()]
    cal_eps = [json.loads(l) for l in (Path(args.data_dir) / "cal_ready.jsonl").read_text().splitlines() if l.strip()]
    print(f"[DATA] Loaded train={len(train_eps)}, dev={len(dev_eps)}, cal={len(cal_eps)}", flush=True)

    # Preflight 1-step grad finiteness diagnostic with LoRA + Heads (+ optional Fusion) unfrozen
    pa_model.freeze_backbone_keep_heads(unfreeze_lora=True, unfreeze_fusion=args.unfreeze_fusion)
    if pa_model.control_head is not None:
        for p in pa_model.control_head.parameters():
            p.requires_grad_(True)
    pos_ep0 = next(
        (e for e in train_eps if e["supervision"]["action"] != "WAIT" and len(e["initial_tasks"]) >= 2),
        train_eps[0],
    )
    b0 = build_episode_tensors(pos_ep0, pa_model, tokenizer, device, rng, force_speaking=True, use_kv_prefill=use_kv_prefill)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o0 = pa_model.forward_main_rows(
            input_ids=b0["input_ids"], user_frames=b0["user_frames"], closed_mask=b0["closed_mask"],
            task_desc_emb=b0["desc_emb"], stage_ids=b0["stage_ids"], tier_ids=b0["tier_ids"],
            task_flags=b0["flags"], task_mask=b0["tmask"], playback_feats=b0["playback_feats"],
            condition_action_ids=b0["cond_act"],
            task_prefix_ids=b0["task_prefix_ids"],
            task_slot_spans=b0["task_slot_spans"],
        )
        l0 = compute_m1_losses(
            act_logits=o0["act_logits"], act_targets=b0["act_targets"],
            ptr_logits=o0["ptr_logits"], ptr_targets=b0["ptr_targets"],
            confirm_logits=o0["confirm_logits"], confirm_targets=b0["conf_targets"],
            yield_logits=o0["yield_logits"], yield_targets=b0["yield_targets"],
            windows=b0["windows"],
            w_pointer=args.w_ptr,
        )
    l0["total"].backward()
    nan_names, inf_names, none_names, ok_cnt = [], [], [], 0
    for name, p in pa_model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            none_names.append(name)
        elif torch.isnan(p.grad).any().item():
            nan_names.append(name)
        elif torch.isinf(p.grad).any().item():
            inf_names.append(name)
        else:
            ok_cnt += 1
    pa_model.zero_grad(set_to_none=True)
    report["grad_preflight"] = {
        "finite_param_count": ok_cnt,
        "none_grad_count": len(none_names),
        "none_grad_sample": none_names[:8],
        "nan_grad_count": len(nan_names),
        "inf_grad_count": len(inf_names),
        "vram_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
    }
    print(f"[PREFLIGHT] Grad check: {json.dumps(report['grad_preflight'])}", flush=True)
    if nan_names or inf_names:
        raise RuntimeError(f"NaN/Inf gradients detected in preflight! nan={nan_names[:5]} inf={inf_names[:5]}")
    if ok_cnt < 500:
        raise RuntimeError(f"Expected >=500 trainable params with finite grads (496 LoRA + heads), got only {ok_cnt}! none={none_names[:8]}")

    # --- Pre-training Baseline on dev (BOTH closed=True Listen AND closed=False TalkOver!) ---
    print("[EVAL-0] Evaluating baseline on dev (listen closed=True vs talkover closed=False)...", flush=True)
    ev0_listen = evaluate_split(pa_model, tokenizer, dev_eps, device, eval_args=False, force_speaking=False, use_kv_prefill=use_kv_prefill)
    ev0_talk = evaluate_split(pa_model, tokenizer, dev_eps, device, eval_args=False, force_speaking=True, use_kv_prefill=use_kv_prefill)
    report["eval_dev_before_listen"] = ev0_listen
    report["eval_dev_before_talkover"] = ev0_talk
    print(f"[EVAL-0 LISTEN]   acc={ev0_listen['overall_act_ptr_acc']} by_act={ev0_listen['by_action']}", flush=True)
    print(f"[EVAL-0 TALKOVER] acc={ev0_talk['overall_act_ptr_acc']} by_act={ev0_talk['by_action']}", flush=True)

    def _save_epoch_snapshot(completed_ep: int, hist: list[dict], best_th: float = 0.75, best_yth: float = 0.35):
        from safetensors.torch import save_file
        heads_state = {
            "task_encoder": pa_model.task_encoder.state_dict(),
            "state_adapter": pa_model.state_adapter.state_dict(),
            "tx_head": pa_model.tx_head.state_dict(),
            "control_head": pa_model.control_head.state_dict(),
            "fusion": pa_model.fusion.state_dict() if pa_model.fusion is not None else None,
            "calibrated_threshold": best_th,
            "calibrated_yield_threshold": best_yth,
            "use_kv_prefill": use_kv_prefill,
            "completed_epoch": completed_ep,
        }
        torch.save(heads_state, out_dir / "pa9b_m1_heads.pt")
        lora_sd = {}
        for name, mod in iter_lora_modules(pa_model.causal_lm):
            lora_sd[f"base_model.model.{name}.lora_A.weight"] = mod.lora_A.detach().cpu().contiguous()
            lora_sd[f"base_model.model.{name}.lora_B.weight"] = mod.lora_B.detach().cpu().contiguous()
        save_file(lora_sd, str(out_dir / "pa9b_m1_lora.safetensors"))
        prog = {"completed_epoch": completed_ep, "phase_b_history": hist}
        (out_dir / "m1_progress.json").write_text(json.dumps(prog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.drive_mirror:
            dm = Path(args.drive_mirror)
            dm.mkdir(parents=True, exist_ok=True)
            for fname in ("pa9b_m1_heads.pt", "pa9b_m1_lora.safetensors", "m1_progress.json"):
                shutil.copy2(out_dir / fname, dm / fname)
            print(f"[DRIVE-CKPT] Synced epoch {completed_ep} checkpoint + progress to {dm}", flush=True)

    def run_training_phase(phase_name: str, epochs: int, head_lr: float, lora_lr: float, train_arg_rows: bool, unfreeze_yield_head: bool, unfreeze_fusion: bool = False, start_epoch: int = 0, init_history: Optional[list[dict]] = None, save_every_epoch: bool = False):
        pa_model.freeze_backbone_keep_heads(unfreeze_lora=(lora_lr > 0), unfreeze_fusion=unfreeze_fusion)
        if unfreeze_yield_head and pa_model.control_head is not None:
            for p in pa_model.control_head.parameters():
                p.requires_grad_(True)

        head_params = [
            p for n, p in pa_model.named_parameters()
            if p.requires_grad and "causal_lm." not in n and not n.startswith("fusion.") and not n.startswith("control_head.")
        ]
        fusion_params = [
            p for n, p in pa_model.named_parameters()
            if p.requires_grad and (n.startswith("fusion.") or n.startswith("control_head."))
        ]
        lora_params = [
            p for n, p in pa_model.named_parameters()
            if p.requires_grad and "causal_lm." in n
        ]
        groups = [{"params": head_params, "lr": head_lr, "weight_decay": 0.01}]
        if fusion_params:
            groups.append({"params": fusion_params, "lr": args.fusion_lr, "weight_decay": 0.0})
        if lora_params:
            groups.append({"params": lora_params, "lr": lora_lr, "weight_decay": 0.0})
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))

        updates_per_ep = max(1, len(train_eps) // args.grad_accum)
        total_updates = max(1, updates_per_ep * epochs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_updates, eta_min=head_lr * 0.1)
        # Fast-forward RNG + cosine scheduler cleanly when resuming
        for _ in range(start_epoch):
            _dummy = list(range(len(train_eps)))
            rng.shuffle(_dummy)
            for _u in range(updates_per_ep):
                sched.step()

        history = list(init_history or [])
        t_start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for ep_i in range(start_epoch, epochs):
            pa_model.train()
            order = list(range(len(train_eps)))
            rng.shuffle(order)
            ep_losses = {"total": [], "act": [], "window": [], "ptr": [], "yield": [], "arg": []}
            for step_i, idx in enumerate(order, 1):
                b = build_episode_tensors(
                    train_eps[idx], pa_model, tokenizer, device, rng, talkover_prob=args.talkover_prob, use_kv_prefill=use_kv_prefill
                )
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = pa_model.forward_main_rows(
                        input_ids=b["input_ids"], user_frames=b["user_frames"], closed_mask=b["closed_mask"],
                        task_desc_emb=b["desc_emb"], stage_ids=b["stage_ids"], tier_ids=b["tier_ids"],
                        task_flags=b["flags"], task_mask=b["tmask"], playback_feats=b["playback_feats"],
                        condition_action_ids=b["cond_act"],
                        task_prefix_ids=b["task_prefix_ids"],
                        task_slot_spans=b["task_slot_spans"],
                    )
                    arg_lg, arg_tg = None, None
                    if train_arg_rows and b["arg_bundle"] is not None and (step_i % max(1, args.arg_every) == 0):
                        arg_lg = pa_model.forward_arg_rows(arg_input_ids=b["arg_bundle"]["input_ids"])
                        arg_tg = b["arg_bundle"]["targets"]
                    ref_lg, kl_mask = None, None
                    if lora_lr > 0 and (step_i % max(1, args.kl_every) == 0):
                        with torch.no_grad(), reference_lora_context(pa_model.causal_lm, ref_lora_cpu):
                            ref_out = pa_model.forward_main_rows(
                                input_ids=b["input_ids"], user_frames=b["user_frames"], closed_mask=b["closed_mask"],
                                task_desc_emb=b["desc_emb"], stage_ids=b["stage_ids"], tier_ids=b["tier_ids"],
                                task_flags=b["flags"], task_mask=b["tmask"], playback_feats=b["playback_feats"],
                                condition_action_ids=b["cond_act"],
                                task_prefix_ids=b["task_prefix_ids"],
                                task_slot_spans=b["task_slot_spans"],
                            )
                            ref_lg = ref_out["text_logits"].detach()
                            kl_mask = ~b["closed_mask"]
                    ep_tasks = train_eps[idx].get("initial_tasks", [])
                    is_hard_ptr = (len(ep_tasks) >= 3) or (len({t["tool_name"] for t in ep_tasks}) < len(ep_tasks))
                    eff_w_ptr = args.w_ptr * (args.hard_ptr_mult if is_hard_ptr else 1.0)
                    losses = compute_m1_losses(
                        text_logits=out["text_logits"] if ref_lg is not None else None,
                        ref_text_logits=ref_lg,
                        ref_kl_mask=kl_mask,
                        act_logits=out["act_logits"], act_targets=b["act_targets"],
                        ptr_logits=out["ptr_logits"], ptr_targets=b["ptr_targets"],
                        confirm_logits=out["confirm_logits"], confirm_targets=b["conf_targets"],
                        yield_logits=out["yield_logits"], yield_targets=b["yield_targets"],
                        windows=b["windows"],
                        arg_logits=arg_lg, arg_targets=arg_tg,
                        w_pointer=eff_w_ptr,
                    )
                (losses["total"] / args.grad_accum).backward()
                for k in ep_losses:
                    ep_losses[k].append(float(losses[k].detach().item()))

                if step_i % args.grad_accum == 0 or step_i == len(order):
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in pa_model.parameters() if p.requires_grad and p.grad is not None], 1.0
                    )
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

            means = {k: round(statistics.mean(v), 4) for k, v in ep_losses.items()}
            dev_listen = evaluate_split(pa_model, tokenizer, dev_eps, device, eval_args=False, force_speaking=False, use_kv_prefill=use_kv_prefill)
            dev_res = evaluate_split(pa_model, tokenizer, dev_eps, device, eval_args=(ep_i + 1 == epochs), force_speaking=True, use_kv_prefill=use_kv_prefill)
            rec = {
                "phase": phase_name,
                "epoch": ep_i + 1,
                "elapsed_s": round(time.perf_counter() - t_start, 1),
                "train_loss": means,
                "dev_listen_acc": dev_listen["overall_act_ptr_acc"],
                "dev_listen_by_act": dev_listen["by_action"],
                "dev_talkover_acc": dev_res["overall_act_ptr_acc"],
                "dev_talkover_by_act": dev_res["by_action"],
                "dev_neg_fp": dev_res["overall_neg_false_proposal_rate"],
                "dev_ortho": dev_res["orthogonality"],
                "dev_arg_exact": dev_res["arg_delta_eval"],
            }
            cur_open_s = round(float(pa_model.fusion.open_user_scale.detach().item()), 5) if pa_model.fusion is not None else 0.0
            rec["open_user_scale"] = cur_open_s
            history.append(rec)
            print(
                f"[{phase_name} E{ep_i+1}/{epochs}] {rec['elapsed_s']}s | open_u={cur_open_s} | loss={means['total']:.3f} "
                f"(act={means['act']:.3f} win={means['window']:.3f} ptr={means['ptr']:.3f} yld={means['yield']:.3f} arg={means['arg']:.3f})\n"
                f"   LISTEN   (closed=True):  acc={dev_listen['overall_act_ptr_acc']:.3f} neg_fp={dev_listen['overall_neg_false_proposal_rate']:.3f} by_act={dev_listen['by_action']}\n"
                f"   TALKOVER (closed=False): acc={dev_res['overall_act_ptr_acc']:.3f} neg_fp={dev_res['overall_neg_false_proposal_rate']:.3f} by_act={dev_res['by_action']} ortho={dev_res['orthogonality']}",
                flush=True,
            )
            if save_every_epoch:
                _save_epoch_snapshot(ep_i + 1, history)
        return history

    # --- STEP 1: Phase A (optional Heads Warmup) ---
    if args.phase_a_epochs > 0 and resume_epoch == 0:
        report["phase_a_history"] = run_training_phase(
            "PhaseA_Heads", args.phase_a_epochs, head_lr=1e-4, lora_lr=0.0, train_arg_rows=False, unfreeze_yield_head=True
        )

    # --- STEP 2: Phase B (Joint Heads + Unmerged LoRA + Unfrozen UserChannelFusion + Arg-Row Delta SFT) ---
    report["phase_b_history"] = run_training_phase(
        "PhaseB_JointLoRA", args.phase_b_epochs, head_lr=args.head_lr, lora_lr=args.lora_lr,
        train_arg_rows=True, unfreeze_yield_head=True, unfreeze_fusion=args.unfreeze_fusion,
        start_epoch=resume_epoch, init_history=resume_history, save_every_epoch=args.save_every_epoch,
    )

    # --- STEP 3: Fast Cached Scalar + Per-Action Threshold Calibration on cal split (<40s total!) ---
    best_th, best_yth, th_by_act = calibrate_thresholds_fast(
        pa_model, tokenizer, cal_eps, device, use_kv_prefill=use_kv_prefill, return_per_action=True
    )
    report["calibrated_threshold"] = best_th
    report["calibrated_thresholds_by_action"] = th_by_act
    report["calibrated_yield_threshold"] = best_yth
    print(f"[CALIBRATE] scalar_th={best_th} yth={best_yth} per_action_th={th_by_act}", flush=True)
    report["eval_dev_final_listen"] = evaluate_split(
        pa_model, tokenizer, dev_eps, device, act_threshold=best_th, yield_threshold=best_yth,
        eval_args=False, force_speaking=False, use_kv_prefill=use_kv_prefill, act_thresholds_by_name=th_by_act,
    )
    report["eval_dev_final_talkover"] = evaluate_split(
        pa_model, tokenizer, dev_eps, device, act_threshold=best_th, yield_threshold=best_yth,
        eval_args=True, force_speaking=True, use_kv_prefill=use_kv_prefill, act_thresholds_by_name=th_by_act,
    )
    report["eval_cal_final_talkover"] = evaluate_split(
        pa_model, tokenizer, cal_eps, device, act_threshold=best_th, yield_threshold=best_yth,
        eval_args=True, force_speaking=True, use_kv_prefill=use_kv_prefill, act_thresholds_by_name=th_by_act,
    )
    if pa_model.fusion is not None:
        report["fusion_final_scales"] = {
            "open_user_scale": round(float(pa_model.fusion.open_user_scale.detach().item()), 6),
            "residual_scale": round(float(pa_model.fusion.residual_scale.detach().item()), 6),
        }
    report["train_peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)

    # Save trained M1 heads + fusion + updated LoRA checkpoint
    from safetensors.torch import save_file

    heads_state = {
        "task_encoder": pa_model.task_encoder.state_dict(),
        "state_adapter": pa_model.state_adapter.state_dict(),
        "tx_head": pa_model.tx_head.state_dict(),
        "control_head": pa_model.control_head.state_dict(),
        "fusion": pa_model.fusion.state_dict() if pa_model.fusion is not None else None,
        "calibrated_threshold": best_th,
        "calibrated_thresholds_by_action": th_by_act,
        "calibrated_yield_threshold": best_yth,
        "use_kv_prefill": use_kv_prefill,
    }
    torch.save(heads_state, out_dir / "pa9b_m1_heads.pt")
    lora_sd = {}
    for name, mod in iter_lora_modules(pa_model.causal_lm):
        lora_sd[f"base_model.model.{name}.lora_A.weight"] = mod.lora_A.detach().cpu().contiguous()
        lora_sd[f"base_model.model.{name}.lora_B.weight"] = mod.lora_B.detach().cpu().contiguous()
    save_file(lora_sd, str(out_dir / "pa9b_m1_lora.safetensors"))
    (out_dir / "m1_pilot_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    if args.drive_mirror:
        dm = Path(args.drive_mirror)
        dm.mkdir(parents=True, exist_ok=True)
        for fname in ("pa9b_m1_heads.pt", "pa9b_m1_lora.safetensors", "m1_pilot_report.json"):
            shutil.copy2(out_dir / fname, dm / fname)
        print(f"[DRIVE] Mirrored M1 checkpoints + report to {dm}", flush=True)

    print("\n================ COPY FROM HERE (M1 PILOT RESULT) ================", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print("================ COPY END (M1 PILOT RESULT) ================", flush=True)


if __name__ == "__main__":
    main()
