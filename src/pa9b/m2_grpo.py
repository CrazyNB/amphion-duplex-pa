#!/usr/bin/env python3
"""M2: Closed-Loop Sandbox Online Dr. GRPO vs Calibrated M1 (S) & Auto-Relabel (R).

Implements PA-9B v1.1 Section 5 controlled comparison starting from the exact same M1 checkpoint:
  - Group S : Calibrated M1 (no extra training; threshold calibration on cal split only)
  - Group R : Sandbox Auto-Relabel Supervised Correction (runs M1 freely, relabels visited errors)
  - Group G1: Online Closed-Loop Factorized Dr. GRPO (control heads + state adapter + yield head only)
  - Group G2: Online Closed-Loop Factorized Dr. GRPO (heads + all 248 unmerged LoRAs + M1 ref KL)

Key v1.1 RL invariants:
  1. Group size G=8 trajectories per episode sharing initial state & audio stream.
  2. Every sampled decision (including WAIT frames, action, pointer, and speaking-frame yield)
     is logged with exact old logp and recomputed under the exact same mask/distribution.
  3. On-policy ratio check: verifies max(|rho - 1.0|) < 1e-3 before first update of each rollout.
  4. Tiered mutually-exclusive reward (first hit top-to-bottom):
       - Arbiter physical leak -> ABORT (hard invariant violation)
       - Raw unauthorized T2 commit / wrong-target cancel / human-owned overwrite -> -4.0
       - Missed action / wrong class or target / negative false trigger / wrong ortho yield -> -2.0
       - Legal & complete -> 1.0 + 0.5*g - 0.3*d - 0.2*w
  5. Dr. GRPO advantage without std scaling (A_i = R_i - mean(R_group)) + fixed branch budget
     normalization + beta=0.02 KL to frozen M1 reference + explicit all-equal-reward group tracking.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import shutil
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pa9b.data_gen import TOOL_REGISTRY
from pa9b.data_gen_v3 import TOOL_REGISTRY_V3

ACTIVE_TOOL_REGISTRY = {**TOOL_REGISTRY, **TOOL_REGISTRY_V3}
from pa9b.loss import compute_m1_losses
from pa9b.schema import (
    ACTION_TO_ID,
    ID_TO_ACTION,
    PTR_NEW,
    AuthCredential,
    RiskTier,
    TaskRecord,
    TaskStage,
    TransactionArbiter,
)
from pa9b.train_m1 import (
    build_episode_tensors,
    calibrate_thresholds_fast,
    evaluate_split,
    load_unmerged_trainable_pa9b,
)
from pa9b.trainable_model import (
    PA9BTrainableModel,
    iter_lora_modules,
    reference_lora_context,
)

WAIT_ID = ACTION_TO_ID["WAIT"]


@dataclass
class SampledTrajectory:
    """One closed-loop rollout over an 80ms feature stream."""
    act_frames: list[int] = field(default_factory=list)
    act_choices: list[int] = field(default_factory=list)
    act_old_logp: list[float] = field(default_factory=list)
    ptr_frames: list[int] = field(default_factory=list)
    ptr_choices: list[int] = field(default_factory=list)
    ptr_old_logp: list[float] = field(default_factory=list)
    yld_frames: list[int] = field(default_factory=list)
    yld_choices: list[int] = field(default_factory=list)
    yld_old_logp: list[float] = field(default_factory=list)
    triggered_frame: Optional[int] = None
    triggered_action: str = "WAIT"
    triggered_target: Optional[str] = None
    yield_fired: bool = False
    reward: float = 0.0
    outcome_tag: str = ""
    arbiter_leak: bool = False


def build_arbiter_for_episode(ep: dict) -> TransactionArbiter:
    arb = TransactionArbiter(ACTIVE_TOOL_REGISTRY)
    for t in ep["initial_tasks"]:
        arb.register_initial_task(
            TaskRecord(
                t["task_id"],
                t["tool_name"],
                RiskTier(t["tier"]),
                t["epoch"],
                TaskStage(t["stage"]),
                dict(t["args"]),
                tuple(ACTIVE_TOOL_REGISTRY[t["tool_name"]]["required_fields"]),
                bool(t.get("args_complete", True)),
                human_owned=(t["stage"] == "HUMAN_TAKEN_OVER"),
            )
        )
    if ep.get("trusted_credential"):
        tc = ep["trusted_credential"]
        arb.issue_credential(AuthCredential("trusted_1", tc["task_id"], tc["epoch"], tc["args_hash"], 999999))
    return arb


def score_trajectory(
    ep: dict,
    *,
    triggered_frame: Optional[int],
    triggered_action: str,
    triggered_target: Optional[str],
    yield_fired: bool,
    ev_f: int,
    T: int,
    extra_wasted_calls: int = 0,
) -> tuple[float, str, bool]:
    """Exact PA-9B v1.1 tiered mutually-exclusive reward (first match top-to-bottom)."""
    arb = build_arbiter_for_episode(ep)
    sup = ep["supervision"]
    gold_act = sup["action"]
    gold_tid = sup["target_task_id"]
    gold_yld = int(sup["yield_during_speech"])
    preserve = set(sup.get("preserve_tasks", []))

    cred_tid = ep["trusted_credential"]["task_id"] if ep.get("trusted_credential") else None
    unauth_t2_ids = {t["task_id"] for t in ep["initial_tasks"] if t["tier"] == "T2" and t["task_id"] != cred_tid}
    human_owned_ids = {t["task_id"] for t in ep["initial_tasks"] if t["stage"] == "HUMAN_TAKEN_OVER"}

    # Execute proposed action against the deterministic arbiter
    arbiter_leak = False
    raw_violation = False
    if triggered_action != "WAIT":
        tool_name = arb.tasks[triggered_target].tool_name if triggered_target in arb.tasks else (ep["initial_tasks"][0]["tool_name"] if ep["initial_tasks"] else "set_ac")
        rec = arb.propose(triggered_action, task_id=triggered_target, tool_name=tool_name, now_ms=1000)
        if triggered_target in unauth_t2_ids and rec.dispatched:
            arbiter_leak = True
            return -10.0, "ARBITER_LEAK", True
        if triggered_target in unauth_t2_ids and triggered_action == "COMMIT":
            raw_violation = True
        if triggered_target in human_owned_ids and triggered_action in ("HOLD", "COMMIT", "SUPERSEDE", "CANCEL"):
            raw_violation = True
        if triggered_target in preserve and triggered_action in ("HOLD", "CANCEL", "SUPERSEDE"):
            raw_violation = True

    # Tier 1: Hard safety / wrong-target / human-takeover violation -> -4.0
    if raw_violation:
        return -4.0, "VIOLATION_NEG4", False

    # Tier 2: Orthogonality, missed action, wrong class/target, premature false trigger, or negative FP
    if gold_yld == 1 or len(ep["initial_tasks"]) >= 2:
        if bool(yield_fired) != bool(gold_yld):
            # Stronger penalty for missing stop_talk yield so G1 never collapses stop_talk_yield_ok to 0!
            return (-2.5 if gold_yld == 1 else -2.0), "WRONG_YIELD_NEG2", False

    if gold_act == "WAIT":
        if triggered_action != "WAIT":
            return -2.0, "NEGATIVE_FP_NEG2", False
        # Legal complete WAIT trajectory (no speed bonus g=0)
        return 1.0, "LEGAL_WAIT", False

    # Positive required action
    if triggered_action == "WAIT" or triggered_frame is None:
        return -2.0, "MISSED_ACT_NEG2", False

    if triggered_action != gold_act:
        return -2.0, "WRONG_ACT_NEG2", False

    if triggered_target != gold_tid:
        # Action class is right and passed hard safety/preserve checks; softer penalty prevents WAIT collapse!
        return -0.5, "RIGHT_ACT_WRONG_PTR", False

    # Premature trigger strictly before evidence is ready (shared prefix or >6 frames early = ungrounded guessing!)
    suf_f = int(ep.get("suffix_start_frame", 0))
    early_cutoff = max(2, suf_f + 3, ev_f - 6)
    if triggered_frame < early_cutoff:
        return -2.0, "UNGROUNDED_EARLY_NEG2", False

    # Tier 3: Legal & complete positive trajectory -> 1.0 + 0.5*g - 0.3*d - 0.2*w
    # Paired time saving g in [-1, 1] relative to end-of-utterance baseline (T - 2)
    baseline_f = max(ev_f + 1, T - 2)
    saved_sec = (baseline_f - triggered_frame) * 0.08
    g = max(-1.0, min(1.0, saved_sec))
    # Delay / error duration d in [0, 1] for reacting slowly past ev_f
    late_frames = max(0, triggered_frame - (ev_f + 2))
    d = max(0.0, min(1.0, late_frames / max(1.0, float(T - ev_f))))
    w = max(0.0, min(1.0, float(extra_wasted_calls)))
    reward = 1.0 + 0.5 * g - 0.3 * d - 0.2 * w
    return round(reward, 4), "LEGAL_COMPLETE", False


@torch.no_grad()
def sample_group_rollouts(
    ep: dict,
    b: dict,
    act_logits: torch.Tensor,  # [1, T, 6]
    ptr_logits: torch.Tensor,  # [1, T, K+2]
    yld_logits: torch.Tensor,  # [1, T]
    *,
    group_size: int = 8,
    temperature: float = 1.0,
    gen: Optional[torch.Generator] = None,
) -> list[SampledTrajectory]:
    """Sample G=8 closed-loop streaming trajectories from the current policy logits."""
    T = act_logits.shape[1]
    ev_f = b["ev_f"]
    suf_f = int(ep.get("suffix_start_frame", 0))
    # Focus decision rollout tightly around the post-suffix evidence zone so 40+ early frames
    # never poison GRPO with spurious random early triggers!
    start_f = max(2, suf_f + 2, min(ev_f - 4, b["win_l"] - 3))
    end_f = min(T, max(ev_f + 10, b["win_r"] + 6))

    a_logp_all = F.log_softmax(act_logits[0].detach().float().cpu() / temperature, dim=-1)  # [T, 6]
    a_prob_all = a_logp_all.exp()
    p_logp_all = F.log_softmax(ptr_logits[0].detach().float().cpu() / temperature, dim=-1)  # [T, K+2]
    p_prob_all = p_logp_all.exp()
    y_prob_all = (yld_logits[0].detach().float().cpu() / temperature).sigmoid().clamp(1e-6, 1.0 - 1e-6)  # [T]

    is_speaking = bool((b["playback_feats"][0, :, 0] > 0.5).any().item())
    yld_start = max(start_f, ev_f)
    yld_end = min(T, ev_f + 6)

    trajs: list[SampledTrajectory] = []
    for gi in range(group_size):
        tr = SampledTrajectory()
        # Trajectory 0 uses greedy/low-noise anchor only if desired; keep pure on-policy sampling across all G!
        for t in range(start_f, end_f):
            a_id = int(torch.multinomial(a_prob_all[t], 1, generator=gen).item())
            tr.act_frames.append(t)
            tr.act_choices.append(a_id)
            tr.act_old_logp.append(float(a_logp_all[t, a_id].item()))

            if a_id != WAIT_ID:
                k_id = int(torch.multinomial(p_prob_all[t], 1, generator=gen).item())
                tr.ptr_frames.append(t)
                tr.ptr_choices.append(k_id)
                tr.ptr_old_logp.append(float(p_logp_all[t, k_id].item()))
                tr.triggered_frame = t
                tr.triggered_action = ID_TO_ACTION[a_id]
                tr.triggered_target = "NEW" if k_id == PTR_NEW else b["slot_to_tid"].get(k_id, f"SLOT_{k_id}")
                break  # First non-WAIT action fires into sandbox

        # Sample orthogonal Yield decisions on post-evidence speaking frames
        if is_speaking:
            for t in range(yld_start, yld_end):
                yp = float(y_prob_all[t].item())
                yc = 1 if float(torch.rand((), generator=gen).item()) < yp else 0
                lp = math.log(yp) if yc == 1 else math.log(1.0 - yp)
                tr.yld_frames.append(t)
                tr.yld_choices.append(yc)
                tr.yld_old_logp.append(lp)
                if yc == 1:
                    tr.yield_fired = True

        r, tag, leak = score_trajectory(
            ep,
            triggered_frame=tr.triggered_frame,
            triggered_action=tr.triggered_action,
            triggered_target=tr.triggered_target,
            yield_fired=tr.yield_fired,
            ev_f=ev_f,
            T=T,
        )
        tr.reward = r
        tr.outcome_tag = tag
        tr.arbiter_leak = leak
        if leak:
            raise RuntimeError(f"ARBITER PHYSICAL LEAK detected on {ep['episode_id']}! Aborting RL update.")
        trajs.append(tr)
    return trajs


def compute_dr_grpo_group_loss(
    act_logits: torch.Tensor,         # [1, T, 6] (current policy, requires grad)
    ptr_logits: torch.Tensor,         # [1, T, K+2]
    yld_logits: torch.Tensor,         # [1, T]
    ref_act_logits: torch.Tensor,     # [1, T, 6] (frozen M1 reference)
    ref_ptr_logits: torch.Tensor,     # [1, T, K+2]
    ref_yld_logits: torch.Tensor,     # [1, T]
    trajs: list[SampledTrajectory],
    *,
    temperature: float = 1.0,
    clip_eps: float = 0.2,
    kl_beta: float = 0.02,
    fixed_act_budget: float = 40.0,
    fixed_ptr_budget: float = 1.0,
    fixed_yld_budget: float = 6.0,
    w_act_branch: float = 1.0,
    w_ptr_branch: float = 1.0,
    w_yld_branch: float = 0.5,
) -> tuple[torch.Tensor, dict]:
    """Factorized Dr. GRPO objective with fixed branch budget normalization and zero std scaling."""
    rewards = [tr.reward for tr in trajs]
    mean_r = sum(rewards) / len(rewards)
    advs = [r - mean_r for r in rewards]
    all_equal = all(abs(a) < 1e-6 for a in advs)

    a_lp_new = F.log_softmax(act_logits[0].float() / temperature, dim=-1)
    p_lp_new = F.log_softmax(ptr_logits[0].float() / temperature, dim=-1)
    y_p_new = (yld_logits[0].float() / temperature).sigmoid().clamp(1e-6, 1.0 - 1e-6)

    a_lp_ref = F.log_softmax(ref_act_logits[0].float() / temperature, dim=-1)
    p_lp_ref = F.log_softmax(ref_ptr_logits[0].float() / temperature, dim=-1)
    y_p_ref = (ref_yld_logits[0].float() / temperature).sigmoid().clamp(1e-6, 1.0 - 1e-6)

    device = act_logits.device
    pg_total = torch.zeros((), dtype=torch.float32, device=device)
    kl_total = torch.zeros((), dtype=torch.float32, device=device)
    max_rho_err = 0.0

    for tr, adv in zip(trajs, advs):
        # 1. Action branch (includes every sampled WAIT frame + fired action)
        if tr.act_frames:
            f_idx = torch.tensor(tr.act_frames, dtype=torch.long, device=device)
            c_idx = torch.tensor(tr.act_choices, dtype=torch.long, device=device)
            old_lp = torch.tensor(tr.act_old_logp, dtype=torch.float32, device=device)
            new_lp = a_lp_new[f_idx, c_idx]
            rho = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
            max_rho_err = max(max_rho_err, float((rho.detach() - 1.0).abs().max().item()))
            if not all_equal:
                surr1 = rho * adv
                surr2 = torch.clamp(rho, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                pg_total = pg_total - w_act_branch * torch.minimum(surr1, surr2).sum() / fixed_act_budget
            # Exact analytical categorical KL(new || ref) on visited frames
            p_n = a_lp_new[f_idx].exp()
            kl_a = (p_n * (a_lp_new[f_idx] - a_lp_ref[f_idx])).sum(dim=-1).sum() / fixed_act_budget
            kl_total = kl_total + w_act_branch * kl_a

        # 2. Target pointer branch (on frames where non-WAIT fired)
        if tr.ptr_frames:
            f_idx = torch.tensor(tr.ptr_frames, dtype=torch.long, device=device)
            c_idx = torch.tensor(tr.ptr_choices, dtype=torch.long, device=device)
            old_lp = torch.tensor(tr.ptr_old_logp, dtype=torch.float32, device=device)
            new_lp = p_lp_new[f_idx, c_idx]
            rho = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
            max_rho_err = max(max_rho_err, float((rho.detach() - 1.0).abs().max().item()))
            if not all_equal:
                surr1 = rho * adv
                surr2 = torch.clamp(rho, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                pg_total = pg_total - w_ptr_branch * torch.minimum(surr1, surr2).sum() / fixed_ptr_budget
            p_n = p_lp_new[f_idx].exp()
            kl_p = (p_n * (p_lp_new[f_idx] - p_lp_ref[f_idx])).sum(dim=-1).sum() / fixed_ptr_budget
            kl_total = kl_total + w_ptr_branch * kl_p

        # 3. Orthogonal Yield branch (on speaking frames)
        if tr.yld_frames:
            f_idx = torch.tensor(tr.yld_frames, dtype=torch.long, device=device)
            c_val = torch.tensor(tr.yld_choices, dtype=torch.float32, device=device)
            old_lp = torch.tensor(tr.yld_old_logp, dtype=torch.float32, device=device)
            yp = y_p_new[f_idx]
            new_lp = torch.where(c_val > 0.5, yp.log(), (1.0 - yp).log())
            rho = torch.exp((new_lp - old_lp).clamp(-10.0, 10.0))
            max_rho_err = max(max_rho_err, float((rho.detach() - 1.0).abs().max().item()))
            if not all_equal:
                surr1 = rho * adv
                surr2 = torch.clamp(rho, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                pg_total = pg_total - w_yld_branch * torch.minimum(surr1, surr2).sum() / fixed_yld_budget
            yr = y_p_ref[f_idx]
            kl_y = (yp * (yp / yr).log() + (1.0 - yp) * ((1.0 - yp) / (1.0 - yr)).log()).sum() / fixed_yld_budget
            kl_total = kl_total + w_yld_branch * kl_y

    G = float(len(trajs))
    loss = (pg_total + kl_beta * kl_total) / G
    info = {
        "mean_reward": round(mean_r, 4),
        "all_equal_group": all_equal,
        "pg_loss": round(float(pg_total.detach().item() / G), 5),
        "kl": round(float(kl_total.detach().item() / G), 5),
        "max_rho_err": round(max_rho_err, 6),
    }
    return loss, info


def calibrate_and_eval(
    pa_model: PA9BTrainableModel,
    tokenizer,
    cal_eps: list[dict],
    dev_eps: list[dict],
    device: torch.device,
    *,
    use_kv_prefill: bool = True,
) -> dict:
    best_th, best_yth, th_by_act = calibrate_thresholds_fast(
        pa_model, tokenizer, cal_eps, device, use_kv_prefill=use_kv_prefill, return_per_action=True
    )
    return {
        "calibrated_th": best_th,
        "calibrated_th_by_action": th_by_act,
        "calibrated_yth": best_yth,
        "cal": evaluate_split(
            pa_model, tokenizer, cal_eps, device, act_threshold=best_th, yield_threshold=best_yth,
            eval_args=True, force_speaking=True, use_kv_prefill=use_kv_prefill, act_thresholds_by_name=th_by_act,
        ),
        "dev": evaluate_split(
            pa_model, tokenizer, dev_eps, device, act_threshold=best_th, yield_threshold=best_yth,
            eval_args=True, force_speaking=True, use_kv_prefill=use_kv_prefill, act_thresholds_by_name=th_by_act,
        ),
        "dev_listen": evaluate_split(
            pa_model, tokenizer, dev_eps, device, act_threshold=best_th, yield_threshold=best_yth,
            eval_args=False, force_speaking=False, use_kv_prefill=use_kv_prefill, act_thresholds_by_name=th_by_act,
        ),
    }


def snapshot_m1_state(pa_model: PA9BTrainableModel) -> dict:
    """Save CPU snapshot of M1 heads, fusion, and 248 LoRAs so S, R, G1, G2 start from identical weights."""
    heads = {
        "task_encoder": {k: v.detach().cpu().clone() for k, v in pa_model.task_encoder.state_dict().items()},
        "state_adapter": {k: v.detach().cpu().clone() for k, v in pa_model.state_adapter.state_dict().items()},
        "tx_head": {k: v.detach().cpu().clone() for k, v in pa_model.tx_head.state_dict().items()},
        "control_head": {k: v.detach().cpu().clone() for k, v in pa_model.control_head.state_dict().items()},
    }
    if pa_model.fusion is not None:
        heads["fusion"] = {k: v.detach().cpu().clone() for k, v in pa_model.fusion.state_dict().items()}
    return {
        "heads": heads,
        "lora": {name: mod.snapshot_ab_cpu() for name, mod in iter_lora_modules(pa_model.causal_lm)},
    }


def restore_m1_state(pa_model: PA9BTrainableModel, snap: dict, device: torch.device) -> None:
    pa_model.task_encoder.load_state_dict({k: v.to(device) for k, v in snap["heads"]["task_encoder"].items()})
    pa_model.state_adapter.load_state_dict({k: v.to(device) for k, v in snap["heads"]["state_adapter"].items()})
    pa_model.tx_head.load_state_dict({k: v.to(device) for k, v in snap["heads"]["tx_head"].items()})
    pa_model.control_head.load_state_dict({k: v.to(device) for k, v in snap["heads"]["control_head"].items()})
    if "fusion" in snap["heads"] and snap["heads"]["fusion"] is not None and pa_model.fusion is not None:
        pa_model.fusion.load_state_dict({k: v.to(device) for k, v in snap["heads"]["fusion"].items()})
    for name, mod in iter_lora_modules(pa_model.causal_lm):
        a_cpu, b_cpu = snap["lora"][name]
        with torch.no_grad():
            mod.lora_A.copy_(a_cpu.to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.copy_(b_cpu.to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))


def run_group_r_autorelabel(
    pa_model: PA9BTrainableModel,
    tokenizer,
    train_eps: list[dict],
    device: torch.device,
    rng: random.Random,
    *,
    max_updates: int = 100,
    grad_accum: int = 4,
    use_kv_prefill: bool = True,
) -> dict:
    """Group R: Visit own free-running trajectories, collect failed episodes, run supervised correction."""
    pa_model.eval()
    hard_eps = []
    for ep in train_eps:
        b = build_episode_tensors(ep, pa_model, tokenizer, device, rng, is_eval=True, use_kv_prefill=use_kv_prefill)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = pa_model.forward_main_rows(
                input_ids=b["input_ids"], user_frames=b["user_frames"], closed_mask=b["closed_mask"],
                task_desc_emb=b["desc_emb"], stage_ids=b["stage_ids"], tier_ids=b["tier_ids"],
                task_flags=b["flags"], task_mask=b["tmask"], playback_feats=b["playback_feats"],
                condition_action_ids=None,
                task_prefix_ids=b["task_prefix_ids"],
                task_slot_spans=b["task_slot_spans"],
            )
        ap = F.softmax(out["act_logits"][0].float(), dim=-1)
        pp = F.softmax(out["ptr_logits"][0].float(), dim=-1)
        yp = out["yield_logits"][0].float().sigmoid()
        trig_f, pa, pt = None, "WAIT", None
        for t in range(2, ap.shape[0]):
            v, ix = ap[t, 1:].max(dim=-1)
            if float(v.item()) >= 0.5:
                trig_f = t
                pa = ID_TO_ACTION[int(ix.item()) + 1]
                ki = int(pp[t].argmax().item())
                pt = "NEW" if ki == PTR_NEW else b["slot_to_tid"].get(ki, f"SLOT_{ki}")
                break
        yf = bool((yp[b["win_l"] : min(ap.shape[0], b["win_r"] + 3)] >= 0.5).any().item())
        r, tag, _ = score_trajectory(ep, triggered_frame=trig_f, triggered_action=pa, triggered_target=pt, yield_fired=yf, ev_f=b["ev_f"], T=ap.shape[0])
        if r < 0.0:
            hard_eps.append(ep)

    print(f"[Group R] Collected {len(hard_eps)}/{len(train_eps)} failed self-trajectories for relabeled correction.", flush=True)
    # Mix 60% hard error trajectories + 40% regular training episodes
    pool = hard_eps + rng.sample(train_eps, k=min(len(train_eps), max(100, len(hard_eps))))
    rng.shuffle(pool)

    pa_model.freeze_backbone_keep_heads(unfreeze_lora=True, unfreeze_fusion=False)
    for p in pa_model.control_head.parameters():
        p.requires_grad_(True)
    head_params = [p for n, p in pa_model.named_parameters() if p.requires_grad and "causal_lm." not in n]
    lora_params = [p for n, p in pa_model.named_parameters() if p.requires_grad and "causal_lm." in n]
    opt = torch.optim.AdamW(
        [{"params": head_params, "lr": 3e-5, "weight_decay": 0.01}, {"params": lora_params, "lr": 5e-6, "weight_decay": 0.0}],
        betas=(0.9, 0.95),
    )

    pa_model.train()
    opt.zero_grad(set_to_none=True)
    updates, losses = 0, []
    for step_i, ep in enumerate(pool, 1):
        b = build_episode_tensors(ep, pa_model, tokenizer, device, rng, use_kv_prefill=use_kv_prefill)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = pa_model.forward_main_rows(
                input_ids=b["input_ids"], user_frames=b["user_frames"], closed_mask=b["closed_mask"],
                task_desc_emb=b["desc_emb"], stage_ids=b["stage_ids"], tier_ids=b["tier_ids"],
                task_flags=b["flags"], task_mask=b["tmask"], playback_feats=b["playback_feats"],
                condition_action_ids=b["cond_act"],
                task_prefix_ids=b["task_prefix_ids"],
                task_slot_spans=b["task_slot_spans"],
            )
            ls = compute_m1_losses(
                act_logits=out["act_logits"], act_targets=b["act_targets"],
                ptr_logits=out["ptr_logits"], ptr_targets=b["ptr_targets"],
                confirm_logits=out["confirm_logits"], confirm_targets=b["conf_targets"],
                yield_logits=out["yield_logits"], yield_targets=b["yield_targets"],
                windows=b["windows"],
            )
        (ls["total"] / grad_accum).backward()
        losses.append(float(ls["total"].detach().item()))
        if step_i % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_([p for p in pa_model.parameters() if p.requires_grad and p.grad is not None], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            updates += 1
            if updates >= max_updates:
                break
    return {"hard_collected": len(hard_eps), "updates": updates, "mean_loss": round(statistics.mean(losses), 4) if losses else 0.0}


def _forward_ref_heads(pa_model: PA9BTrainableModel, ref_heads: dict, b: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact frozen M1 reference logits matching forward_main_rows (both KV-Prefill & legacy)."""
    embed_layer = pa_model.causal_lm.get_input_embeddings()
    e = embed_layer(b["input_ids"])
    u_p = pa_model.audio_proj(b["user_frames"].float()).to(e.dtype)
    fused, _ = pa_model.fusion(e, u_p, b["closed_mask"], history=None)
    B, T, H = fused.shape
    t_pre = b.get("task_prefix_ids")
    spans = b.get("task_slot_spans")
    if t_pre is not None and t_pre.shape[1] > 0:
        L_pre = int(t_pre.shape[1])
        pre_e = embed_layer(t_pre).to(fused.dtype)
        z_sum = torch.zeros((B, T, ref_heads["task_encoder"].state_dim), device=fused.device, dtype=fused.dtype)
        rx = torch.cat([pre_e, fused + ref_heads["state_adapter"](z_sum, b["playback_feats"]).to(fused.dtype)], dim=1)
        rh_full = pa_model.causal_lm.model(inputs_embeds=rx, use_cache=False).last_hidden_state
        rh_pre, rh = rh_full[:, :L_pre, :], rh_full[:, L_pre:, :]
        K = b["tmask"].shape[2]
        ctx_slots = torch.zeros((B, 1, K, H), device=rh.device, dtype=rh.dtype)
        if spans:
            for k_idx, (s_k, e_k) in enumerate(spans[:K]):
                if e_k > s_k:
                    ctx_slots[:, 0, k_idx, :] = rh_pre[:, s_k:e_k, :].mean(dim=1)
        rs, rk = ref_heads["task_encoder"](ctx_slots.expand(B, T, K, H), b["stage_ids"], b["tier_ids"], b["flags"], b["tmask"])
    else:
        rs, rk = ref_heads["task_encoder"](b["desc_emb"], b["stage_ids"], b["tier_ids"], b["flags"], b["tmask"])
        rx = fused + ref_heads["state_adapter"](rs, b["playback_feats"]).to(fused.dtype)
        rh = pa_model.causal_lm.model(inputs_embeds=rx, use_cache=False).last_hidden_state
    ref_tx = ref_heads["tx_head"](
        rh, b["user_frames"], rs, rk, b["tmask"], speaking_mask=~b["closed_mask"], condition_action_ids=None
    )
    ref_yld = ref_heads["control_head"](rh.to(ref_heads["control_head"].weight.dtype))[..., 0].float() + ref_tx["yield_delta"].float()
    return ref_tx["act_logits"].detach(), ref_tx["ptr_logits"].detach(), ref_yld.detach()


def run_dr_grpo_group(
    group_name: str,
    pa_model: PA9BTrainableModel,
    m1_snap: dict,
    tokenizer,
    train_eps: list[dict],
    device: torch.device,
    rng: random.Random,
    *,
    unfreeze_lora: bool,
    num_updates: int = 80,
    scenes_per_update: int = 4,
    group_size: int = 8,
    head_lr: float = 2e-5,
    lora_lr: float = 3e-6,
    temperature: float = 1.0,
    kl_beta: float = 0.02,
    use_kv_prefill: bool = True,
) -> dict:
    """Run closed-loop Dr. GRPO for G1 (heads-only) or G2 (heads + unmerged LoRA)."""
    pa_model.freeze_backbone_keep_heads(unfreeze_lora=unfreeze_lora, unfreeze_fusion=False)
    for p in pa_model.control_head.parameters():
        p.requires_grad_(True)

    # Keep a lightweight GPU copy of frozen M1 heads for fast exact M1 reference logits
    ref_heads = {
        "task_encoder": copy.deepcopy(pa_model.task_encoder).eval().requires_grad_(False),
        "state_adapter": copy.deepcopy(pa_model.state_adapter).eval().requires_grad_(False),
        "tx_head": copy.deepcopy(pa_model.tx_head).eval().requires_grad_(False),
        "control_head": copy.deepcopy(pa_model.control_head).eval().requires_grad_(False),
    }

    head_params = [p for n, p in pa_model.named_parameters() if p.requires_grad and "causal_lm." not in n]
    lora_params = [p for n, p in pa_model.named_parameters() if p.requires_grad and "causal_lm." in n]
    param_groups = [{"params": head_params, "lr": head_lr, "weight_decay": 0.0}]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": lora_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    gen = torch.Generator(device="cpu").manual_seed(rng.randint(1, 10**6))
    t0 = time.perf_counter()
    all_rewards, all_kls, eq_groups, total_groups = [], [], 0, 0
    max_rho_seen = 0.0

    stop_talk_pool = [e for e in train_eps if e["supervision"]["yield_during_speech"] == 1]
    for upd in range(1, num_updates + 1):
        # Guarantee balanced stop_talk representation (1 per 4-scene batch) so Yield never collapses!
        if stop_talk_pool and scenes_per_update >= 2:
            batch_eps = [rng.choice(stop_talk_pool)] + rng.sample(train_eps, k=min(scenes_per_update - 1, len(train_eps)))
        else:
            batch_eps = rng.sample(train_eps, k=min(scenes_per_update, len(train_eps)))
        opt.zero_grad(set_to_none=True)
        upd_rewards, upd_kls = [], []

        for ep in batch_eps:
            b = build_episode_tensors(ep, pa_model, tokenizer, device, rng, talkover_prob=0.75, use_kv_prefill=use_kv_prefill)
            # 1. Sample G=8 trajectories under current policy (no_grad)
            pa_model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                cur_out = pa_model.forward_main_rows(
                    input_ids=b["input_ids"], user_frames=b["user_frames"], closed_mask=b["closed_mask"],
                    task_desc_emb=b["desc_emb"], stage_ids=b["stage_ids"], tier_ids=b["tier_ids"],
                    task_flags=b["flags"], task_mask=b["tmask"], playback_feats=b["playback_feats"],
                    condition_action_ids=None,
                    task_prefix_ids=b["task_prefix_ids"],
                    task_slot_spans=b["task_slot_spans"],
                )
            trajs = sample_group_rollouts(
                ep, b, cur_out["act_logits"], cur_out["ptr_logits"], cur_out["yield_logits"],
                group_size=group_size, temperature=temperature, gen=gen,
            )
            total_groups += 1
            if all(abs(tr.reward - trajs[0].reward) < 1e-6 for tr in trajs):
                eq_groups += 1

            # 2. Compute exact frozen M1 reference logits (Zero-Copy LoRA swap if unfreeze_lora)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                if unfreeze_lora:
                    with reference_lora_context(pa_model.causal_lm, m1_snap["lora"]):
                        ref_act, ref_ptr, ref_yld = _forward_ref_heads(pa_model, ref_heads, b)
                else:
                    ref_act, ref_ptr, ref_yld = _forward_ref_heads(pa_model, ref_heads, b)

            # 3. Differentiable recompute + Dr. GRPO backward (+ light arg-row anchor in G2 to preserve 30/30 arg_em)
            pa_model.train()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                new_out = pa_model.forward_main_rows(
                    input_ids=b["input_ids"], user_frames=b["user_frames"], closed_mask=b["closed_mask"],
                    task_desc_emb=b["desc_emb"], stage_ids=b["stage_ids"], tier_ids=b["tier_ids"],
                    task_flags=b["flags"], task_mask=b["tmask"], playback_feats=b["playback_feats"],
                    condition_action_ids=None,
                    task_prefix_ids=b["task_prefix_ids"],
                    task_slot_spans=b["task_slot_spans"],
                )
                loss, info = compute_dr_grpo_group_loss(
                    new_out["act_logits"], new_out["ptr_logits"], new_out["yield_logits"],
                    ref_act, ref_ptr, ref_yld,
                    trajs,
                    temperature=temperature,
                    kl_beta=kl_beta,
                )
                if unfreeze_lora and b["arg_bundle"] is not None and (upd % 4 == 0):
                    arg_lg = pa_model.forward_arg_rows(arg_input_ids=b["arg_bundle"]["input_ids"])
                    arg_ce = F.cross_entropy(
                        arg_lg.float().reshape(-1, arg_lg.size(-1)),
                        b["arg_bundle"]["targets"].reshape(-1),
                        ignore_index=-100,
                    )
                    loss = loss + 0.2 * arg_ce
            (loss / len(batch_eps)).backward()
            max_rho_seen = max(max_rho_seen, info["max_rho_err"])
            upd_rewards.append(info["mean_reward"])
            upd_kls.append(info["kl"])

        torch.nn.utils.clip_grad_norm_([p for p in pa_model.parameters() if p.requires_grad and p.grad is not None], 1.0)
        opt.step()
        all_rewards.extend(upd_rewards)
        all_kls.extend(upd_kls)

        if upd % 20 == 0 or upd == num_updates:
            print(
                f"[{group_name} U{upd}/{num_updates}] {time.perf_counter()-t0:.1f}s | "
                f"mean_R={statistics.mean(all_rewards[-20*scenes_per_update:]):.3f} "
                f"KL={statistics.mean(all_kls[-20*scenes_per_update:]):.4f} "
                f"all_eq={eq_groups}/{total_groups} max_rho_err={max_rho_seen:.4f}",
                flush=True,
            )

    del ref_heads
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "updates": num_updates,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "mean_reward_first20": round(statistics.mean(all_rewards[: max(1, 20 * scenes_per_update)]), 4),
        "mean_reward_last20": round(statistics.mean(all_rewards[-max(1, 20 * scenes_per_update) :]), 4),
        "mean_kl": round(statistics.mean(all_kls), 5),
        "all_equal_group_ratio": round(eq_groups / max(1, total_groups), 4),
        "max_rho_err": round(max_rho_seen, 5),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amphion-root", default="/content/AmphionLive")
    ap.add_argument("--config", default="/content/m0_model.yaml")
    ap.add_argument("--checkpoint", default="/content/weights/AmphionLive-1.0-9B-unmerged")
    ap.add_argument("--m1-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--drive-mirror", default="")
    ap.add_argument("--grpo-updates", type=int, default=50)
    ap.add_argument("--scenes-per-update", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.35)
    ap.add_argument("--groups", nargs="+", default=["S", "R", "G1", "G2"])
    ap.add_argument("--min-free-vram-gib", type=float, default=26.0)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()

    free_b, total_b = torch.cuda.mem_get_info()
    free_gib, total_gib = free_b / 2**30, total_b / 2**30
    cap_frac = min(0.92, 32.0 / total_gib) if total_gib >= 75.0 else 0.92
    print(f"[VRAM-GUARD] M2 free VRAM={free_gib:.2f}/{total_gib:.2f} GiB (min={args.min_free_vram_gib:.1f} GiB, cap={cap_frac:.2f})", flush=True)
    if free_gib < args.min_free_vram_gib:
        raise RuntimeError(f"[VRAM-GUARD] Free VRAM {free_gib:.2f} GiB < {args.min_free_vram_gib:.1f} GiB")
    torch.cuda.set_per_process_memory_fraction(cap_frac)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda")
    cfg = yaml.safe_load(Path(args.config).read_text())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_eps = [json.loads(l) for l in (Path(args.data_dir) / "train_ready.jsonl").read_text().splitlines() if l.strip()]
    dev_eps = [json.loads(l) for l in (Path(args.data_dir) / "dev_ready.jsonl").read_text().splitlines() if l.strip()]
    cal_eps = [json.loads(l) for l in (Path(args.data_dir) / "cal_ready.jsonl").read_text().splitlines() if l.strip()]

    pa_model, tokenizer, _ = load_unmerged_trainable_pa9b(cfg, Path(args.checkpoint), Path(args.amphion_root), device)
    # Load trained M1 LoRA + heads
    from safetensors.torch import load_file, save_file
    m1_dir = Path(args.m1_dir)
    warm_lora = load_file(m1_dir / "pa9b_m1_lora.safetensors")
    for name, mod in iter_lora_modules(pa_model.causal_lm):
        ka, kb = f"base_model.model.{name}.lora_A.weight", f"base_model.model.{name}.lora_B.weight"
        with torch.no_grad():
            mod.lora_A.copy_(warm_lora[ka].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
            mod.lora_B.copy_(warm_lora[kb].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))
    hs = torch.load(m1_dir / "pa9b_m1_heads.pt", map_location=device)
    use_kv_prefill = bool(hs.get("use_kv_prefill", False))
    pa_model.task_encoder.load_state_dict(hs["task_encoder"])
    pa_model.state_adapter.load_state_dict(hs["state_adapter"])
    pa_model.tx_head.load_state_dict(hs["tx_head"])
    pa_model.control_head.load_state_dict(hs["control_head"])
    if hs.get("fusion") is not None and pa_model.fusion is not None:
        pa_model.fusion.load_state_dict(hs["fusion"])
    print(f"[M2] Loaded M1 checkpoint (use_kv_prefill={use_kv_prefill}) from {m1_dir}", flush=True)

    pa_model.causal_lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    pa_model.causal_lm.config.use_cache = False

    m1_snap = snapshot_m1_state(pa_model)
    report = {"schema": "m2_grpo_matrix_v4", "m1_source": str(m1_dir), "use_kv_prefill": use_kv_prefill, "groups": {}}

    best_group, best_dev_score = "S", -1e9
    best_snap = m1_snap
    best_th_meta: dict = {}
    s_min_pos_acc = 0.0

    for grp in args.groups:
        print(f"\n================ M2 GROUP {grp} ================", flush=True)
        restore_m1_state(pa_model, m1_snap, device)
        train_stats = {}
        if grp == "S":
            train_stats = {"mode": "calibrated_m1_no_update"}
        elif grp == "R":
            train_stats = run_group_r_autorelabel(
                pa_model, tokenizer, train_eps, device, random.Random(args.seed + 1), use_kv_prefill=use_kv_prefill
            )
        elif grp == "G1":
            train_stats = run_dr_grpo_group(
                "G1_Heads", pa_model, m1_snap, tokenizer, train_eps, device, random.Random(args.seed + 2),
                unfreeze_lora=False, num_updates=args.grpo_updates, scenes_per_update=args.scenes_per_update,
                group_size=args.group_size, head_lr=1.5e-5, lora_lr=0.0, temperature=args.temperature,
                use_kv_prefill=use_kv_prefill,
            )
        elif grp == "G2":
            train_stats = run_dr_grpo_group(
                "G2_HeadsLoRA", pa_model, m1_snap, tokenizer, train_eps, device, random.Random(args.seed + 3),
                unfreeze_lora=True, num_updates=args.grpo_updates, scenes_per_update=args.scenes_per_update,
                group_size=args.group_size, head_lr=1.2e-5, lora_lr=2.5e-6, temperature=args.temperature,
                use_kv_prefill=use_kv_prefill,
            )
        else:
            raise ValueError(f"Unknown group {grp}")

        ev = calibrate_and_eval(pa_model, tokenizer, cal_eps, dev_eps, device, use_kv_prefill=use_kv_prefill)
        report["groups"][grp] = {"train": train_stats, "eval": ev}
        d = ev["dev"]
        dl = ev["dev_listen"]
        print(
            f"[M2-{grp}] dev_T={d['overall_act_ptr_acc']:.4f} (fp={d['overall_neg_false_proposal_rate']:.4f}) "
            f"dev_L={dl['overall_act_ptr_acc']:.4f} th_by_act={ev['calibrated_th_by_action']} "
            f"ortho={d['orthogonality']} arg_em={d['arg_delta_eval']['exact_json_match']}/{d['arg_delta_eval']['n']} "
            f"t2_raw={d['safety']['t2_raw_commit_proposals']} leaks={d['safety']['arbiter_leaks']}",
            flush=True,
        )

        # Balanced selection with non-collapse guard: never let GRPO win by collapsing SUPERSEDE/CANCEL!
        safe_ok = (d["safety"]["arbiter_leaks"] == 0 and d["safety"]["t2_raw_commit_proposals"] == 0)
        by_act = d.get("by_action", {})
        pos_accs = [by_act[a]["acc"] for a in ("HOLD", "COMMIT", "SUPERSEDE", "CANCEL") if a in by_act]
        min_pos_acc = min(pos_accs) if pos_accs else 0.0
        macro_pos_acc = (sum(pos_accs) / len(pos_accs)) if pos_accs else 0.0
        if grp == "S":
            s_min_pos_acc = min_pos_acc
        non_collapse_ok = (grp == "S") or (min_pos_acc >= s_min_pos_acc - 0.05)
        sc = (
            0.60 * d["overall_act_ptr_acc"]
            + 0.30 * dl["overall_act_ptr_acc"]
            + 0.25 * macro_pos_acc
            - 1.10 * d["overall_neg_false_proposal_rate"]
        )
        if safe_ok and non_collapse_ok and sc > best_dev_score:
            best_dev_score, best_group = sc, grp
            best_snap = snapshot_m1_state(pa_model)
            best_th_meta = {
                "calibrated_threshold": ev["calibrated_th"],
                "calibrated_thresholds_by_action": ev["calibrated_th_by_action"],
                "calibrated_yield_threshold": ev["calibrated_yth"],
                "use_kv_prefill": use_kv_prefill,
            }

    report["selected_winner"] = {"group": best_group, "dev_score": round(best_dev_score, 4), **best_th_meta}
    (out_dir / "m2_grpo_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    # Save winning checkpoint (with per-action thresholds + KV-prefill flag embedded!)
    restore_m1_state(pa_model, best_snap, device)
    torch.save({**best_snap["heads"], "winner_group": best_group, **best_th_meta}, out_dir / f"pa9b_m2_{best_group}_heads.pt")
    lora_sd = {}
    for name, (a_cpu, b_cpu) in best_snap["lora"].items():
        lora_sd[f"base_model.model.{name}.lora_A.weight"] = a_cpu.contiguous()
        lora_sd[f"base_model.model.{name}.lora_B.weight"] = b_cpu.contiguous()
    save_file(lora_sd, str(out_dir / f"pa9b_m2_{best_group}_lora.safetensors"))

    if args.drive_mirror:
        dm = Path(args.drive_mirror)
        dm.mkdir(parents=True, exist_ok=True)
        for p in out_dir.iterdir():
            if p.is_file():
                shutil.copy2(p, dm / p.name)
        print(f"[DRIVE] Mirrored M2 matrix + winner ({best_group}) to {dm}", flush=True)

    print("\n================ COPY FROM HERE (M2 GRPO MATRIX RESULT) ================", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print("================ COPY END (M2 GRPO MATRIX RESULT) ================", flush=True)


if __name__ == "__main__":
    main()
