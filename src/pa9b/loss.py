"""4-group M1 training objective with exact Window Likelihood (PA-9B v1.1 Section 4).

Four balanced objective groups (default weight 1.0 each):
  1. Speech Retention: text CE (listening PAD weight 0.05) + speech-only yield BCE + ref KL
  2. Transaction Timing: frame-level 6-way action CE + Window Likelihood over acceptable [l..r]
  3. Target Selection: conditional pointer CE (masked inside joint windows to prevent double counting)
  4. Parameter Delta: independent replay arg-row CE (autonomous delta tokens only)
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from pa9b.schema import ACTION_TO_ID

WAIT_ID = ACTION_TO_ID["WAIT"]


def window_likelihood_loss(
    act_logits: torch.Tensor,          # [B, T, 6]
    ptr_logits: torch.Tensor,          # [B, T, K+2]
    windows: list[dict],               # list of {batch_idx, b, l, r, valid_pairs: [(a, ptr_idx), ...]}
    eps: float = 1e-8,
) -> torch.Tensor:
    """Exact log-domain Window Likelihood over acceptable action+pointer windows.

    For each single-event window starting wait at b with acceptable interval [l, r]:
        P = sum_{t=l..r} [ prod_{s=b..t-1} p_s(WAIT) * sum_{(a,k) in G_t} p_t(a) * p_t(k | a) ]
        L = -log(max(P, eps))
    For pure negative windows (valid_pairs empty):
        P = prod_{s=b..r} p_s(WAIT)
    Computed in FP32 via logsumexp for numerical stability.
    """
    if not windows:
        return act_logits.new_zeros((), dtype=torch.float32)

    log_p_act = F.log_softmax(act_logits.float(), dim=-1)  # [B, T, 6]
    log_p_ptr = F.log_softmax(ptr_logits.float(), dim=-1)  # [B, T, K+2]
    losses = []

    for w in windows:
        bi = int(w["batch_idx"])
        b = int(w["b"])
        l = int(w["l"])
        r = int(w["r"])
        pairs = w.get("valid_pairs", [])
        if r < l or l < b:
            continue

        # Cumulative sum of log p_s(WAIT) for s in [b .. r]
        wait_lp = log_p_act[bi, b : r + 1, WAIT_ID]  # [r - b + 1]
        if not pairs:
            # Pure negative window: survival probability of waiting through r
            losses.append(-wait_lp.sum())
            continue

        # prefix_wait[offset] = sum_{s=b..b+offset-1} log p_s(WAIT)
        zero = wait_lp.new_zeros((1,))
        prefix_wait = torch.cat([zero, torch.cumsum(wait_lp[:-1], dim=0)], dim=0)  # [r - b + 1]

        frame_terms = []
        for t in range(l, r + 1):
            wait_before = prefix_wait[t - b]
            pair_lps = []
            for a_id, k_id in pairs:
                if k_id is None or k_id < 0:
                    pair_lps.append(log_p_act[bi, t, a_id])
                else:
                    pair_lps.append(log_p_act[bi, t, a_id] + log_p_ptr[bi, t, k_id])
            event_lp = torch.logsumexp(torch.stack(pair_lps), dim=0)
            frame_terms.append(wait_before + event_lp)

        log_prob = torch.logsumexp(torch.stack(frame_terms), dim=0)
        # Clamp floor smoothly in log space
        min_lp = torch.tensor(float(torch.log(torch.tensor(eps))), device=log_prob.device, dtype=log_prob.dtype)
        losses.append(-torch.maximum(log_prob, min_lp))

    if not losses:
        return act_logits.new_zeros((), dtype=torch.float32)
    return torch.stack(losses).mean()


def compute_m1_losses(
    *,
    # Group 1: Speech retention
    text_logits: Optional[torch.Tensor] = None,        # [B, T, V]
    text_targets: Optional[torch.Tensor] = None,       # [B, T] (-100 ignored)
    text_weights: Optional[torch.Tensor] = None,       # [B, T] (0.05 for listening PAD, 1.0 for speech, 0 pad)
    yield_logits: Optional[torch.Tensor] = None,       # [B, T]
    yield_targets: Optional[torch.Tensor] = None,      # [B, T] float (-1 ignored)
    ref_text_logits: Optional[torch.Tensor] = None,    # [B, T, V] frozen C0 reference
    ref_kl_mask: Optional[torch.Tensor] = None,        # [B, T] bool
    # Group 2 & 3: Transaction timing + pointer
    act_logits: Optional[torch.Tensor] = None,         # [B, T, 6]
    act_targets: Optional[torch.Tensor] = None,        # [B, T] (-100 ignored, disabled inside window)
    ptr_logits: Optional[torch.Tensor] = None,         # [B, T, K+2]
    ptr_targets: Optional[torch.Tensor] = None,        # [B, T] (-100 ignored)
    confirm_logits: Optional[torch.Tensor] = None,     # [B, T, 4]
    confirm_targets: Optional[torch.Tensor] = None,    # [B, T] (-100 ignored)
    windows: Optional[list[dict]] = None,
    # Group 4: Independent arg-row parameter delta
    arg_logits: Optional[torch.Tensor] = None,         # [B_arg, T_arg, V]
    arg_targets: Optional[torch.Tensor] = None,        # [B_arg, T_arg] (-100 for prefix & forced tokens)
    # Weights (4 equal groups = 1.0 each)
    w_speech: float = 1.0,
    w_timing: float = 1.0,
    w_pointer: float = 1.0,
    w_arg: float = 1.0,
    w_window_sub: float = 0.5,
    w_confirm_sub: float = 0.3,
    w_kl_sub: float = 0.2,
) -> dict[str, torch.Tensor]:
    device = (act_logits if act_logits is not None else text_logits).device
    zero = torch.zeros((), dtype=torch.float32, device=device)

    # 1. Speech retention
    l_text = zero
    if text_logits is not None and text_targets is not None:
        valid = text_targets != -100
        if valid.any():
            per_tok = F.cross_entropy(
                text_logits.float().reshape(-1, text_logits.size(-1)),
                text_targets.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view_as(text_targets)
            if text_weights is not None:
                w = text_weights.float() * valid.float()
                denom = w.sum().clamp_min(1e-6)
                l_text = (per_tok * w).sum() / denom
            else:
                l_text = per_tok[valid].mean()

    l_yield = zero
    if yield_logits is not None and yield_targets is not None:
        ymask = yield_targets >= 0
        if ymask.any():
            pw = torch.tensor([6.0], device=device, dtype=torch.float32)
            l_yield = F.binary_cross_entropy_with_logits(
                yield_logits.float()[ymask], yield_targets.float()[ymask], pos_weight=pw
            )

    l_kl = zero
    if ref_text_logits is not None and text_logits is not None and ref_kl_mask is not None and ref_kl_mask.any():
        p_new = F.log_softmax(text_logits.float()[ref_kl_mask], dim=-1)
        p_ref = F.softmax(ref_text_logits.float()[ref_kl_mask], dim=-1)
        l_kl = F.kl_div(p_new, p_ref, reduction="batchmean")

    l_speech = l_text + l_yield + w_kl_sub * l_kl

    # 2. Transaction timing (class-balanced frame CE + Window Likelihood + aux confirm)
    l_act = zero
    if act_logits is not None and act_targets is not None and (act_targets != -100).any():
        # Balance ~85 dense WAIT frames (0.1) against 5 decisive action frames (4.0)
        act_cw = torch.tensor([0.1, 4.0, 4.0, 4.0, 4.0, 4.0], device=device, dtype=torch.float32)
        l_act = F.cross_entropy(
            act_logits.float().reshape(-1, act_logits.size(-1)),
            act_targets.reshape(-1),
            weight=act_cw,
            ignore_index=-100,
        )

    l_win = zero
    if act_logits is not None and ptr_logits is not None and windows:
        l_win = window_likelihood_loss(act_logits, ptr_logits, windows)

    l_conf = zero
    if confirm_logits is not None and confirm_targets is not None and (confirm_targets != -100).any():
        l_conf = F.cross_entropy(
            confirm_logits.float().reshape(-1, confirm_logits.size(-1)),
            confirm_targets.reshape(-1),
            ignore_index=-100,
        )

    l_timing = l_act + w_window_sub * l_win + w_confirm_sub * l_conf

    # 3. Target pointer
    l_ptr = zero
    if ptr_logits is not None and ptr_targets is not None and (ptr_targets != -100).any():
        l_ptr = F.cross_entropy(
            ptr_logits.float().reshape(-1, ptr_logits.size(-1)),
            ptr_targets.reshape(-1),
            ignore_index=-100,
        )

    # 4. Parameter delta (independent arg replay rows)
    l_arg = zero
    if arg_logits is not None and arg_targets is not None and (arg_targets != -100).any():
        l_arg = F.cross_entropy(
            arg_logits.float().reshape(-1, arg_logits.size(-1)),
            arg_targets.reshape(-1),
            ignore_index=-100,
        )

    total = w_speech * l_speech + w_timing * l_timing + w_pointer * l_ptr + w_arg * l_arg
    return {
        "total": total,
        "speech": l_speech,
        "text": l_text,
        "yield": l_yield,
        "kl": l_kl,
        "timing": l_timing,
        "act": l_act,
        "window": l_win,
        "confirm": l_conf,
        "ptr": l_ptr,
        "arg": l_arg,
    }
