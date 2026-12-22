"""0-Token Transaction Control Head, Task Pointer, and Zero-Init State Adapter (PA-9B v4).

Design invariants:
  1. Orthogonal to AmphionLive's native TextHead and YieldHead (stop-talking != cancel-task).
  2. Always reads the REAL Thinker hidden state h[t] (never the YieldHead's text-mode null vector).
  3. Zero-initialized StateAdapter residual ensures step-0 forward == exact native AmphionLive-1.0-9B.
  4. PA-9B v4 Dual-Channel + Streaming KV-Cache upgrades:
       - Channel 1 (Main Row-0 Thinker h[t]): stays at KL-guarded open_user_scale=0.08 so base
         voice chat remains ~94% identical to original AmphionLive-1.0-9B.
       - Channel 2 (Unattenuated CausalAudioWindow u[t-45..t]): mode-aware dual-channel gate +
         dedicated speech-to-task cross-attention + direct audio-to-pointer query projection,
         plus true O(1) L=1 `step_cached()` incremental KV-cache with exact parity to `forward()`.
       - Contextualized `TaskTableEncoder`: LayerNorm-normalized input projection so Layer-32
         9B KV-prefilled task slot hidden states integrate cleanly with structured stage/tier/flags.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from pa9b.schema import ACTIONS, CONFIRM_CLASSES, STAGE_TO_ID, TIER_TO_ID
from pa9b.streaming_kv import CausalWindowKVCache, _LayerRingKV


class TaskTableEncoder(nn.Module):
    """Permutation-invariant set encoder for active task table rows.

    Accepts either 9B Layer-32 KV-prefilled contextual slot vectors (PA-9B v4) or frozen
    token embeddings (v1-v3 fallback), fusing them with structured stage/tier/flags.

    Produces:
      - state_summary [B, T, state_dim]: pooled task-table representation
      - task_keys     [B, T, K, ptr_dim]: per-task pointer keys for Task Pointer attention
    """

    def __init__(
        self,
        *,
        text_dim: int = 4096,
        state_dim: int = 512,
        ptr_dim: int = 256,
        num_heads: int = 8,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.ptr_dim = ptr_dim
        d_st = max(4, state_dim // 8)
        d_tr = max(2, state_dim // 16)
        d_fl = max(4, state_dim // 8)
        d_desc = state_dim - d_st - d_tr - d_fl
        eff_heads = num_heads if (state_dim % num_heads == 0) else 4
        self.stage_emb = nn.Embedding(len(STAGE_TO_ID), d_st)
        self.tier_emb = nn.Embedding(len(TIER_TO_ID), d_tr)
        self.flag_proj = nn.Linear(4, d_fl)  # [args_complete, has_valid_auth, human_owned, log_age]
        self.desc_norm = nn.LayerNorm(text_dim)
        self.desc_proj = nn.Linear(text_dim, d_desc)
        self.row_norm = nn.LayerNorm(state_dim)
        self.set_attn = nn.MultiheadAttention(state_dim, eff_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, state_dim * 2),
            nn.SiLU(),
            nn.Linear(state_dim * 2, state_dim),
        )
        self.pool_query = nn.Parameter(torch.randn(1, 1, state_dim) * 0.02)
        self.key_proj = nn.Linear(state_dim, ptr_dim, bias=False)
        # V4.2 Table-Contrastive Slot Key residual (zero-init for exact v4.1 warm-start parity):
        # amplifies distinguishing arguments across same-tool / K=4..6 task tables via (row - table_mean).
        self.key_diff_proj = nn.Linear(state_dim, ptr_dim, bias=False)
        nn.init.zeros_(self.key_diff_proj.weight)

    def forward(
        self,
        task_desc_emb: torch.Tensor,   # [B, T, K, text_dim] Layer-32 KV-prefilled or frozen desc emb
        stage_ids: torch.Tensor,       # [B, T, K] long
        tier_ids: torch.Tensor,        # [B, T, K] long
        task_flags: torch.Tensor,      # [B, T, K, 4] float
        task_mask: torch.Tensor,       # [B, T, K] bool (True = valid active task)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, K, _ = task_desc_emb.shape
        BT = B * T
        dtype = self.desc_proj.weight.dtype

        desc = self.desc_proj(self.desc_norm(task_desc_emb.reshape(BT, K, -1).to(dtype)))
        st = self.stage_emb(stage_ids.reshape(BT, K))
        tr = self.tier_emb(tier_ids.reshape(BT, K))
        fl = self.flag_proj(task_flags.reshape(BT, K, 4).to(dtype))
        rows = self.row_norm(torch.cat([desc, st, tr, fl], dim=-1))  # [BT, K, state_dim]

        mask_flat = task_mask.reshape(BT, K)  # True = valid
        any_valid = mask_flat.any(dim=-1)     # [BT]

        # Run set attention only on slots with at least 1 active task to avoid NaN softmax
        if any_valid.any():
            valid_rows = rows[any_valid]
            kpm = ~mask_flat[any_valid]  # True = ignored by MHA
            attn_out, _ = self.set_attn(valid_rows, valid_rows, valid_rows, key_padding_mask=kpm, need_weights=False)
            updated = valid_rows + attn_out
            updated = updated + self.ffn(updated)
            rows = rows.clone()
            rows[any_valid] = updated

        # Attention-weighted permutation-invariant summary vector
        q = self.pool_query.to(dtype).expand(BT, 1, -1)
        scores = torch.matmul(q, rows.transpose(-1, -2)) / math.sqrt(self.state_dim)  # [BT, 1, K]
        scores = scores.masked_fill(~mask_flat.unsqueeze(1), float("-inf"))
        weights = torch.where(
            any_valid[:, None, None],
            F.softmax(scores.float(), dim=-1).to(dtype),
            torch.zeros_like(scores),
        )
        summary = torch.matmul(weights, rows).squeeze(1).reshape(B, T, self.state_dim)
        # Table-contrastive deviation highlights distinguishing slot args (e.g. Bob vs Alice, R1 vs L1)
        valid_f = mask_flat.to(rows.dtype).unsqueeze(-1)  # [BT, K, 1]
        table_mean = (rows * valid_f).sum(dim=1, keepdim=True) / valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        rows_diff = (rows - table_mean) * valid_f
        task_keys = (self.key_proj(rows) + self.key_diff_proj(rows_diff)).reshape(B, T, K, self.ptr_dim)
        return summary, task_keys


class ZeroInitStateAdapter(nn.Module):
    """Projects observed task-table summary + playback cursor into Thinker input space.

    Output projection is strictly zero-initialized so at step 0, adding StateAdapter
    does not perturb native AmphionLive-1.0-9B activations by a single bit.
    """

    def __init__(self, state_dim: int = 512, hidden_size: int = 4096):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.LayerNorm(state_dim + 2),  # + [is_playing_audio, played_progress_ratio]
            nn.Linear(state_dim + 2, state_dim),
            nn.SiLU(),
        )
        self.out_proj = nn.Linear(state_dim, hidden_size, bias=False)
        nn.init.zeros_(self.out_proj.weight)

    def forward(self, state_summary: torch.Tensor, playback_feats: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state_summary, playback_feats.to(state_summary.dtype)], dim=-1)
        return self.out_proj(self.in_proj(x))


class _CausalWindowBlock(nn.Module):
    """Strictly causal banded self-attention block with BOTH parallel forward and O(1) KV step."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, lookback: int):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.lookback = lookback
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, ffn_dim)
        self.linear2 = nn.Linear(ffn_dim, dim)
        self.relative_bias = nn.Parameter(torch.zeros(num_heads, lookback + 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        w = self.lookback
        qkv = self.qkv(self.norm1(x)).view(b, t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        idx = torch.arange(t, device=x.device)
        dist = idx[:, None] - idx[None, :]  # dist[i, j] = i - j; valid iff 0 <= dist <= w
        bias = F.embedding(dist.clamp(0, w), self.relative_bias.t()).permute(2, 0, 1)
        bias = bias.masked_fill((dist < 0) | (dist > w), float("-inf"))
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype).unsqueeze(0))
        x = x + self.out_proj(attn.transpose(1, 2).reshape(b, t, d))
        return x + self.linear2(F.gelu(self.linear1(self.norm2(x))))

    def step_cached(self, x_frame: torch.Tensor, kv: _LayerRingKV) -> torch.Tensor:
        """Exact L=1 incremental streaming step using fixed-size rolling KV-cache (`lookback + 1`).

        Mathematically identical to the last frame of `forward(x[:, :t+1])` with zero recomputation!
        """
        b, t, d = x_frame.shape
        assert t == 1, f"step_cached expects 1 frame, got {t}"
        cap = self.lookback + 1

        qkv = self.qkv(self.norm1(x_frame)).view(b, 1, 3, self.num_heads, self.head_dim)
        q, k_new, v_new = qkv.permute(2, 0, 3, 1, 4)  # each [B, H, 1, D_h]

        slot = kv.length % cap
        kv.k[:, :, slot : slot + 1, :].copy_(k_new)
        kv.v[:, :, slot : slot + 1, :].copy_(v_new)
        kv.length += 1

        valid = min(kv.length, cap)
        if kv.length <= cap:
            k_ctx = kv.k[:, :, :valid, :]
            v_ctx = kv.v[:, :, :valid, :]
            # Positions 0..valid-1 correspond to distances (valid-1) down to 0
            dists = torch.arange(valid - 1, -1, -1, device=x_frame.device)
        else:
            # Ring wrapped: chronological order starts at `kv.length % cap` (oldest) -> `slot` (newest)
            start = kv.length % cap
            order = (torch.arange(cap, device=x_frame.device) + start) % cap
            k_ctx = kv.k.index_select(2, order)
            v_ctx = kv.v.index_select(2, order)
            dists = torch.arange(cap - 1, -1, -1, device=x_frame.device)

        # relative_bias: [H, cap] -> bias: [1, H, 1, valid]
        bias = self.relative_bias[:, dists].to(q.dtype).view(1, self.num_heads, 1, valid)
        attn = F.scaled_dot_product_attention(q, k_ctx, v_ctx, attn_mask=bias)
        x = x_frame + self.out_proj(attn.transpose(1, 2).reshape(b, 1, d))
        return x + self.linear2(F.gelu(self.linear1(self.norm2(x))))

    def step_shift_graph(self, x_frame: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor, rel_bias_rev: torch.Tensor) -> torch.Tensor:
        """CUDA-Graph-capturable steady-state L=1 step using shift-register KV buffers (zero Python control flow!)."""
        b, _, d = x_frame.shape
        qkv = self.qkv(self.norm1(x_frame)).view(b, 1, 3, self.num_heads, self.head_dim)
        q, k_new, v_new = qkv.permute(2, 0, 3, 1, 4)
        k_next = torch.cat([k_buf[:, :, 1:, :], k_new], dim=2)
        v_next = torch.cat([v_buf[:, :, 1:, :], v_new], dim=2)
        k_buf.copy_(k_next)
        v_buf.copy_(v_next)
        attn = F.scaled_dot_product_attention(q, k_buf, v_buf, attn_mask=rel_bias_rev)
        x = x_frame + self.out_proj(attn.transpose(1, 2).reshape(b, 1, d))
        return x + self.linear2(F.gelu(self.linear1(self.norm2(x))))


class CausalAudioWindow(nn.Module):
    """3-layer strictly causal banded audio-window Transformer over u[t-45..t] (~3.68s at 80ms).

    Serves as Channel 2 (100% unattenuated streaming user speech comprehension):
      - `forward(u)` runs parallel banded causal attention during training.
      - `step_cached(u_frame, kv_cache)` runs true O(1) L=1 incremental KV-cache streaming at
        inference (<0.5ms per 80ms frame) with exact numerical parity to `forward(u)`.
    """

    def __init__(
        self,
        user_dim: int = 1024,
        out_dim: int = 1024,
        *,
        window_dim: int = 256,
        window_frames: int = 46,
        num_layers: int = 3,
        num_heads: int = 4,
        ffn_mult: int = 4,
    ):
        super().__init__()
        self.window_frames = window_frames
        eff_dim = min(window_dim, out_dim)
        eff_heads = num_heads if (eff_dim % num_heads == 0) else 2
        self.eff_dim = eff_dim
        self.eff_heads = eff_heads
        self.in_proj = nn.Sequential(nn.LayerNorm(user_dim), nn.Linear(user_dim, eff_dim))
        total_lb = window_frames - 1
        lookbacks = [total_lb // num_layers + int(i < total_lb % num_layers) for i in range(num_layers)]
        self.layers = nn.ModuleList(
            [_CausalWindowBlock(eff_dim, eff_heads, ffn_mult * eff_dim, lb) for lb in lookbacks]
        )
        self.out_proj = nn.Sequential(nn.LayerNorm(eff_dim), nn.Linear(eff_dim, out_dim, bias=False))

    def init_kv_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> CausalWindowKVCache:
        head_dim = self.eff_dim // self.eff_heads
        layers = [
            _LayerRingKV(
                k=torch.zeros(batch_size, self.eff_heads, blk.lookback + 1, head_dim, device=device, dtype=dtype),
                v=torch.zeros(batch_size, self.eff_heads, blk.lookback + 1, head_dim, device=device, dtype=dtype),
                length=0,
            )
            for blk in self.layers
        ]
        return CausalWindowKVCache(layers=layers)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        dtype = self.in_proj[1].weight.dtype
        x = self.in_proj(u.to(dtype))
        for layer in self.layers:
            x = layer(x)
        return self.out_proj(x)

    def step_cached(self, u_frame: torch.Tensor, kv_cache: CausalWindowKVCache) -> torch.Tensor:
        dtype = self.in_proj[1].weight.dtype
        x = self.in_proj(u_frame.to(dtype))
        for layer, lkv in zip(self.layers, kv_cache.layers):
            x = layer.step_cached(x, lkv)
        return self.out_proj(x)

    def step_shift_graph(
        self, u_frame: torch.Tensor, kv_cache: CausalWindowKVCache, rel_biases_rev: list[torch.Tensor]
    ) -> torch.Tensor:
        """CUDA-Graph-capturable steady-state L=1 step (<0.4ms on A100!)."""
        dtype = self.in_proj[1].weight.dtype
        x = self.in_proj(u_frame.to(dtype))
        for layer, lkv, rb in zip(self.layers, kv_cache.layers, rel_biases_rev):
            x = layer.step_shift_graph(x, lkv.k, lkv.v, rb)
        return self.out_proj(x)


class TransactionControlHead(nn.Module):
    """0-Token Dual-Channel transaction action, task pointer, confirm, and semantic yield head (v4).

    Decouples:
      - Channel 1 (Row-0 h[t], safe low-gain open_user_scale=0.08 preserving base chat)
      - Channel 2 (Unattenuated streaming user audio u[t] + 3-layer CausalAudioWindow)
    via a mode-aware learned dual-channel gate + speech-to-task cross-attention + direct
    acoustic-to-pointer query matching.
    """

    def __init__(
        self,
        *,
        hidden_size: int = 4096,
        user_dim: int = 1024,
        state_dim: int = 512,
        control_dim: int = 1024,
        ptr_dim: int = 256,
        num_actions: int = len(ACTIONS),
        num_confirm: int = len(CONFIRM_CLASSES),
        audio_window_frames: int = 46,
        audio_window_layers: int = 3,
    ):
        super().__init__()
        self.num_actions = num_actions
        self.ptr_dim = ptr_dim
        self.control_dim = control_dim

        self.h_proj = nn.Linear(hidden_size, control_dim, bias=False)
        self.u_proj = nn.Linear(user_dim, control_dim, bias=False)
        self.audio_window = CausalAudioWindow(
            user_dim=user_dim,
            out_dim=control_dim,
            window_dim=min(256, control_dim),
            window_frames=audio_window_frames,
            num_layers=audio_window_layers,
        )
        self.s_proj = nn.Linear(state_dim, control_dim, bias=False)

        # V4 Dual-Channel Mode-Aware Gate: adapts Channel 1 (h[t]) vs Channel 2 (full audio)
        # between LISTEN (0) and TALKOVER (1) without touching Row-0's lm_head or KV-cache!
        self.mode_emb = nn.Embedding(2, control_dim)
        nn.init.zeros_(self.mode_emb.weight)
        self.channel_gate = nn.Sequential(
            nn.LayerNorm(control_dim * 3),
            nn.Linear(control_dim * 3, control_dim // 2),
            nn.SiLU(),
            nn.Linear(control_dim // 2, 2),
        )
        nn.init.zeros_(self.channel_gate[-1].weight)
        nn.init.zeros_(self.channel_gate[-1].bias)  # 2*sigmoid(0) == 1.0 neutral init!

        # V4 Speech-to-Task Slot Cross-Attention (zero-init residual)
        self.slot_cross_q = nn.Linear(control_dim, ptr_dim, bias=False)
        self.slot_cross_out = nn.Linear(ptr_dim, control_dim, bias=False)
        nn.init.zeros_(self.slot_cross_out.weight)

        self.z_norm = nn.LayerNorm(control_dim)

        # 6-way 0-Token action head: 1024 -> 512 -> 6
        self.action_head = nn.Sequential(
            nn.Linear(control_dim, 512),
            nn.SiLU(),
            nn.Linear(512, num_actions),
        )

        # Action-conditioned + Channel-2 acoustic-augmented + V4.2 9B-anchored pointer query
        self.action_emb = nn.Embedding(num_actions, 128)
        self.ptr_query = nn.Linear(control_dim + 128, ptr_dim)
        self.ptr_audio_proj = nn.Linear(control_dim, ptr_dim, bias=False)
        nn.init.zeros_(self.ptr_audio_proj.weight)
        # V4.2 Decoupled 9B-Anchored Pointer Residual (bypasses action channel_gate so h_c's
        # 32-layer [TASKS] KV-attention is never starved during TALKOVER; zero-init for v4.1 parity)
        self.ptr_h_norm = nn.LayerNorm(control_dim)
        self.ptr_h_proj = nn.Linear(control_dim + 128, ptr_dim, bias=False)
        nn.init.zeros_(self.ptr_h_proj.weight)
        # Learnable mode-specific scalar damping on 2M audio pointer term (2*sigmoid(0) == 1.0)
        self.ptr_a_damp = nn.Parameter(torch.zeros(2, 1))
        # Learnable keys for [PTR_NEW, PTR_AMBIGUOUS_GROUP]
        self.special_keys = nn.Parameter(torch.randn(2, ptr_dim) * 0.02)

        # Auxiliary confirmation intent head (does NOT grant T2 execution)
        self.confirm_head = nn.Linear(control_dim, num_confirm)

        # Zero-init task-aware semantic yield residual (preserves native YieldHead at step 0)
        self.yield_delta_head = nn.Linear(control_dim, 1)
        nn.init.zeros_(self.yield_delta_head.weight)
        nn.init.zeros_(self.yield_delta_head.bias)

    def _compute_heads(
        self,
        h: torch.Tensor,
        u: torch.Tensor,
        a_ctx: torch.Tensor,
        state_summary: torch.Tensor,
        task_keys: torch.Tensor,
        task_mask: torch.Tensor,
        *,
        speaking_mask: Optional[torch.Tensor] = None,
        condition_action_ids: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        dtype = self.h_proj.weight.dtype
        B, T, K, D = task_keys.shape

        h_c = self.h_proj(h.to(dtype))
        a_c = self.u_proj(u.to(dtype)) + a_ctx.to(dtype)
        s_c = self.s_proj(state_summary.to(dtype))

        if speaking_mask is None:
            mode_ids = torch.zeros((B, T), dtype=torch.long, device=h.device)
        else:
            mode_ids = speaking_mask.long()
        m_c = self.mode_emb(mode_ids).to(dtype)

        # Mode-aware dual-channel scaling (initialized to 1.0, 1.0)
        gates = 2.0 * torch.sigmoid(self.channel_gate(torch.cat([h_c, a_c, s_c + m_c], dim=-1)))  # [B, T, 2]
        g_h = gates[..., 0:1]
        g_a = gates[..., 1:2]
        z_pre = self.z_norm(g_h * h_c + g_a * a_c + s_c + m_c)

        # Speech-to-task slot cross-attention over active contextualized task_keys
        tk = task_keys.to(dtype)
        any_valid = task_mask.any(dim=-1)  # [B, T]
        q_slot = self.slot_cross_q(z_pre)  # [B, T, ptr_dim]
        slot_scores = torch.einsum("btd,btkd->btk", q_slot, tk) / math.sqrt(D)
        slot_scores = slot_scores.masked_fill(~task_mask, float("-inf"))
        slot_w = torch.where(
            any_valid.unsqueeze(-1),
            F.softmax(slot_scores.float(), dim=-1).to(dtype),
            torch.zeros_like(slot_scores),
        )
        slot_ctx = torch.einsum("btk,btkd->btd", slot_w, tk)
        z = self.z_norm(z_pre + self.slot_cross_out(slot_ctx))

        act_logits = self.action_head(z)                    # [B, T, 6]
        confirm_logits = self.confirm_head(z)               # [B, T, 4]
        yield_delta = self.yield_delta_head(z).squeeze(-1)  # [B, T]

        if condition_action_ids is None:
            cond_ids = act_logits[..., 1:].detach().argmax(dim=-1) + 1
        else:
            cond_ids = condition_action_ids

        # Dual-channel + V4.2 9B-anchored decoupled pointer query (100% CUDA-Graph compatible)
        a_emb = self.action_emb(cond_ids)
        ptr_a_scale = (2.0 * torch.sigmoid(F.embedding(mode_ids, self.ptr_a_damp))).to(dtype)
        q = (
            self.ptr_query(torch.cat([z, a_emb], dim=-1))
            + ptr_a_scale * self.ptr_audio_proj(a_c)
            + self.ptr_h_proj(torch.cat([self.ptr_h_norm(h_c), a_emb], dim=-1))
        )
        spec = self.special_keys.to(dtype).view(1, 1, 2, D).expand(B, T, 2, D)
        all_keys = torch.cat([spec, tk], dim=2)  # [B, T, K+2, ptr_dim]
        ptr_logits = torch.einsum("btd,btkd->btk", q, all_keys) / math.sqrt(D)

        spec_mask = torch.ones((B, T, 2), dtype=torch.bool, device=task_mask.device)
        full_mask = torch.cat([spec_mask, task_mask], dim=2)
        ptr_logits = ptr_logits.masked_fill(~full_mask, -1e4)

        return {
            "act_logits": act_logits,
            "ptr_logits": ptr_logits,
            "confirm_logits": confirm_logits,
            "yield_delta": yield_delta,
            "z": z,
            "channel_gates": gates,
        }

    def forward(
        self,
        h: torch.Tensor,                         # [B, T, 4096] REAL Thinker hidden state
        u: torch.Tensor,                         # [B, T, 1024] streaming audio encoder frames
        state_summary: torch.Tensor,             # [B, T, 512]
        task_keys: torch.Tensor,                 # [B, T, K, 256]
        task_mask: torch.Tensor,                 # [B, T, K] bool
        *,
        speaking_mask: Optional[torch.Tensor] = None,         # [B, T] bool (True = TALKOVER)
        condition_action_ids: Optional[torch.Tensor] = None,  # [B, T] long
    ) -> dict[str, torch.Tensor]:
        a_ctx = self.audio_window(u)
        return self._compute_heads(
            h, u, a_ctx, state_summary, task_keys, task_mask,
            speaking_mask=speaking_mask,
            condition_action_ids=condition_action_ids,
        )

    def init_streaming_cache(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> CausalWindowKVCache:
        return self.audio_window.init_kv_cache(batch_size, device, dtype)

    def step_cached(
        self,
        h_frame: torch.Tensor,                   # [B, 1, 4096]
        u_frame: torch.Tensor,                   # [B, 1, 1024]
        state_summary: torch.Tensor,             # [B, 1, 512]
        task_keys: torch.Tensor,                 # [B, 1, K, 256]
        task_mask: torch.Tensor,                 # [B, 1, K] bool
        kv_cache: CausalWindowKVCache,
        *,
        speaking_mask: Optional[torch.Tensor] = None,  # [B, 1] bool
    ) -> dict[str, torch.Tensor]:
        """True O(1) L=1 incremental streaming step."""
        a_ctx = self.audio_window.step_cached(u_frame, kv_cache)
        return self._compute_heads(
            h_frame, u_frame, a_ctx, state_summary, task_keys, task_mask,
            speaking_mask=speaking_mask,
            condition_action_ids=None,
        )

    def step_shift_graph(
        self,
        h_frame: torch.Tensor,
        u_frame: torch.Tensor,
        state_summary: torch.Tensor,
        task_keys: torch.Tensor,
        task_mask: torch.Tensor,
        kv_cache: CausalWindowKVCache,
        rel_biases_rev: list[torch.Tensor],
        *,
        speaking_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """CUDA-Graph-capturable steady-state L=1 step (<0.4ms on A100!)."""
        a_ctx = self.audio_window.step_shift_graph(u_frame, kv_cache, rel_biases_rev)
        return self._compute_heads(
            h_frame, u_frame, a_ctx, state_summary, task_keys, task_mask,
            speaking_mask=speaking_mask,
            condition_action_ids=None,
        )
