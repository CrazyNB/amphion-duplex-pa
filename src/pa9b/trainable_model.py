"""Zero-dependency unmerged TrainableLoRALinear + Differentiable AmphionLive-9B wrapper (v1.1).

Why custom TrainableLoRALinear instead of merging weights at load time:
  1. Upstream AmphionLive model.py merges lora.safetensors into frozen LM weights during eval.
  2. By wrapping matched nn.Linear modules directly from lora.safetensors (exact key parity with
     upstream merge_lora: `base_model.model.<stem>.lora_{A,B}.weight`, scale = alpha/rank = 0.5),
     we get:
       - Exact numerical equivalence with merged AmphionLive-1.0-9B at step 0;
       - Zero PEFT/transformers-5 compatibility friction on Qwen3.5 linear-attention projections;
       - Instant Zero-Copy Reference switching (swap/disable LoRA delta to compute C0/M1 KL
         without holding a second 18 GiB copy of 9B in VRAM!).
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from pa9b.heads import TaskTableEncoder, TransactionControlHead, ZeroInitStateAdapter


class TrainableLoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with trainable low-rank adapters A [r, in] and B [out, r]."""

    def __init__(self, base: nn.Linear, lora_a: torch.Tensor, lora_b: torch.Tensor, scale: float):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.scale = float(scale)
        self.lora_A = nn.Parameter(lora_a.detach().clone().to(dtype=base.weight.dtype, device=base.weight.device))
        self.lora_B = nn.Parameter(lora_b.detach().clone().to(dtype=base.weight.dtype, device=base.weight.device))
        self._override_ab: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self.enabled: bool = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        a, b = self._override_ab if self._override_ab is not None else (self.lora_A, self.lora_B)
        delta = F.linear(F.linear(x.to(a.dtype), a), b)
        return out + (self.scale * delta).to(out.dtype)

    @torch.no_grad()
    def snapshot_ab_cpu(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (self.lora_A.detach().cpu().clone(), self.lora_B.detach().cpu().clone())


def install_unmerged_lora(lm: nn.Module, adapters: dict[str, torch.Tensor], scale: float) -> list[str]:
    """Attach TrainableLoRALinear onto every module referenced in AmphionLive lora.safetensors.

    Matches upstream `amphionlive1.model.merge_lora` key parsing exactly:
      `base_model.model.<module_path>.lora_{A,B}.weight`
    """
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, val in adapters.items():
        stem, which = key.removeprefix("base_model.model.").rsplit(".lora_", 1)
        if which not in ("A.weight", "B.weight"):
            raise ValueError(f"Unexpected LoRA key: {key}")
        pairs.setdefault(stem, {})[which[0]] = val

    installed = []
    for stem, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            raise ValueError(f"Unpaired LoRA A/B for {stem}")
        parent_path, _, leaf = stem.rpartition(".")
        parent = lm.get_submodule(parent_path) if parent_path else lm
        base_mod = getattr(parent, leaf)
        if not isinstance(base_mod, nn.Linear):
            raise TypeError(f"Expected nn.Linear at {stem}, got {type(base_mod)}")
        wrapped = TrainableLoRALinear(base_mod, ab["A"], ab["B"], scale=scale)
        setattr(parent, leaf, wrapped)
        installed.append(stem)
    return installed


def iter_lora_modules(module: nn.Module):
    for name, mod in module.named_modules():
        if isinstance(mod, TrainableLoRALinear):
            yield name, mod


@contextmanager
def reference_lora_context(module: nn.Module, ref_snapshot: Optional[dict[str, tuple[torch.Tensor, torch.Tensor]]]):
    """Temporarily evaluate with frozen reference LoRA weights (Zero-Copy Reference KL)."""
    saved = []
    try:
        for name, mod in iter_lora_modules(module):
            saved.append((mod, mod.enabled, mod._override_ab))
            if ref_snapshot is None:
                mod.enabled = False
            else:
                a_cpu, b_cpu = ref_snapshot[name]
                dev, dt = mod.lora_A.device, mod.lora_A.dtype
                mod._override_ab = (a_cpu.to(device=dev, dtype=dt), b_cpu.to(device=dev, dtype=dt))
                mod.enabled = True
        yield
    finally:
        for mod, en, ov in saved:
            mod.enabled = en
            mod._override_ab = ov


class PA9BTrainableModel(nn.Module):
    """Differentiable AmphionLive-9B + 0-Token Transaction Control + Zero-Init State Adapter.

    Works on BOTH real AmphionLiveDuplex (MiMo-9B) and miniature Qwen3.5 CPU test harnesses.
    """

    def __init__(
        self,
        *,
        causal_lm: nn.Module,
        fusion: Optional[nn.Module],
        audio_proj: Optional[nn.Module],
        control_head: Optional[nn.Module],
        control_embedding: Optional[nn.Module],
        hidden_size: int = 4096,
        user_dim: int = 1024,
        state_dim: int = 512,
        control_dim: int = 1024,
        ptr_dim: int = 256,
    ):
        super().__init__()
        self.causal_lm = causal_lm
        self.fusion = fusion
        self.audio_proj = audio_proj
        self.control_head = control_head
        self.control_embedding = control_embedding

        self.task_encoder = TaskTableEncoder(
            text_dim=hidden_size,
            state_dim=state_dim,
            ptr_dim=ptr_dim,
        )
        self.state_adapter = ZeroInitStateAdapter(state_dim=state_dim, hidden_size=hidden_size)
        self.tx_head = TransactionControlHead(
            hidden_size=hidden_size,
            user_dim=user_dim,
            state_dim=state_dim,
            control_dim=control_dim,
            ptr_dim=ptr_dim,
        )

    def freeze_backbone_keep_heads(self, *, unfreeze_lora: bool = False, unfreeze_fusion: bool = False) -> None:
        for p in self.parameters():
            p.requires_grad_(False)
        for mod in (self.task_encoder, self.state_adapter, self.tx_head):
            for p in mod.parameters():
                p.requires_grad_(True)
        if unfreeze_lora:
            for _, mod in iter_lora_modules(self.causal_lm):
                mod.lora_A.requires_grad_(True)
                mod.lora_B.requires_grad_(True)
        if unfreeze_fusion and self.fusion is not None:
            for p in self.fusion.parameters():
                p.requires_grad_(True)

    def forward_main_rows(
        self,
        *,
        input_ids: torch.Tensor,            # [B, T] long
        user_frames: torch.Tensor,          # [B, T, user_dim] float
        closed_mask: torch.Tensor,          # [B, T] bool (True = listening frame)
        task_desc_emb: torch.Tensor,        # [B, T, K, H] fallback static emb (ignored when prefix spans given)
        stage_ids: torch.Tensor,            # [B, T, K]
        tier_ids: torch.Tensor,             # [B, T, K]
        task_flags: torch.Tensor,           # [B, T, K, 4]
        task_mask: torch.Tensor,            # [B, T, K] bool
        playback_feats: torch.Tensor,       # [B, T, 2] float
        condition_action_ids: Optional[torch.Tensor] = None,
        yield_in_mask: Optional[torch.Tensor] = None,
        task_prefix_ids: Optional[torch.Tensor] = None,           # [B, L_pre] long (PA-9B v4 KV-Prefill)
        task_slot_spans: Optional[list[tuple[int, int]]] = None,  # [(s_k, e_k), ...] in task_prefix_ids
    ) -> dict[str, torch.Tensor]:
        """Full-sequence parallel differentiable forward for M1 main listening/speaking rows.

        When `task_prefix_ids` is provided (PA-9B v4 KV-Prefill mode):
          1. Prepends `[TASKS]` token embeddings before the audio sequence so all 32 Qwen3.5
             layers (8 Full-Attention KV + 24 GatedDeltaNet) attend directly to every task & arg.
          2. Pools Layer-32 contextualized hidden states over each task's exact token span
             `(s_k, e_k)` and passes those contextual slot vectors into `TaskTableEncoder`.
          3. Passes `speaking_mask = ~closed_mask` into Dual-Channel `TransactionControlHead`.
        """
        embed_layer = self.causal_lm.get_input_embeddings()
        e = embed_layer(input_ids)  # [B, T, H]
        if yield_in_mask is not None and self.control_embedding is not None and yield_in_mask.any():
            y_emb = self.control_embedding.weight[0].to(e.dtype).view(1, 1, -1)
            e = torch.where(yield_in_mask.unsqueeze(-1), y_emb, e)

        if self.audio_proj is not None:
            proj_dtype = next(self.audio_proj.parameters()).dtype
            u_proj = self.audio_proj(user_frames.to(proj_dtype)).to(e.dtype)
        else:
            u_proj = torch.zeros_like(e)

        if self.fusion is not None:
            fused, _ = self.fusion(e, u_proj, closed_mask, history=None)
        else:
            fused = torch.where(closed_mask.unsqueeze(-1), u_proj, e)

        B, T, H = fused.shape
        use_kv_prefill = (task_prefix_ids is not None) and (task_prefix_ids.shape[1] > 0)

        if use_kv_prefill:
            L_pre = int(task_prefix_ids.shape[1])
            prefix_embeds = embed_layer(task_prefix_ids).to(fused.dtype)
            # Keep playback_feats flowing into audio frames without duplicating static L0 task vectors
            zero_summary = torch.zeros((B, T, self.task_encoder.state_dim), device=fused.device, dtype=fused.dtype)
            state_delta = self.state_adapter(zero_summary, playback_feats).to(fused.dtype)
            x_full = torch.cat([prefix_embeds, fused + state_delta], dim=1)  # [B, L_pre + T, H]

            lm_out = self.causal_lm.model(inputs_embeds=x_full, use_cache=False)
            h_full = lm_out.last_hidden_state
            h_prefix = h_full[:, :L_pre, :]
            h = h_full[:, L_pre:, :]  # [B, T, H] REAL audio-frame hidden states!

            # Pool Layer-32 contextualized 9B hidden state for each task slot span (s_k, e_k)
            K = task_mask.shape[2]
            ctx_slots = torch.zeros((B, 1, K, H), device=h.device, dtype=h.dtype)
            if task_slot_spans:
                for k_idx, (s_k, e_k) in enumerate(task_slot_spans[:K]):
                    if e_k > s_k:
                        ctx_slots[:, 0, k_idx, :] = h_prefix[:, s_k:e_k, :].mean(dim=1)
            ctx_desc_emb = ctx_slots.expand(B, T, K, H)
            state_summary, task_keys = self.task_encoder(ctx_desc_emb, stage_ids, tier_ids, task_flags, task_mask)
        else:
            L_pre = 0
            state_summary, task_keys = self.task_encoder(task_desc_emb, stage_ids, tier_ids, task_flags, task_mask)
            state_delta = self.state_adapter(state_summary, playback_feats).to(fused.dtype)
            x = fused + state_delta

            lm_out = self.causal_lm.model(inputs_embeds=x, use_cache=False)
            h = lm_out.last_hidden_state  # [B, T, H] REAL hidden state (never null vector!)

        text_logits = self.causal_lm.lm_head(h)

        tx = self.tx_head(
            h,
            user_frames,
            state_summary,
            task_keys,
            task_mask,
            speaking_mask=~closed_mask,
            condition_action_ids=condition_action_ids,
        )

        yield_logits = None
        if self.control_head is not None:
            base_yield = self.control_head(h.to(self.control_head.weight.dtype))[..., 0]
            yield_logits = base_yield.float() + tx["yield_delta"].float()

        return {
            "hidden": h,
            "text_logits": text_logits,
            "yield_logits": yield_logits,
            "act_logits": tx["act_logits"],
            "ptr_logits": tx["ptr_logits"],
            "confirm_logits": tx["confirm_logits"],
            "state_summary": state_summary,
            "task_keys": task_keys,
            "channel_gates": tx.get("channel_gates"),
            "prefix_len": L_pre,
        }

    def forward_arg_rows(
        self,
        *,
        arg_input_ids: torch.Tensor,  # [B_arg, T_arg] replayed prefix + action/tool prompt + delta tokens
        prefix_embeds: Optional[torch.Tensor] = None,  # optional pre-fused prefix embeddings
    ) -> torch.Tensor:
        """Independent arg-branch replay forward sharing the exact same 9B + LoRA weights."""
        if prefix_embeds is not None:
            tail_embeds = self.causal_lm.get_input_embeddings()(arg_input_ids)
            x = torch.cat([prefix_embeds, tail_embeds], dim=1)
        else:
            x = self.causal_lm.get_input_embeddings()(arg_input_ids)
        h = self.causal_lm.model(inputs_embeds=x, use_cache=False).last_hidden_state
        return self.causal_lm.lm_head(h)
