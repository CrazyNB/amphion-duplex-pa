"""Unit & numerical parity tests for PA-9B v4 Dual-Channel Heads + Streaming KV-Cache Infra."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pa9b.heads import CausalAudioWindow, TransactionControlHead
from pa9b.loss import compute_m1_losses
from pa9b.streaming_kv import (
    HybridForkManager,
    SinkWindowKVManager,
    causal_dual_row_verify,
    format_task_delta_event,
    format_task_prefix,
)
from pa9b.trainable_model import PA9BTrainableModel


class _DummyTokenizer:
    pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [(ord(c) % 97) + 1 for c in text]


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 64):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=4, dim_feedforward=128, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def get_input_embeddings(self):
        return self.embed

    def model(self, inputs_embeds: torch.Tensor, use_cache: bool = False):
        T = inputs_embeds.shape[1]
        mask = torch.triu(torch.full((T, T), float("-inf"), device=inputs_embeds.device), diagonal=1)
        h = self.encoder(inputs_embeds, mask=mask)
        return type("Out", (), {"last_hidden_state": h})()


class TestV4DualKV(unittest.TestCase):
    def test_causal_audio_window_kv_parity_past_ring_wrap(self):
        torch.manual_seed(42)
        win = CausalAudioWindow(user_dim=32, out_dim=48, window_dim=32, window_frames=16, num_layers=3, num_heads=4)
        win.eval()
        # T=40 > window_frames=16 forces multiple ring buffer wrap-arounds!
        u = torch.randn(2, 40, 32)
        with torch.no_grad():
            full_out = win(u)
            kv = win.init_kv_cache(2, u.device, u.dtype)
            step_outs = [win.step_cached(u[:, t : t + 1, :], kv) for t in range(40)]
            cached_out = torch.cat(step_outs, dim=1)
        max_diff = float((full_out - cached_out).abs().max().item())
        self.assertLess(max_diff, 1e-4, f"CausalAudioWindow KV parity drift too high: {max_diff}")
        self.assertEqual(kv.total_frames_seen, 40)

        # Also verify steady-state CUDA-Graph-capturable shift-register step matches full forward on last frame
        g_kv = win.init_kv_cache(2, u.device, u.dtype)
        rb_rev = [
            blk.relative_bias[:, torch.arange(blk.lookback, -1, -1)].view(1, blk.num_heads, 1, blk.lookback + 1)
            for blk in win.layers
        ]
        with torch.no_grad():
            for t in range(40):
                last_g = win.step_shift_graph(u[:, t : t + 1, :], g_kv, rb_rev)
        self.assertLess(float((full_out[:, -1:, :] - last_g).abs().max().item()), 1e-4)

    def test_tx_head_dual_channel_step_cached_parity_and_causality(self):
        torch.manual_seed(7)
        tx = TransactionControlHead(
            hidden_size=64, user_dim=32, state_dim=32, control_dim=48, ptr_dim=24,
            audio_window_frames=12, audio_window_layers=3,
        )
        # Non-zero initialize v4 zero-init branches so parity actually exercises every v4 path!
        with torch.no_grad():
            nn.init.normal_(tx.mode_emb.weight, std=0.1)
            nn.init.normal_(tx.channel_gate[-1].weight, std=0.1)
            nn.init.normal_(tx.slot_cross_out.weight, std=0.1)
            nn.init.normal_(tx.ptr_audio_proj.weight, std=0.1)
            nn.init.normal_(tx.ptr_h_proj.weight, std=0.1)
            nn.init.normal_(tx.ptr_a_damp, std=0.2)
        tx.eval()

        B, T, K = 1, 28, 3
        h = torch.randn(B, T, 64)
        u = torch.randn(B, T, 32)
        s = torch.randn(B, T, 32)
        keys = torch.randn(B, T, K, 24)
        tmask = torch.tensor([[[True, True, False]]]).expand(B, T, K)
        sp_mask = torch.zeros(B, T, dtype=torch.bool)
        sp_mask[:, 10:] = True

        with torch.no_grad():
            full = tx(h, u, s, keys, tmask, speaking_mask=sp_mask)
            kv = tx.init_streaming_cache(B, h.device, h.dtype)
            act_s, ptr_s, yld_s = [], [], []
            for t in range(T):
                o = tx.step_cached(
                    h[:, t : t + 1], u[:, t : t + 1], s[:, t : t + 1],
                    keys[:, t : t + 1], tmask[:, t : t + 1], kv, speaking_mask=sp_mask[:, t : t + 1],
                )
                act_s.append(o["act_logits"])
                ptr_s.append(o["ptr_logits"])
                yld_s.append(o["yield_delta"])
            self.assertLess(float((full["act_logits"] - torch.cat(act_s, dim=1)).abs().max().item()), 1e-4)
            self.assertLess(float((full["ptr_logits"] - torch.cat(ptr_s, dim=1)).abs().max().item()), 1e-4)
            self.assertLess(float((full["yield_delta"] - torch.cat(yld_s, dim=1)).abs().max().item()), 1e-4)

            # Strict causality check: mutating u[:, 15:] must produce ZERO change on frames < 15
            u_mut = u.clone()
            u_mut[:, 15:, :] += 10.0
            full_mut = tx(h, u_mut, s, keys, tmask, speaking_mask=sp_mask)
            self.assertEqual(float((full["act_logits"][:, :15] - full_mut["act_logits"][:, :15]).abs().max().item()), 0.0)
            self.assertGreater(float((full["act_logits"][:, 15:] - full_mut["act_logits"][:, 15:]).abs().max().item()), 1e-3)

    def test_kv_task_prefix_forward_and_all_grads_finite(self):
        torch.manual_seed(11)
        tok = _DummyTokenizer()
        lm = _TinyCausalLM(vocab=128, hidden=64)
        model = PA9BTrainableModel(
            causal_lm=lm, fusion=None, audio_proj=nn.Linear(32, 64), control_head=nn.Linear(64, 5),
            control_embedding=None, hidden_size=64, user_dim=32, state_dim=32, control_dim=48, ptr_dim=24,
        )
        tasks = [
            {"task_id": "M_A", "tool_name": "send_email", "tier": "T2", "stage": "DRAFT", "args": {"to": "Alice"}},
            {"task_id": "M_B", "tool_name": "send_email", "tier": "T2", "stage": "DRAFT", "args": {"to": "Bob"}},
        ]
        spec = format_task_prefix(tasks, tok, has_auth_tid="M_B")
        self.assertEqual(len(spec.slot_spans), 2)
        self.assertIn("auth=VERIFIED", spec.text)
        self.assertIn("auth=NONE", spec.text)

        evt_ids, evt_span = format_task_delta_event(1, tasks[1], tok, has_auth=True)
        self.assertGreater(evt_span[1], evt_span[0])
        self.assertGreater(len(evt_ids), evt_span[1])

        T, K = 16, 2
        out = model.forward_main_rows(
            input_ids=torch.zeros(1, T, dtype=torch.long),
            user_frames=torch.randn(1, T, 32),
            closed_mask=torch.tensor([[True] * 8 + [False] * 8]),
            task_desc_emb=torch.zeros(1, T, K, 64),
            stage_ids=torch.zeros(1, T, K, dtype=torch.long),
            tier_ids=torch.zeros(1, T, K, dtype=torch.long),
            task_flags=torch.zeros(1, T, K, 4),
            task_mask=torch.ones(1, T, K, dtype=torch.bool),
            playback_feats=torch.zeros(1, T, 2),
            task_prefix_ids=torch.tensor([spec.token_ids], dtype=torch.long),
            task_slot_spans=spec.slot_spans,
        )
        self.assertEqual(out["prefix_len"], len(spec.token_ids))
        self.assertEqual(tuple(out["hidden"].shape), (1, T, 64))
        self.assertEqual(tuple(out["ptr_logits"].shape), (1, T, K + 2))

        act_t = torch.full((1, T), 0, dtype=torch.long)
        act_t[0, 12] = 1
        ptr_t = torch.full((1, T), -100, dtype=torch.long)
        ptr_t[0, 12] = 3
        yld_t = torch.full((1, T), -1.0)
        yld_t[0, 8:] = 0.0
        losses = compute_m1_losses(
            act_logits=out["act_logits"], act_targets=act_t,
            ptr_logits=out["ptr_logits"], ptr_targets=ptr_t,
            yield_logits=out["yield_logits"], yield_targets=yld_t,
            windows=[{"batch_idx": 0, "b": 8, "l": 11, "r": 14, "valid_pairs": [(1, 3)]}],
        )
        losses["total"].backward()
        # Every new v4/v4.2 head & task_encoder module must receive finite non-NaN gradients
        for name, p in model.tx_head.named_parameters():
            if p.requires_grad and "confirm_head" not in name:
                self.assertIsNotNone(p.grad, f"Missing grad on tx_head.{name}")
                self.assertTrue(torch.isfinite(p.grad).all().item(), f"Non-finite grad on tx_head.{name}")
        self.assertIsNotNone(model.task_encoder.key_diff_proj.weight.grad, "Missing grad on key_diff_proj")
        self.assertTrue(torch.isfinite(model.task_encoder.key_diff_proj.weight.grad).all().item())

    def test_sink_window_kv_eviction_and_cow_fork_isolation(self):
        # 1. Attention Sink + Sliding Window pins [0 : n_sink] bit-for-bit across long streams
        mgr = SinkWindowKVManager(n_sink=16, max_window=64)
        k = torch.randn(1, 4, 200, 32)
        v = torch.randn(1, 4, 200, 32)
        k_sink_orig = k[:, :, :16, :].clone()
        k_tail_orig = k[:, :, -64:, :].clone()
        kn, vn, drop = mgr.compact_kv(k, v)
        self.assertEqual(drop, 120)
        self.assertEqual(kn.shape[2], 80)
        self.assertTrue(torch.equal(kn[:, :, :16, :], k_sink_orig))
        self.assertTrue(torch.equal(kn[:, :, 16:, :], k_tail_orig))
        self.assertEqual(mgr.evicted_frames, 120)

        # 2. Copy-on-Write Hybrid Fork shares 8 Full-Attn KV pages & isolates Row-1 writes
        full_kv = [(li, torch.randn(1, 4, 256, 64), torch.randn(1, 4, 256, 64)) for li in range(8)]
        dn_rec = [(li, torch.randn(1, 8, 32, 32)) for li in range(24)]
        dn_conv = [(li, torch.randn(1, 128, 4)) for li in range(24)]
        row0_k0_snap = full_kv[0][1].clone()

        branch = HybridForkManager.fork_cow_from_tensors(full_kv, dn_rec, dn_conv, prefix_len=256)
        self.assertGreater(branch.shared_bytes(), 0)
        # Mutate Row-1 branch by appending 16-token chunked prefill KV
        k_eff, v_eff = HybridForkManager.append_branch_kv(
            branch, layer_idx=0, k_delta=torch.randn(1, 4, 16, 64), v_delta=torch.randn(1, 4, 16, 64)
        )
        self.assertEqual(k_eff.shape[2], 272)
        # Row 0's original prefix KV must remain 100% untouched!
        self.assertTrue(torch.equal(full_kv[0][1], row0_k0_snap))

    def test_v4_2_causal_dual_row_verify_upgrade_rescue_veto_and_causality(self):
        slot_to_tid = {2: "M_ALICE", 3: "M_BOB"}
        T = 20

        # 1. Hard trigger pointer upgrade: Row-0 fires HOLD on M_ALICE, Clean-Ear upgrades to M_BOB
        r0_a = torch.zeros(T, 6); r0_a[:, 0] = 1.0
        r0_p = torch.zeros(T, 4); r0_p[:, 2] = 0.9; r0_p[:, 3] = 0.1
        r0_a[10, 0] = 0.05; r0_a[10, 1] = 0.95  # HOLD
        r1_a = torch.zeros(T, 6); r1_a[:, 0] = 1.0
        r1_p = torch.zeros(T, 4); r1_p[:, 2] = 0.05; r1_p[:, 3] = 0.95
        r1_a[10, 0] = 0.02; r1_a[10, 1] = 0.98
        tf, pa, pp, nc = causal_dual_row_verify(r0_a, r0_p, lambda tc: (r1_a[tc], r1_p[tc]), slot_to_tid, act_threshold=0.80)
        self.assertEqual((tf, pa, pp, nc), (10, "HOLD", "M_BOB", 1))

        # 2. Soft scout rescue: Row-0 hits 0.60 SUPERSEDE at t=8 -> settles at t=12 -> Clean-Ear confirms 0.92
        r0_a2 = torch.zeros(T, 6); r0_a2[:, 0] = 1.0
        r0_a2[8, 0] = 0.40; r0_a2[8, 4] = 0.60  # SUPERSEDE scout
        r1_a2 = torch.zeros(T, 6); r1_a2[:, 0] = 1.0
        r1_a2[12, 0] = 0.08; r1_a2[12, 4] = 0.92
        r1_p2 = torch.zeros(T, 4); r1_p2[:, 3] = 1.0
        tf2, pa2, pp2, nc2 = causal_dual_row_verify(r0_a2, r0_p, lambda tc: (r1_a2[tc], r1_p2[tc]), slot_to_tid, act_threshold=0.80)
        self.assertEqual((tf2, pa2, pp2, nc2), (12, "SUPERSEDE", "M_BOB", 1))

        # 3. False alarm veto: Row-0 fires CANCEL @ 0.91, Clean-Ear says WAIT (0.15) -> VETOED!
        r0_a3 = torch.zeros(T, 6); r0_a3[:, 0] = 1.0
        r0_a3[9, 0] = 0.09; r0_a3[9, 5] = 0.91  # CANCEL false alarm
        r1_a3 = torch.zeros(T, 6); r1_a3[:, 0] = 0.85; r1_a3[:, 5] = 0.15
        tf3, pa3, pp3, nc3 = causal_dual_row_verify(r0_a3, r0_p, lambda tc: (r1_a3[tc], r1_p[tc]), slot_to_tid, act_threshold=0.80)
        self.assertEqual((tf3, pa3, pp3, nc3), (None, "WAIT", None, 1))

        # 4. Strict causality: mutating future frames > tf must never change decision!
        r1_a_mut = r1_a.clone(); r1_a_mut[11:] = 0.0; r1_a_mut[11:, 5] = 1.0
        r0_a_mut = r0_a.clone(); r0_a_mut[11:] = 0.0; r0_a_mut[11:, 5] = 1.0
        tf_m, pa_m, pp_m, nc_m = causal_dual_row_verify(r0_a_mut, r0_p, lambda tc: (r1_a_mut[tc], r1_p[tc]), slot_to_tid, act_threshold=0.80)
        self.assertEqual((tf_m, pa_m, pp_m, nc_m), (tf, pa, pp, nc))


if __name__ == "__main__":
    unittest.main()
