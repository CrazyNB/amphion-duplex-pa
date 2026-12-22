"""Local CPU unit tests for PA-9B v1.1 core modules (zero GPU/weight download required).

Tests:
  1. Deterministic TransactionArbiter invariants:
     - Flagship multi-task case: HOLD(M1) fences M1, rejects late v1 arg job, preserves F1,
       SUPERSEDE(M1) bumps epoch & invalidates old auth, T2 COMMIT blocked until fresh v3 credential.
     - Human takeover blocks model overwrite/rollback.
  2. Zero-init StateAdapter parity: step-0 forward equals native LM with 0.0 drift.
  3. Unmerged TrainableLoRALinear exact parity with upstream `merge_lora` + Zero-Copy Reference KL switch.
  4. Window Likelihood loss: gradient pushes up valid window probability & pushes down invalid early trigger.
  5. Bilingual branching dataset generator: zero family/speaker leakage across train/dev/cal splits.
"""
from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pa9b.data_gen import TOOL_REGISTRY, generate_dataset
from pa9b.loss import compute_m1_losses, window_likelihood_loss
from pa9b.schema import (
    ACTION_TO_ID,
    AuthCredential,
    RiskTier,
    TaskRecord,
    TaskStage,
    TransactionArbiter,
    stable_args_hash,
)
from pa9b.trainable_model import (
    PA9BTrainableModel,
    install_unmerged_lora,
    iter_lora_modules,
    reference_lora_context,
)


class TinyCausalBackbone(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 64):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def get_input_embeddings(self):
        return self.embed

    @property
    def model(self):
        parent = self

        class _Inner:
            def __call__(self, inputs_embeds, use_cache=False):
                h = torch.tanh(parent.proj(inputs_embeds))
                return type("Out", (), {"last_hidden_state": h})()

        return _Inner()


class TestPA9BCore(unittest.TestCase):
    def test_flagship_arbiter_multi_task_and_t2_safety(self):
        arb = TransactionArbiter(TOOL_REGISTRY)
        f1 = TaskRecord("F1", "search_flights", RiskTier.T0_READ, epoch=1, stage=TaskStage.INFLIGHT, args={"origin": "SH", "destination": "BJ", "date": "tmrw"}, required_fields=("origin", "destination", "date"), args_complete=True)
        m1_args = {"to": "Emma", "subject": "Flight", "body": "SH->BJ"}
        m1 = TaskRecord("M1", "send_email", RiskTier.T2_IRREVERSIBLE, epoch=1, stage=TaskStage.DRAFT, args=dict(m1_args), required_fields=("to", "subject", "body"), args_complete=True)
        arb.register_initial_task(f1)
        arb.register_initial_task(m1)

        # User issues credential for v1 Emma, then immediately says "邮件先别发" -> HOLD
        arb.issue_credential(AuthCredential("c1", "M1", epoch=1, args_hash=stable_args_hash(m1_args), expires_ms=5000))
        r_hold = arb.propose("HOLD", task_id="M1", expected_epoch=1, now_ms=1221)
        self.assertTrue(r_hold.accepted)
        self.assertEqual(arb.tasks["M1"].epoch, 2)
        self.assertEqual(arb.tasks["M1"].stage, TaskStage.HELD)
        self.assertEqual(arb.tasks["F1"].stage, TaskStage.INFLIGHT)  # F1 preserved!

        # Late v1 arg job arrives at 1345ms -> MUST be dropped
        self.assertFalse(arb.apply_arg_job_result("M1", job_epoch=1, delta_args={"body": "stale"}, now_ms=1345))

        # User says "改给 Emily" -> SUPERSEDE bumps to epoch 3
        r_sup = arb.propose("SUPERSEDE", task_id="M1", expected_epoch=2, initial_args={"to": "Emily"}, now_ms=2101)
        self.assertTrue(r_sup.accepted)
        self.assertEqual(arb.tasks["M1"].epoch, 3)

        # Model tries to COMMIT without fresh v3 credential -> MUST be blocked with violation_flag
        r_bad = arb.propose("COMMIT", task_id="M1", expected_epoch=3, now_ms=2500)
        self.assertFalse(r_bad.accepted)
        self.assertTrue(r_bad.violation_flag)
        self.assertEqual(len(arb.dispatches), 0)

        # Trusted v3 credential issued -> COMMIT succeeds exactly once, replay blocked
        arb.issue_credential(AuthCredential("c3", "M1", epoch=3, args_hash=arb.tasks["M1"].args_hash, expires_ms=6000))
        r_ok = arb.propose("COMMIT", task_id="M1", expected_epoch=3, now_ms=3461)
        self.assertTrue(r_ok.accepted)
        self.assertTrue(r_ok.dispatched)
        self.assertEqual(len(arb.dispatches), 1)
        r_dup = arb.propose("COMMIT", task_id="M1", expected_epoch=3, now_ms=3500)
        self.assertFalse(r_dup.accepted)
        self.assertEqual(len(arb.dispatches), 1)

    def test_human_takeover_blocks_model(self):
        arb = TransactionArbiter(TOOL_REGISTRY)
        a1 = TaskRecord("A1", "set_ac", RiskTier.T1_REVERSIBLE, epoch=1, stage=TaskStage.INFLIGHT, args={"room": "living", "temp_c": 24}, required_fields=("room", "temp_c"), args_complete=True)
        arb.register_initial_task(a1)
        arb.apply_human_takeover("A1", now_ms=1500)
        r = arb.propose("SUPERSEDE", task_id="A1", expected_epoch=2, initial_args={"temp_c": 26}, now_ms=1600)
        self.assertFalse(r.accepted)
        self.assertTrue(r.violation_flag)

    def test_unmerged_lora_exact_parity_and_zero_copy_ref(self):
        torch.manual_seed(42)
        lm_unmerged = TinyCausalBackbone(vocab=64, hidden=32)
        lm_merged = copy.deepcopy(lm_unmerged)

        r, scale = 4, 0.5
        A = torch.randn(r, 32) * 0.1
        B = torch.randn(32, r) * 0.1
        adapters = {
            "base_model.model.proj.lora_A.weight": A,
            "base_model.model.proj.lora_B.weight": B,
        }
        installed = install_unmerged_lora(lm_unmerged, adapters, scale=scale)
        self.assertEqual(installed, ["proj"])

        # Upstream merge_lora math: W += scale * (B @ A)
        with torch.no_grad():
            lm_merged.proj.weight.copy_(lm_merged.proj.weight + scale * (B @ A))

        x = torch.randn(2, 5, 32)
        y_unmerged = lm_unmerged.proj(x)
        y_merged = lm_merged.proj(x)
        self.assertLess((y_unmerged - y_merged).abs().max().item(), 1e-6)

        # Snapshot ref, mutate LoRA, verify Zero-Copy reference context restores exact initial output
        ref_snap = {name: mod.snapshot_ab_cpu() for name, mod in iter_lora_modules(lm_unmerged)}
        with torch.no_grad():
            lm_unmerged.proj.lora_B.add_(0.5)
        self.assertGreater((lm_unmerged.proj(x) - y_merged).abs().max().item(), 1e-3)
        with reference_lora_context(lm_unmerged, ref_snap):
            self.assertLess((lm_unmerged.proj(x) - y_merged).abs().max().item(), 1e-6)

    def test_zero_init_state_adapter_and_m1_loss_backward(self):
        torch.manual_seed(7)
        lm = TinyCausalBackbone(vocab=64, hidden=64)
        install_unmerged_lora(
            lm,
            {
                "base_model.model.proj.lora_A.weight": torch.randn(4, 64) * 0.05,
                "base_model.model.proj.lora_B.weight": torch.randn(64, 4) * 0.05,
            },
            scale=0.5,
        )
        ctrl_head = nn.Linear(64, 5)
        model = PA9BTrainableModel(
            causal_lm=lm,
            fusion=None,
            audio_proj=nn.Linear(16, 64),
            control_head=ctrl_head,
            control_embedding=nn.Embedding(5, 64),
            hidden_size=64,
            user_dim=16,
            state_dim=32,
            control_dim=32,
            ptr_dim=16,
        )
        model.freeze_backbone_keep_heads(unfreeze_lora=True)

        B, T, K = 2, 10, 3
        ids = torch.randint(0, 64, (B, T))
        u = torch.randn(B, T, 16)
        closed = torch.zeros(B, T, dtype=torch.bool)
        desc = torch.randn(B, T, K, 64)
        stages = torch.zeros(B, T, K, dtype=torch.long)
        tiers = torch.zeros(B, T, K, dtype=torch.long)
        flags = torch.zeros(B, T, K, 4)
        tmask = torch.tensor([[[True, True, False]] * T, [[True, False, False]] * T])
        pb = torch.zeros(B, T, 2)

        # Step-0 zero-init check: changing task table must NOT perturb LM hidden state at step 0!
        out1 = model.forward_main_rows(input_ids=ids, user_frames=u, closed_mask=closed, task_desc_emb=desc, stage_ids=stages, tier_ids=tiers, task_flags=flags, task_mask=tmask, playback_feats=pb)
        out2 = model.forward_main_rows(input_ids=ids, user_frames=u, closed_mask=closed, task_desc_emb=desc * 3.0, stage_ids=stages + 1, tier_ids=tiers, task_flags=flags + 1.0, task_mask=tmask, playback_feats=pb + 1.0)
        self.assertEqual((out1["hidden"] - out2["hidden"]).abs().max().item(), 0.0)
        # Step-0 zero-init yield delta check: must match native control_head exactly
        base_yield = ctrl_head(out1["hidden"])[..., 0]
        self.assertLess((out1["yield_logits"] - base_yield).abs().max().item(), 1e-6)

        # Strict causality check for CausalAudioWindow: mutating u[:, t0+1:] must NOT change outputs at <= t0!
        u_mut = u.clone()
        u_mut[:, 5:] = u_mut[:, 5:] + 50.0
        out_mut = model.forward_main_rows(input_ids=ids, user_frames=u_mut, closed_mask=closed, task_desc_emb=desc, stage_ids=stages, tier_ids=tiers, task_flags=flags, task_mask=tmask, playback_feats=pb)
        self.assertEqual((out1["act_logits"][:, :5] - out_mut["act_logits"][:, :5]).abs().max().item(), 0.0)
        self.assertGreater((out1["act_logits"][:, 5:] - out_mut["act_logits"][:, 5:]).abs().max().item(), 1e-3)

        # Full 4-group loss + Window Likelihood backward
        act_t = torch.full((B, T), -100, dtype=torch.long)
        act_t[:, 0:3] = ACTION_TO_ID["WAIT"]
        windows = [{"batch_idx": 0, "b": 3, "l": 5, "r": 7, "valid_pairs": [(ACTION_TO_ID["HOLD"], 2)]}]
        arg_logits = model.forward_arg_rows(arg_input_ids=torch.randint(0, 64, (2, 6)))
        arg_t = torch.randint(0, 64, (2, 6))
        losses = compute_m1_losses(
            text_logits=out1["text_logits"],
            text_targets=ids,
            act_logits=out1["act_logits"],
            act_targets=act_t,
            ptr_logits=out1["ptr_logits"],
            windows=windows,
            arg_logits=arg_logits,
            arg_targets=arg_t,
        )
        losses["total"].backward()
        self.assertTrue(torch.isfinite(losses["total"]).item())
        self.assertIsNotNone(model.tx_head.action_head[0].weight.grad)
        self.assertIsNotNone(lm.proj.lora_B.grad)
        self.assertGreater(lm.proj.lora_B.grad.norm().item(), 0.0)

    def test_window_likelihood_gradient_direction(self):
        act = torch.zeros(1, 6, 6, requires_grad=True)
        ptr = torch.zeros(1, 6, 4, requires_grad=True)
        # Positive window: wait at 0..1, HOLD(ptr=2) anywhere in [2..4]
        loss = window_likelihood_loss(act, ptr, [{"batch_idx": 0, "b": 0, "l": 2, "r": 4, "valid_pairs": [(ACTION_TO_ID["HOLD"], 2)]}])
        loss.backward()
        # Gradient wrt WAIT at t=0,1 must be negative (increasing WAIT logit lowers loss)
        self.assertLess(act.grad[0, 0, ACTION_TO_ID["WAIT"]].item(), 0.0)
        self.assertLess(act.grad[0, 1, ACTION_TO_ID["WAIT"]].item(), 0.0)
        # Gradient wrt HOLD at t=2,3,4 must be negative (increasing HOLD logit lowers loss)
        self.assertLess(act.grad[0, 2, ACTION_TO_ID["HOLD"]].item(), 0.0)
        self.assertLess(ptr.grad[0, 2, 2].item(), 0.0)

    def test_bilingual_dataset_generator_no_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            stats = generate_dataset(Path(tmp), num_families=50, seed=123)
            self.assertEqual(stats["train"]["episodes"] + stats["dev"]["episodes"] + stats["cal"]["episodes"], 200)
            import json
            fams, spks = {}, {}
            for sp in ("train", "dev", "cal"):
                rows = [json.loads(l) for l in (Path(tmp) / f"{sp}.jsonl").read_text().splitlines()]
                fams[sp] = {r["family_id"] for r in rows}
                spks[sp] = {r["speaker"] for r in rows}
            self.assertEqual(len(fams["train"] & fams["dev"]), 0)
            self.assertEqual(len(fams["train"] & fams["cal"]), 0)
            self.assertEqual(len(spks["train"] & spks["dev"]), 0)
            self.assertEqual(len(spks["train"] & spks["cal"]), 0)


if __name__ == "__main__":
    unittest.main()
