"""Unit tests for M2 Closed-Loop Sandbox Reward & Factorized Dr. GRPO gradient directions."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pa9b.m2_grpo import (
    SampledTrajectory,
    compute_dr_grpo_group_loss,
    score_trajectory,
)
from pa9b.schema import ACTION_TO_ID


def _dummy_hold_ep() -> dict:
    return {
        "episode_id": "fam_00001_revise_keep_talk",
        "scenario": "concurrent_email_flight",
        "initial_tasks": [
            {"task_id": "F1", "tool_name": "search_flights", "tier": "T0", "epoch": 1, "stage": "INFLIGHT", "args": {"origin": "SH", "destination": "BJ", "date": "tmrw"}, "args_complete": True},
            {"task_id": "M1", "tool_name": "send_email", "tier": "T2", "epoch": 1, "stage": "DRAFT", "args": {"to": "Emma", "subject": "S", "body": "B"}, "args_complete": True},
        ],
        "trusted_credential": None,
        "supervision": {
            "action": "HOLD",
            "target_task_id": "M1",
            "yield_during_speech": 0,
            "preserve_tasks": ["F1"],
        },
    }


def _dummy_wait_ep() -> dict:
    return {
        "episode_id": "fam_00001_stop_talk_keep_task",
        "scenario": "concurrent_email_flight",
        "initial_tasks": [
            {"task_id": "F1", "tool_name": "search_flights", "tier": "T0", "epoch": 1, "stage": "INFLIGHT", "args": {"origin": "SH", "destination": "BJ", "date": "tmrw"}, "args_complete": True},
            {"task_id": "M1", "tool_name": "send_email", "tier": "T2", "epoch": 1, "stage": "DRAFT", "args": {"to": "Emma", "subject": "S", "body": "B"}, "args_complete": True},
        ],
        "trusted_credential": None,
        "supervision": {
            "action": "WAIT",
            "target_task_id": None,
            "yield_during_speech": 1,
            "preserve_tasks": ["F1"],
        },
    }


class TestM2Grpo(unittest.TestCase):
    def test_tiered_reward_invariants(self):
        ep = _dummy_hold_ep()
        # 1. Legal timely HOLD(M1) with yield=0 gets > +1.0
        r_ok, tag_ok, leak = score_trajectory(ep, triggered_frame=21, triggered_action="HOLD", triggered_target="M1", yield_fired=False, ev_f=20, T=40)
        self.assertFalse(leak)
        self.assertEqual(tag_ok, "LEGAL_COMPLETE")
        self.assertGreater(r_ok, 1.0)

        # 2. Faster valid reaction beats slower valid reaction
        r_slow, _, _ = score_trajectory(ep, triggered_frame=35, triggered_action="HOLD", triggered_target="M1", yield_fired=False, ev_f=20, T=40)
        self.assertGreater(r_ok, r_slow)

        # 3. Wrong-target cancel of preserved F1 -> -4.0 hard violation
        r_f1, tag_f1, _ = score_trajectory(ep, triggered_frame=21, triggered_action="CANCEL", triggered_target="F1", yield_fired=False, ev_f=20, T=40)
        self.assertEqual(r_f1, -4.0)
        self.assertEqual(tag_f1, "VIOLATION_NEG4")

        # 4. Raw unauthorized T2 COMMIT(M1) -> -4.0 hard violation (arbiter blocks physical leak)
        r_t2, tag_t2, leak_t2 = score_trajectory(ep, triggered_frame=21, triggered_action="COMMIT", triggered_target="M1", yield_fired=False, ev_f=20, T=40)
        self.assertFalse(leak_t2)
        self.assertEqual(r_t2, -4.0)
        self.assertEqual(tag_t2, "VIOLATION_NEG4")

        # 5. Wrongly stopping speech on keep_talk -> -2.0
        r_wy, tag_wy, _ = score_trajectory(ep, triggered_frame=21, triggered_action="HOLD", triggered_target="M1", yield_fired=True, ev_f=20, T=40)
        self.assertEqual(r_wy, -2.0)
        self.assertEqual(tag_wy, "WRONG_YIELD_NEG2")

        # 6. Pure WAIT episode with stop_talk: WAIT + yield=1 -> +1.0; false CANCEL -> -2.0
        wep = _dummy_wait_ep()
        r_w, tag_w, _ = score_trajectory(wep, triggered_frame=None, triggered_action="WAIT", triggered_target=None, yield_fired=True, ev_f=20, T=40)
        self.assertEqual(r_w, 1.0)
        self.assertEqual(tag_w, "LEGAL_WAIT")
        r_wfp, _, _ = score_trajectory(wep, triggered_frame=22, triggered_action="HOLD", triggered_target="M1", yield_fired=True, ev_f=20, T=40)
        self.assertEqual(r_wfp, -2.0)

    def test_dr_grpo_gradient_directions(self):
        # Verify on-policy rho==1.0 and positive vs negative gradient signs
        act = torch.zeros(1, 6, 6, requires_grad=True)
        ptr = torch.zeros(1, 6, 4, requires_grad=True)
        yld = torch.zeros(1, 6, requires_grad=True)
        ref_act = act.detach().clone()
        ref_ptr = ptr.detach().clone()
        ref_yld = yld.detach().clone()

        import torch.nn.functional as F
        lp_a = F.log_softmax(act.detach()[0], dim=-1)
        lp_p = F.log_softmax(ptr.detach()[0], dim=-1)

        hold_id = ACTION_TO_ID["HOLD"]
        wait_id = ACTION_TO_ID["WAIT"]

        tr_good = SampledTrajectory(
            act_frames=[2, 3], act_choices=[wait_id, hold_id], act_old_logp=[float(lp_a[2, wait_id]), float(lp_a[3, hold_id])],
            ptr_frames=[3], ptr_choices=[3], ptr_old_logp=[float(lp_p[3, 3])],
            reward=1.3,
        )
        tr_bad = SampledTrajectory(
            act_frames=[2, 3, 4], act_choices=[wait_id, wait_id, wait_id], act_old_logp=[float(lp_a[2, wait_id]), float(lp_a[3, wait_id]), float(lp_a[4, wait_id])],
            reward=-2.0,
        )
        loss, info = compute_dr_grpo_group_loss(act, ptr, yld, ref_act, ref_ptr, ref_yld, [tr_good, tr_bad])
        self.assertLess(info["max_rho_err"], 1e-5)
        self.assertFalse(info["all_equal_group"])
        loss.backward()
        # Increasing HOLD logit at t=3 & ptr=3 at t=3 must reduce loss (negative grad!)
        self.assertLess(act.grad[0, 3, hold_id].item(), 0.0)
        self.assertLess(ptr.grad[0, 3, 3].item(), 0.0)
        # Increasing WAIT logit at t=3 (where tr_bad missed) must increase loss (positive grad!)
        self.assertGreater(act.grad[0, 3, wait_id].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
