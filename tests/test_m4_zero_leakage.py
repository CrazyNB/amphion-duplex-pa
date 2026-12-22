"""Strict Anti-Contamination Gate: verifies ZERO leakage between v3 training/dev/cal and Locked-Vault M4."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pa9b.data_gen_v3 import (
    EDGE_CAL_EN,
    EDGE_CAL_ZH,
    EDGE_DEV_EN,
    EDGE_DEV_ZH,
    EDGE_TRAIN_EN,
    EDGE_TRAIN_ZH,
    KOKORO_CAL_EN,
    KOKORO_CAL_ZH,
    KOKORO_DEV_EN,
    KOKORO_DEV_ZH,
    KOKORO_TRAIN_EN,
    KOKORO_TRAIN_ZH,
    M4_LOCKED_TOOLS,
    TOOL_REGISTRY_V3,
    generate_v3_dataset,
)

M4_LOCKED_VOICES = frozenset({
    "zh-CN-YunxiaNeural",
    "zh-CN-liaoning-XiaobeiNeural",
    "en-US-AndrewNeural",
    "en-GB-SoniaNeural",
})


class TestM4ZeroLeakage(unittest.TestCase):
    def test_v3_registry_disjoint_from_m4_tools(self):
        self.assertTrue(M4_LOCKED_TOOLS.isdisjoint(TOOL_REGISTRY_V3.keys()))
        self.assertEqual(len(TOOL_REGISTRY_V3), 16)

    def test_v3_voices_disjoint_across_splits_and_m4(self):
        tr = set(EDGE_TRAIN_ZH + EDGE_TRAIN_EN + KOKORO_TRAIN_ZH + KOKORO_TRAIN_EN)
        dv = set(EDGE_DEV_ZH + EDGE_DEV_EN + KOKORO_DEV_ZH + KOKORO_DEV_EN)
        cl = set(EDGE_CAL_ZH + EDGE_CAL_EN + KOKORO_CAL_ZH + KOKORO_CAL_EN)
        self.assertTrue(tr.isdisjoint(dv))
        self.assertTrue(tr.isdisjoint(cl))
        self.assertTrue(dv.isdisjoint(cl))
        self.assertTrue(tr.isdisjoint(M4_LOCKED_VOICES))
        self.assertTrue(dv.isdisjoint(M4_LOCKED_VOICES))
        self.assertTrue(cl.isdisjoint(M4_LOCKED_VOICES))

    def test_v3_generated_episodes_zero_contamination_and_balanced(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            stats = generate_v3_dataset(out, train_families=80, dev_families=20, cal_families=20, seed=12345)
            self.assertEqual(stats["train"]["n"], 320)
            self.assertEqual(stats["dev"]["n"], 80)
            self.assertEqual(stats["cal"]["n"], 80)
            # Must cover K=1..6 and same_tool pairs
            self.assertIn("5", stats["train"]["by_k"])
            self.assertIn("6", stats["train"]["by_k"])
            self.assertGreater(stats["train"]["by_scenario"]["same_tool"], 40)
            # Verify zero M4 tool, zero M4 voice, zero gTTS, and valid arg_row on SUPERSEDE
            supersede_with_arg = 0
            for sp in ("train", "dev", "cal"):
                for line in (out / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines():
                    ep = json.loads(line)
                    self.assertNotEqual(ep["tts_engine"], "gtts")
                    self.assertNotIn(ep["voice"], M4_LOCKED_VOICES)
                    for t in ep["initial_tasks"]:
                        self.assertNotIn(t["tool_name"], M4_LOCKED_TOOLS)
                        self.assertIn(t["tool_name"], TOOL_REGISTRY_V3)
                    if ep["supervision"]["action"] == "SUPERSEDE":
                        self.assertIsNotNone(ep["arg_row"])
                        self.assertIn("fields", ep["arg_row"])
                        self.assertIn("delta_json", ep["arg_row"])
                        supersede_with_arg += 1
            self.assertGreater(supersede_with_arg, 20)


if __name__ == "__main__":
    unittest.main()
