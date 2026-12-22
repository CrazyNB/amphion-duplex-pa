#!/usr/bin/env python3
"""Zero-GPU reproducibility script: parses archived results/*.json and reproduces EVERY table
reported in README.md and docs/TECHNICAL_REPORT.md.

Usage:
    python scripts/reproduce_tables.py
    python scripts/reproduce_tables.py --verify
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _load(name: str) -> dict:
    p = RESULTS / name
    if not p.is_file():
        raise FileNotFoundError(f"Missing archived benchmark file: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _parse_frac(s: str) -> tuple[int, int]:
    a, b = s.split("/")
    return int(a), int(b)


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce and verify all PA-9B benchmark tables from results/*.json.")
    ap.add_argument("--verify", action="store_true", help="Assert key published invariants and exit non-zero on mismatch")
    args = ap.parse_args()

    # 1. M0 Non-Blocking Dual-Row Probe
    m0 = _load("m0_g4_report.json")
    p1 = m0["probe1"]
    bb = p1["blocking_benchmark"]
    print("=== [Table 1] M0 Hardware Probe (RTX PRO 6000 96GB) ===")
    print(f"  b=1 step p50={bb['b1_step_ms']['p50']} ms | b=2 step p50={bb['b2_step_ms']['p50']} ms")
    for alen in ("8", "32", "128"):
        a = bb["arg_lengths"][alen]
        print(
            f"  arg_len={alen:>3s} tok: serial_block={a['serial_block_ms']:7.2f} ms (backlog={a['serial_audio_backlog_frames']:2d}f)"
            f" vs async_fork={a['async_fork_ms']:.2f} ms (backlog={a['async_max_audio_backlog_frames']}f)"
        )

    # 2. M1 + M2 Progression (v3 -> v4 -> v4.1 -> v4.2)
    print("\n=== [Table 2] M1 & M2 Progression (v3 -> v4 -> v4.1 -> v4.2) ===")
    print(f"{'Ver':<5s} {'PtrLoss':>8s} {'Winner':<6s} {'DevScore':>8s} {'Dev_T':>7s} {'Cal_T':>7s} {'Dev_L':>7s} {'KeepTalk':>9s} {'WrongTgt':>8s} {'SUPERSEDE':>9s} {'HardErrs':>9s}")
    m2_stats = {}
    for ver in ("v3", "v4", "v4_1", "v4_2"):
        m1 = _load(f"{ver}_m1_report.json")
        m2 = _load(f"{ver}_m2_report.json")
        ptr_last = m1["phase_b_history"][-1]["train_loss"]["ptr"]
        wg = m2["selected_winner"]["group"]
        wscore = m2["selected_winner"]["dev_score"]
        ev = m2["groups"][wg]["eval"]
        dt = ev["dev"]
        ct = ev["cal"]
        dl = ev["dev_listen"]
        o = dt["orthogonality"]
        sup_acc = dt["by_action"]["SUPERSEDE"]["acc"]
        hard_r = m2["groups"]["R"]["train"]["hard_collected"]
        m2_stats[ver] = (ptr_last, wg, wscore, dt["overall_act_ptr_acc"], ct["overall_act_ptr_acc"], sup_acc, hard_r)
        print(
            f"{ver:<5s} {ptr_last:8.4f} {wg:<6s} {wscore:8.4f} {dt['overall_act_ptr_acc']*100:6.2f}% "
            f"{ct['overall_act_ptr_acc']*100:6.2f}% {dl['overall_act_ptr_acc']*100:6.2f}% "
            f"{o['keep_talk_hold_ok']:>2d}/{o['keep_talk_hold_n']:<2d}     {o['keep_talk_wrong_target']:>8d} "
            f"{sup_acc*100:8.1f}% {hard_r:>5d}/2400"
        )

    # 3. Strictly Locked-Vault M4 (72 Blind Tests across Edge + gTTS, Clean + 10dB Noise)
    print("\n=== [Table 3] Strictly Locked-Vault M4 (72 Blind Tests, 0 Leakage) ===")
    print(f"{'Model':<18s} {'Listen/72':>10s} {'Talk/72':>10s} {'L1_T/24':>9s} {'L2_T/24':>9s} {'EdgeC':>6s} {'EdgeN':>6s} {'gTTSC':>6s} {'gTTSN':>6s} {'JSON':>5s} {'Leaks':>5s}")
    m4_totals = {}
    configs = [
        ("v2.1", "v2_1_m4_true_ood_edge_prosody.json", "v2_1_m4_true_ood_gtts.json", False),
        ("v3", "v3_m4_edge_prosody.json", "v3_m4_gtts.json", False),
        ("v4", "v4_m4_edge_prosody.json", "v4_m4_gtts.json", False),
        ("v4.1", "v4_1_m4_edge_prosody.json", "v4_1_m4_gtts.json", False),
        ("v4.2 (Pure 0T)", "v4_2_m4_edge_prosody.json", "v4_2_m4_gtts.json", False),
        ("v4.2 (Dual-Row)", "v4_2_m4_edge_prosody.json", "v4_2_m4_gtts.json", True),
    ]
    for label, f_edge, f_gtts, use_dr in configs:
        de, dg = _load(f_edge)["summary"], _load(f_gtts)["summary"]
        tkey = "total_talk_dual_row_ok" if use_dr else "total_talk_ok"
        lkey = "talk_dual_row_ok" if use_dr else "talk_ok"
        conds = [de["clean"], de["noisy"], dg["clean"], dg["noisy"]]
        tot_l = sum(_parse_frac(c["total_listen_ok"])[0] for c in conds)
        tot_t = sum(_parse_frac(c[tkey])[0] for c in conds)
        l1_t = sum(c["by_layer"]["unseen_domains"][lkey] for c in conds)
        l2_t = sum(c["by_layer"]["structural_extrapolation"][lkey] for c in conds)
        leaks = sum(c["total_arb_leaks"] for c in conds)
        js = de["unseen_tool_arg_delta"]["exact_match"]
        m4_totals[label] = (tot_l, tot_t, l1_t, l2_t, leaks)
        print(
            f"{label:<18s} {tot_l:>2d}/72({tot_l/72*100:4.1f}%) {tot_t:>2d}/72({tot_t/72*100:4.1f}%) "
            f"{l1_t:>2d}/24    {l2_t:>2d}/24    {de['clean'][tkey]:>6s} {de['noisy'][tkey]:>6s} "
            f"{dg['clean'][tkey]:>6s} {dg['noisy'][tkey]:>6s} {js:>5s} {leaks:>5d}"
        )

    # 4. Real A100 Streaming KV-Cache + CUDA Graph + Row-1 Clean-Ear Benchmarks
    kv41 = _load("v4_1_streaming_kv_bench.json")
    kv42 = _load("v4_2_streaming_kv_bench.json")
    print("\n=== [Table 4] Real A100-SXM4-80GB Streaming KV-Cache Infra ===")
    print(f"  [TASKS] Prefix Chunked Prefill (93 tok):  {kv42['task_prefix_kv_prefill']['serial_1tok_p50_ms']} ms -> {kv42['task_prefix_kv_prefill']['chunked_prefill_p50_ms']} ms ({kv42['task_prefix_kv_prefill']['speedup_x']}x)")
    print(f"  Row-1 tool_delta Header Prefill (23 tok): {kv42['row1_arg_header_prefill']['serial_1tok_p50_ms']} ms -> {kv42['row1_arg_header_prefill']['chunked_prefill_p50_ms']} ms ({kv42['row1_arg_header_prefill']['speedup_x']}x)")
    print(f"  Channel-2 KV CUDA Graph (isolated A100):  {kv41['channel2_audio_window_kv']['legacy_46f_recompute_p50_ms']} ms -> {kv41['channel2_audio_window_kv']['v4_cached_cuda_graph_p50_ms']} ms ({kv41['channel2_audio_window_kv']['cuda_graph_speedup_vs_legacy_x']}x, 48 KiB)")
    print(f"  Row-1 Clean-Ear CoW Verify (32f / 64f):   {kv42['row1_clean_ear_cow_verify']['32f_2560ms_audio']['verify_0token_p50_ms']} ms / {kv42['row1_clean_ear_cow_verify']['64f_5120ms_audio']['verify_0token_p50_ms']} ms")
    print(f"  8-Layer Sink+Window Eviction (2560->2141): {kv42['sink_window_eviction']['compact_all_8_layers_ms']} ms (bit-exact={kv42['sink_window_eviction']['sink_bit_exact_preserved']})")
    print(f"  CoW Hybrid Fork at 2K (8 full + 24 lin):  shares {kv42['cow_hybrid_fork_at_2k']['shared_8_full_attn_kv_mib']} MiB, copies {kv42['cow_hybrid_fork_at_2k']['copied_24_deltanet_mib']} MiB ({kv42['cow_hybrid_fork_at_2k']['copy_bytes_saved_pct']}% saved)")

    # 5. Base Model Retention Probe
    print("\n=== [Table 5] Base Model Chat Retention Probe (vs Original C0) ===")
    ret_map = {}
    for ver in ("v3", "v4", "v4_1", "v4_2"):
        r = _load(f"{ver}_base_retention.json")
        ret_map[ver] = (r["mean_kl_vs_c0"], r["mean_top1_agree_c0"], r["fusion_open_user_scale"])
        print(f"  {ver:<5s}: Top-1 Agree = {r['mean_top1_agree_c0']*100:.2f}% | Mean KL = {r['mean_kl_vs_c0']:.4f} | open_user_scale = {r['fusion_open_user_scale']:.5f}")

    if args.verify:
        assert m2_stats["v4_2"][1] == "G1", "Expected v4.2 M2 winner G1"
        assert m2_stats["v4_2"][3] >= 0.72, "Expected v4.2 dev_T >= 72%"
        assert m4_totals["v4.2 (Pure 0T)"][1] == 35, "Expected v4.2 Pure 0-Token M4 Talkover = 35/72"
        assert m4_totals["v4.2 (Dual-Row)"][1] == 42, "Expected v4.2 Dual-Row M4 Talkover = 42/72"
        assert all(v[4] == 0 for v in m4_totals.values()), "Expected 0 arbiter leaks across all models"
        assert ret_map["v4_2"][1] >= 0.93, "Expected v4.2 base retention >= 93%"
        assert kv41["channel2_audio_window_kv"]["v4_cached_cuda_graph_p50_ms"] < 0.50, "Expected isolated CUDA Graph < 0.5ms"
        print("\n[VERIFY] ALL PUBLISHED TABLE INVARIANTS PASSED 100%!")


if __name__ == "__main__":
    main()
