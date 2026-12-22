#!/usr/bin/env python3
"""Export a clean, HuggingFace-ready PA-9B v4.2 Delta Weight Bundle (LoRA + 0-Token Heads only).

Does NOT redistribute base AmphionLive-1.0-9B / Qwen3.5 weights. Produces a self-contained
directory (~350-450 MB) with SHA-256 manifest, pa9b_config.json, and Model Card README.md.

Usage:
    python scripts/export_hf_delta_bundle.py \
        --m2-dir /content/drive/MyDrive/pa9b/v4_2_run/m2 \
        --group G1 \
        --out-dir ./release_bundle/pa9b-v4.2-delta
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Package PA-9B v4.2 delta weights for open-source release.")
    ap.add_argument("--m2-dir", required=True, help="Directory containing pa9b_m2_<GROUP>_lora.safetensors and _heads.pt")
    ap.add_argument("--group", default="G1", choices=["S", "R", "G1"], help="Winning M2 group to export (default: G1)")
    ap.add_argument("--out-dir", default=str(ROOT / "release_bundle/pa9b-v4.2-delta"))
    ap.add_argument("--model-card", default=str(ROOT / "docs/MODEL_CARD.md"))
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    args = ap.parse_args()

    m2_dir = Path(args.m2_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lora_src = m2_dir / f"pa9b_m2_{args.group}_lora.safetensors"
    heads_src = m2_dir / f"pa9b_m2_{args.group}_heads.pt"
    if not lora_src.is_file():
        raise FileNotFoundError(f"Missing LoRA file: {lora_src}")
    if not heads_src.is_file():
        raise FileNotFoundError(f"Missing heads checkpoint: {heads_src}")

    lora_dst = out_dir / "adapter_lora.safetensors"
    heads_dst = out_dir / "pa9b_heads.pt"
    shutil.copy2(lora_src, lora_dst)
    shutil.copy2(heads_src, heads_dst)

    # Extract lightweight metadata from heads checkpoint (if torch is installed)
    meta = {
        "schema": "pa9b_delta_bundle_v4_2",
        "version": "0.4.2",
        "exported_group": args.group,
        "base_model": {
            "duplex_checkpoint": "AmphionLive/AmphionLive-1.0-9B",
            "duplex_revision": "c3f73fd9",
            "text_backbone": "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B",
            "backbone_arch": "Qwen3.5-9B Hybrid (8 Full-Attention + 24 GatedDeltaNet)",
            "speech_encoder": "nvidia/nemotron-3.5-asr-streaming-0.6b (att_context_size=[56, 0], 80ms/frame)",
            "lora_rank": 64,
            "lora_alpha": 32,
            "lora_modules": 248,
        },
        "architecture": {
            "use_kv_prefill": True,
            "table_contrastive_slot_keys": True,
            "decoupled_9b_anchored_pointer": True,
            "channel2_audio_window_frames": 46,
            "channel2_audio_window_layers": 3,
            "dual_row_clean_ear_verify": True,
        },
        "calibrated_thresholds": {
            "scalar_act_th": 0.88,
            "yield_th": 0.35,
            "per_action_th": {"HOLD": 0.84, "PREPARE": 0.84, "COMMIT": 0.84, "SUPERSEDE": 0.84, "CANCEL": 0.84},
        },
    }

    try:
        import torch

        hs = torch.load(heads_dst, map_location="cpu", weights_only=False)
        if "calibrated_threshold" in hs:
            meta["calibrated_thresholds"]["scalar_act_th"] = float(hs["calibrated_threshold"])
        if "calibrated_yield_threshold" in hs:
            meta["calibrated_thresholds"]["yield_th"] = float(hs["calibrated_yield_threshold"])
        if hs.get("calibrated_thresholds_by_action"):
            meta["calibrated_thresholds"]["per_action_th"] = hs["calibrated_thresholds_by_action"]
        if hs.get("fusion") and "open_user_scale" in hs["fusion"]:
            meta["open_user_scale"] = round(float(hs["fusion"]["open_user_scale"].item()), 6)
        head_params = sum(
            v.numel()
            for sec in ("task_encoder", "state_adapter", "tx_head", "control_head", "fusion")
            if isinstance(hs.get(sec), dict)
            for v in hs[sec].values()
            if hasattr(v, "numel")
        )
        meta["head_param_count"] = int(head_params)
    except Exception as exc:
        meta["torch_inspect_note"] = f"skipped ({exc})"

    cfg_path = out_dir / "pa9b_config.json"
    cfg_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Copy Model Card as HuggingFace README.md, plus LICENSE, NOTICE, and hero figures
    mc = Path(args.model_card)
    if mc.is_file():
        shutil.copy2(mc, out_dir / "README.md")
    for legal_name in ("LICENSE", "NOTICE"):
        lp = ROOT / legal_name
        if lp.is_file():
            shutil.copy2(lp, out_dir / legal_name)
    img_out = out_dir / "images"
    img_out.mkdir(exist_ok=True)
    for img_name in ("case_F0.png", "case_O3.png"):
        ip = ROOT / "docs" / "images" / img_name
        if ip.is_file():
            shutil.copy2(ip, img_out / img_name)

    # Optionally include verified v4.2 benchmark JSONs
    res_dir = Path(args.results_dir)
    bench_out = out_dir / "benchmarks"
    bench_out.mkdir(exist_ok=True)
    for fname in (
        "v4_2_m1_report.json",
        "v4_2_m2_report.json",
        "v4_2_streaming_kv_bench.json",
        "v4_2_m4_edge_prosody.json",
        "v4_2_m4_gtts.json",
        "v4_2_base_retention.json",
    ):
        fp = res_dir / fname
        if fp.is_file():
            shutil.copy2(fp, bench_out / fname)

    # Build SHA-256 manifest for reproducible downloads
    files_manifest = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            files_manifest.append({
                "path": str(p.relative_to(out_dir)),
                "bytes": p.stat().st_size,
                "sha256": _sha256(p),
            })
    manifest = {
        "bundle": "pa9b-v4.2-delta",
        "total_bytes": sum(x["bytes"] for x in files_manifest),
        "files": files_manifest,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[EXPORT] Created PA-9B v4.2 delta bundle at {out_dir}")
    print(f"[EXPORT] Total size: {manifest['total_bytes'] / (1024**2):.2f} MiB ({len(files_manifest)} files)")


if __name__ == "__main__":
    main()
