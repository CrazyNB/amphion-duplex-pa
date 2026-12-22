#!/usr/bin/env python3
"""Single-command inference CLI for PA-9B v4.2 on any real or synthetic WAV recording.

Runs:
  1. Strict 80ms causal Nemotron streaming audio encoding (`att_context_size=[56, 0]`).
  2. `[TASKS]` KV-Cache prefix prefill + Layer-32 contextualized task-table encoding.
  3. 0-Token Dual-Channel action + pointer + semantic yield scan (`pure_0token` or `dual_row`).
  4. Deterministic `TransactionArbiter` safety check (T2 credential gate & human-ownership lock).

Example:
    PYTHONPATH=upstream/AmphionLive/model_serving:src python scripts/pa9b_infer_wav.py \
        --wav my_interrupt.wav \
        --tasks examples/sample_tasks.json \
        --bundle ./release_bundle/pa9b-v4.2-delta \
        --config /content/m0_model.yaml \
        --checkpoint /content/weights/AmphionLive-1.0-9B-unmerged \
        --amphion-root /content/AmphionLive \
        --speaking \
        --mode dual_row
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pa9b.schema import (
    ID_TO_ACTION,
    AuthCredential,
    RiskTier,
    TaskRecord,
    TaskStage,
    TransactionArbiter,
)
from pa9b.streaming_kv import causal_dual_row_verify, format_task_prefix
from pa9b.train_m1 import _scan_first_trigger, build_task_tensors, load_unmerged_trainable_pa9b
from pa9b.trainable_model import iter_lora_modules


def _load_16k_mono(wav_path: Path) -> np.ndarray:
    wav, sr = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr == 16000:
        return wav
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path), "-ar", "16000", "-ac", "1", tmp.name],
            check=True,
        )
        out, _ = sf.read(tmp.name, dtype="float32")
    return out


def _resolve_weights(bundle: Path, heads_name: str, lora_name: str) -> tuple[Path, Path]:
    if (bundle / "adapter_lora.safetensors").is_file() and (bundle / "pa9b_heads.pt").is_file():
        return bundle / "adapter_lora.safetensors", bundle / "pa9b_heads.pt"
    return bundle / lora_name, bundle / heads_name


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser(description="Run PA-9B v4.2 on a real WAV file + JSON task table.")
    ap.add_argument("--wav", required=True, help="Path to user speech WAV file (auto-resampled to 16kHz mono)")
    ap.add_argument("--tasks", required=True, help="JSON file with active tasks (see examples/sample_tasks.json)")
    ap.add_argument("--bundle", required=True, help="Path to PA-9B v4.2 delta bundle or M2 checkpoint dir")
    ap.add_argument("--heads-name", default="pa9b_m2_G1_heads.pt")
    ap.add_argument("--lora-name", default="pa9b_m2_G1_lora.safetensors")
    ap.add_argument("--amphion-root", default="/content/AmphionLive")
    ap.add_argument("--config", default="/content/m0_model.yaml")
    ap.add_argument("--checkpoint", default="/content/weights/AmphionLive-1.0-9B-unmerged")
    ap.add_argument("--speaking", action="store_true", help="Simulate TALKOVER mode (assistant actively speaking)")
    ap.add_argument("--speech-start-s", type=float, default=0.0, help="Timestamp (s) when assistant starts talking")
    ap.add_argument("--mode", choices=["pure_0token", "dual_row"], default="dual_row")
    ap.add_argument("--lang", choices=["zh", "en", "mix"], default="zh")
    ap.add_argument("--act-th", type=float, default=None, help="Override calibrated action threshold")
    ap.add_argument("--yld-th", type=float, default=None, help="Override calibrated yield threshold")
    ap.add_argument("--out-json", default="", help="Optional path to save detailed JSON output")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(args.amphion_root) / "model_serving"))
    from safetensors.torch import load_file
    from amphionlive1 import fused_norm
    from amphionlive1.encoder import NemotronStreamingEncoder

    if fused_norm.installed():
        fused_norm.uninstall()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    task_spec = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    tasks = task_spec["tasks"] if isinstance(task_spec, dict) and "tasks" in task_spec else task_spec
    trusted = task_spec.get("trusted_credential") if isinstance(task_spec, dict) else None
    has_auth_tid = trusted["task_id"] if trusted else None

    # 1. Encode 80ms strictly causal Nemotron features
    wav = _load_16k_mono(Path(args.wav))
    enc = NemotronStreamingEncoder(cfg["speech_encoder_path"], att_context_size=[56, 0]).to(device).eval()
    t_wav = torch.from_numpy(wav).to(device)[None]
    t_len = torch.tensor([len(wav)], dtype=torch.long, device=device)
    feats_b, flen = enc(t_wav, t_len)
    feats = feats_b[0, : int(flen[0].item())].float()
    T = int(feats.shape[0])
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Load PA-9B v4.2 (base 9B + unmerged LoRA + Dual-Channel/Pointer heads)
    lora_p, heads_p = _resolve_weights(Path(args.bundle), args.heads_name, args.lora_name)
    pa_model, tokenizer, _ = load_unmerged_trainable_pa9b(cfg, Path(args.checkpoint), Path(args.amphion_root), device)
    warm_lora = load_file(lora_p)
    for name, mod in iter_lora_modules(pa_model.causal_lm):
        ka, kb = f"base_model.model.{name}.lora_A.weight", f"base_model.model.{name}.lora_B.weight"
        mod.lora_A.copy_(warm_lora[ka].to(device=mod.lora_A.device, dtype=mod.lora_A.dtype))
        mod.lora_B.copy_(warm_lora[kb].to(device=mod.lora_B.device, dtype=mod.lora_B.dtype))

    hs = torch.load(heads_p, map_location=device, weights_only=False)
    pa_model.task_encoder.load_state_dict(hs["task_encoder"])
    pa_model.state_adapter.load_state_dict(hs["state_adapter"])
    pa_model.tx_head.load_state_dict(hs["tx_head"])
    pa_model.control_head.load_state_dict(hs["control_head"])
    if hs.get("fusion") is not None and pa_model.fusion is not None:
        pa_model.fusion.load_state_dict(hs["fusion"])
    pa_model.eval()

    act_th = float(args.act_th if args.act_th is not None else hs.get("calibrated_threshold", 0.88))
    yld_th = float(args.yld_th if args.yld_th is not None else hs.get("calibrated_yield_threshold", 0.35))
    th_by_act = None if args.act_th is not None else hs.get("calibrated_thresholds_by_action")
    use_kv_prefill = bool(hs.get("use_kv_prefill", True))

    hidden = int(pa_model.causal_lm.config.hidden_size)
    pad_id = int(tokenizer.pad_token_id)
    embed_fn = pa_model.causal_lm.get_input_embeddings()
    K_max = max(2, len(tasks))
    desc_emb, stage_ids, tier_ids, flags, tmask, tid_to_slot = build_task_tensors(
        tasks, T, K_max, embed_fn, tokenizer, device, hidden, has_auth_tid=has_auth_tid
    )
    slot_to_tid = {v: k for k, v in tid_to_slot.items()}
    task_prefix_ids, task_slot_spans = None, None
    if use_kv_prefill and tasks:
        spec = format_task_prefix(tasks, tokenizer, has_auth_tid=has_auth_tid, max_tasks=K_max)
        if spec.token_ids:
            task_prefix_ids = torch.tensor([spec.token_ids], dtype=torch.long, device=device)
            task_slot_spans = spec.slot_spans

    def _run_pass(speaking: bool):
        input_ids = torch.full((1, T), pad_id, dtype=torch.long, device=device)
        closed_mask = torch.ones((1, T), dtype=torch.bool, device=device)
        pb = torch.zeros((1, T, 2), dtype=torch.float32, device=device)
        if speaking:
            sp_start = min(T - 1, max(0, int(round(args.speech_start_s / 0.08))))
            closed_mask[0, sp_start:] = False
            rep = (
                "<|im_start|>assistant\n好的，我正在处理您的后台请求，请稍候。"
                if args.lang != "en"
                else "<|im_start|>assistant\nSure, I am working on your background tasks right now."
            )
            rtoks = tokenizer.encode(rep, add_special_tokens=False)
            n_rep = T - sp_start
            tiled = (rtoks * ((n_rep // max(1, len(rtoks))) + 1))[:n_rep]
            input_ids[0, sp_start:] = torch.tensor(tiled, dtype=torch.long, device=device)
            pb[0, sp_start:, 0] = 1.0
            pb[0, sp_start:, 1] = (torch.arange(n_rep, device=device, dtype=torch.float32) / 80.0).clamp(0.0, 1.0)
        amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        with torch.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            out = pa_model.forward_main_rows(
                input_ids=input_ids,
                user_frames=feats.unsqueeze(0),
                closed_mask=closed_mask,
                task_desc_emb=desc_emb,
                stage_ids=stage_ids,
                tier_ids=tier_ids,
                task_flags=flags,
                task_mask=tmask,
                playback_feats=pb,
                condition_action_ids=None,
                task_prefix_ids=task_prefix_ids,
                task_slot_spans=task_slot_spans,
            )
        return (
            F.softmax(out["act_logits"][0].float(), dim=-1),
            F.softmax(out["ptr_logits"][0].float(), dim=-1),
            out["yield_logits"][0].float().sigmoid(),
        )

    ap_main, pp_main, yp_main = _run_pass(args.speaking)
    row1_calls = 0
    if args.speaking and args.mode == "dual_row":
        ap_clean, pp_clean, _ = _run_pass(False)
        trig_f, pred_act, pred_ptr, row1_calls = causal_dual_row_verify(
            ap_main,
            pp_main,
            lambda tc: (ap_clean[tc], pp_clean[tc]),
            slot_to_tid,
            act_threshold=act_th,
            act_thresholds_by_name=th_by_act,
        )
    else:
        trig_f, pred_act, pred_ptr = _scan_first_trigger(
            ap_main, pp_main, slot_to_tid, act_threshold=act_th, act_thresholds_by_name=th_by_act
        )

    y_max = float(yp_main.max().item()) if args.speaking else 0.0
    y_fired = (y_max >= yld_th) if args.speaking else False

    # 3. Deterministic TransactionArbiter enforcement
    reg = {
        t["tool_name"]: {"tier": t["tier"], "required_fields": list(t.get("args", {}).keys())}
        for t in tasks
    }
    arb = TransactionArbiter(reg)
    for t in tasks:
        arb.register_initial_task(
            TaskRecord(
                t["task_id"],
                t["tool_name"],
                RiskTier(t["tier"]),
                int(t.get("epoch", 1)),
                TaskStage(t["stage"]),
                dict(t.get("args", {})),
                tuple(t.get("args", {}).keys()),
                bool(t.get("args_complete", True)),
                human_owned=(t["stage"] == "HUMAN_TAKEN_OVER"),
            )
        )
    if trusted:
        arb.issue_credential(
            AuthCredential("trusted_1", trusted["task_id"], int(trusted["epoch"]), trusted["args_hash"], 999999)
        )
    arb_res = None
    if pred_act != "WAIT":
        tn = arb.tasks[pred_ptr].tool_name if pred_ptr in arb.tasks else tasks[0]["tool_name"]
        rec = arb.propose(pred_act, task_id=pred_ptr, tool_name=tn, now_ms=int((trig_f or 0) * 80))
        arb_res = {"accepted": rec.accepted, "dispatched": rec.dispatched, "reason": rec.reason}

    # Summarize peak action probabilities
    max_p, max_cls = ap_main[2:, 1:].max(dim=-1)
    top_val, top_idx = max_p.max(dim=0)
    top_act = ID_TO_ACTION[int(max_cls[int(top_idx.item())].item()) + 1]

    result = {
        "wav": str(args.wav),
        "duration_s": round(len(wav) / 16000.0, 2),
        "frames_80ms": T,
        "speaking_mode": args.speaking,
        "verify_mode": args.mode if args.speaking else "listen",
        "decision": {
            "action": pred_act,
            "target_task_id": pred_ptr,
            "trigger_frame": trig_f,
            "trigger_time_s": round(trig_f * 0.08, 2) if trig_f is not None else None,
            "yield_fired": y_fired,
            "yield_max_prob": round(y_max, 4),
            "row1_clean_ear_calls": row1_calls,
            "peak_non_wait": f"{top_act}:{float(top_val.item()):.3f}",
        },
        "arbiter": arb_res,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
