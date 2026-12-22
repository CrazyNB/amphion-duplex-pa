#!/usr/bin/env python3
"""Crash-safe Flight Recorder & Full Telemetry Persistence for PA-9B Live Server.

Every WebSocket live session and REST run (`preset_replay`, `eval_wav`, `tool_exec`,
`arg_delta`) writes a dedicated run folder under `RUN_LOGS_DIR`:

    <RUN_LOGS_DIR>/<YYYYMMDD_HHMMSS>_<kind>_<shortid>/
        events.jsonl     # append-only, flushed per line: ALL config, param_change
                         # (before -> after), yield, row1_clean_ear, arbiter_decision,
                         # arg_delta, tool_exec_*, kv_injected, assistant_reply, errors
        frames.jsonl     # 100% lossless per-80ms-frame telemetry (probs, logits, gates, lat_ms)
        user_audio.wav   # 16kHz mono PCM captured during the session (for offline repro)
        summary.json     # live-updated & finalized diagnostic summary

Provides query helpers for `/api/runs`, `/api/runs/latest`, `/api/runs/{run_id}`,
and `/api/runs/{run_id}/audio.wav` so every single run can be audited post-hoc.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

DEFAULT_RUN_LOGS_DIR = Path(os.environ.get("PA9B_RUN_LOGS_DIR", "/content/pa9b_work/run_logs"))
DEFAULT_DRIVE_LOGS_DIR = Path(os.environ.get("PA9B_DRIVE_LOGS_DIR", "/content/drive/MyDrive/pa9b/run_logs"))
MAX_AUDIO_SAMPLES = 16000 * 300  # cap per-session WAV at 5 minutes (~9.6 MB)


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _local_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _pct(vals: list[float], p: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(float(s[idx]), 2)


class SessionFlightRecorder:
    """Thread-safe, line-flushed flight recorder for one PA-9B run."""

    def __init__(
        self,
        *,
        kind: str,
        root_dir: Path = DEFAULT_RUN_LOGS_DIR,
        drive_dir: Optional[Path] = DEFAULT_DRIVE_LOGS_DIR,
        client_info: Optional[dict[str, Any]] = None,
    ):
        self.kind = kind
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.drive_root = Path(drive_dir) if drive_dir else None
        self.run_id = f"{_local_stamp()}_{kind}_{uuid.uuid4().hex[:6]}"
        self.run_dir = self.root_dir / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.events_path = self.run_dir / "events.jsonl"
        self.frames_path = self.run_dir / "frames.jsonl"
        self.summary_path = self.run_dir / "summary.json"
        self.audio_path = self.run_dir / "user_audio.wav"

        self._lock = threading.Lock()
        self._sync_lock = threading.Lock()
        self._last_drive_sync_mono = 0.0
        self._drive_status: dict[str, Any] = {
            "enabled": bool(self.drive_root),
            "target_dir": str(self.drive_root / self.run_id) if self.drive_root else None,
            "synced": False,
            "synced_at": None,
            "sync_ms": None,
            "files_synced": [],
            "error": None,
        }
        self._assistant_audio_files: list[str] = []
        self._event_seq = 0
        self._closed = False
        self._started_mono = time.perf_counter()
        self.started_at = _utc_iso()

        self._events_fp = open(self.events_path, "a", encoding="utf-8", buffering=1)
        self._frames_fp = open(self.frames_path, "a", encoding="utf-8", buffering=1)
        self._wav_fp: Optional[wave.Wave_write] = None
        self._audio_samples = 0

        # Live diagnostic aggregates
        self._client_info = dict(client_info or {})
        self._frame_count = 0
        self._speech_frames = 0
        self._talkover_frames = 0
        self._lat_total: list[float] = []
        self._lat_enc: list[float] = []
        self._lat_row0: list[float] = []
        self._lat_head: list[float] = []
        self._max_backlog = 0
        self._peak_act_probs: dict[str, float] = {}
        self._peak_yield_prob: float = 0.0
        self._peak_rms: float = 0.0
        self._counts: dict[str, int] = {
            "config_updates": 0,
            "param_changes": 0,
            "yield_fired": 0,
            "row1_checks": 0,
            "arbiter_events": 0,
            "arbiter_accepted": 0,
            "arbiter_rejected": 0,
            "tasks_spawned": 0,
            "arg_deltas": 0,
            "tool_exec_started": 0,
            "tool_exec_done": 0,
            "tool_exec_cancelled": 0,
            "tool_exec_dropped": 0,
            "kv_injected": 0,
            "kv_injected_tokens": 0,
            "assistant_replies": 0,
            "errors": 0,
        }
        self._latest_config: dict[str, Any] = {}
        self._latest_tasks: list[dict[str, Any]] = []
        self._decisions_brief: list[dict[str, Any]] = []
        self._replies_brief: list[dict[str, Any]] = []
        self._tools_brief: list[dict[str, Any]] = []
        self._param_changes_brief: list[dict[str, Any]] = []
        self._errors_brief: list[str] = []
        self._end_reason: Optional[str] = None

        self.record_event("run_started", {"kind": kind, "client": self._client_info})
        self._write_summary_locked(status="active")

    def record_event(self, event_type: str, payload: dict[str, Any], *, t_frame: Optional[int] = None) -> dict[str, Any]:
        with self._lock:
            if self._closed:
                return {}
            self._event_seq += 1
            rec = {
                "seq": self._event_seq,
                "ts": _utc_iso(),
                "elapsed_s": round(time.perf_counter() - self._started_mono, 3),
                "t_frame": t_frame,
                "event": event_type,
                "data": payload,
            }
            self._events_fp.write(_safe_json(rec) + "\n")
            self._events_fp.flush()

            # Update live aggregates for fast /api/runs summary
            if event_type in ("config_init", "config_update"):
                self._counts["config_updates"] += 1
                self._latest_config = dict(payload)
                if isinstance(payload.get("tasks"), list):
                    self._latest_tasks = payload["tasks"]
            elif event_type == "param_change":
                self._counts["param_changes"] += 1
                self._param_changes_brief.append({
                    "seq": self._event_seq,
                    "t_frame": t_frame,
                    "param": payload.get("param"),
                    "before": payload.get("before"),
                    "after": payload.get("after"),
                    "source": payload.get("source"),
                })
            elif event_type == "yield_fired":
                self._counts["yield_fired"] += 1
                self._decisions_brief.append({"type": "YIELD", "t_frame": t_frame, **payload})
            elif event_type == "row1_clean_ear":
                self._counts["row1_checks"] += 1
            elif event_type == "arbiter_decision":
                self._counts["arbiter_events"] += 1
                if payload.get("accepted"):
                    self._counts["arbiter_accepted"] += 1
                else:
                    self._counts["arbiter_rejected"] += 1
                if isinstance(payload.get("tasks_snapshot"), list):
                    self._latest_tasks = payload["tasks_snapshot"]
                self._decisions_brief.append({
                    "type": "ARBITER",
                    "t_frame": t_frame,
                    "t_ms": payload.get("t_ms"),
                    "action": payload.get("action"),
                    "target": payload.get("target"),
                    "epoch": payload.get("epoch"),
                    "accepted": payload.get("accepted"),
                    "reason": payload.get("reason"),
                    "trigger_reason": payload.get("trigger_reason"),
                })
            elif event_type == "tasks_spawned":
                sp_list = payload.get("spawned") or []
                up_list = payload.get("updated") or []
                self._counts["tasks_spawned"] += len(sp_list)
                if isinstance(payload.get("tasks_snapshot"), list):
                    self._latest_tasks = payload["tasks_snapshot"]
                self._decisions_brief.append({
                    "type": "SPAWN",
                    "t_frame": t_frame,
                    "clause_text": payload.get("clause_text"),
                    "spawned": [f"{x['task_id']}:{x['tool_name']}({x['tier']})" for x in sp_list],
                    "updated": [f"{x['task_id']}:{x['tool_name']}" for x in up_list],
                    "elapsed_ms": payload.get("elapsed_ms"),
                })
            elif event_type == "arg_delta":
                self._counts["arg_deltas"] += 1
                if isinstance(payload.get("tasks_snapshot"), list):
                    self._latest_tasks = payload["tasks_snapshot"]
                ad = payload.get("arg_delta") or {}
                self._decisions_brief.append({
                    "type": "ARG_DELTA",
                    "t_frame": t_frame,
                    "task_id": ad.get("task_id"),
                    "tool_name": ad.get("tool_name"),
                    "changed_fields": payload.get("changed_fields"),
                    "raw_json": ad.get("raw_json"),
                    "elapsed_ms": ad.get("elapsed_ms"),
                    "inferred_reply": payload.get("inferred_reply"),
                })
            elif event_type == "tool_exec_start":
                self._counts["tool_exec_started"] += 1
            elif event_type == "tool_exec_done":
                self._counts["tool_exec_done"] += 1
                if isinstance(payload.get("tasks_snapshot"), list):
                    self._latest_tasks = payload["tasks_snapshot"]
                self._tools_brief.append({
                    "t_frame": t_frame,
                    "task_id": payload.get("task_id"),
                    "tool_name": payload.get("tool_name"),
                    "mode": payload.get("mode"),
                    "provider": payload.get("provider"),
                    "ok": payload.get("ok"),
                    "elapsed_ms": payload.get("elapsed_ms"),
                    "args_used": payload.get("args_used"),
                    "summary": payload.get("summary"),
                })
            elif event_type == "tool_exec_cancelled":
                self._counts["tool_exec_cancelled"] += 1
                self._tools_brief.append({
                    "t_frame": t_frame,
                    "task_id": payload.get("task_id"),
                    "status": "CANCELED",
                    "reason": payload.get("reason"),
                })
            elif event_type == "tool_exec_dropped":
                self._counts["tool_exec_dropped"] += 1
                self._tools_brief.append({
                    "t_frame": t_frame,
                    "task_id": payload.get("task_id"),
                    "status": "DROPPED",
                    "reason": payload.get("reason"),
                    "summary": payload.get("summary"),
                })
            elif event_type == "kv_injected":
                self._counts["kv_injected"] += 1
                self._counts["kv_injected_tokens"] += int(payload.get("tokens") or 0)
                if isinstance(payload.get("tasks_snapshot"), list):
                    self._latest_tasks = payload["tasks_snapshot"]
            elif event_type == "assistant_reply":
                self._counts["assistant_replies"] += 1
                rep = payload.get("reply") or payload
                self._replies_brief.append({
                    "t_frame": t_frame,
                    "reply_id": rep.get("reply_id"),
                    "source": rep.get("source"),
                    "text": rep.get("text"),
                    "tokens": rep.get("tokens_generated"),
                    "elapsed_ms": rep.get("elapsed_ms"),
                })
            elif event_type in ("error", "client_error"):
                self._counts["errors"] += 1
                self._errors_brief.append(str(payload.get("error") or payload)[:300])

            if event_type != "run_started":
                self._write_summary_locked(status="active")
            return rec

    def record_audio_chunk(self, pcm_16k: np.ndarray) -> None:
        if pcm_16k is None or pcm_16k.size == 0:
            return
        with self._lock:
            if self._closed or self._audio_samples >= MAX_AUDIO_SAMPLES:
                return
            rem = MAX_AUDIO_SAMPLES - self._audio_samples
            arr = pcm_16k.reshape(-1)[:rem]
            pcm_i16 = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)
            if self._wav_fp is None:
                self._wav_fp = wave.open(str(self.audio_path), "wb")
                self._wav_fp.setnchannels(1)
                self._wav_fp.setsampwidth(2)
                self._wav_fp.setframerate(16000)
            self._wav_fp.writeframes(pcm_i16.tobytes())
            self._audio_samples += int(pcm_i16.size)

    def record_assistant_audio(self, reply_id: Any, wav_bytes: bytes) -> Optional[str]:
        """Save synthesized assistant reply WAV alongside user_audio.wav for full two-way replay."""
        if not wav_bytes:
            return None
        fname = f"assistant_reply_{reply_id or int(time.time() * 1000)}.wav"
        p = self.run_dir / fname
        try:
            p.write_bytes(wav_bytes)
            with self._lock:
                if fname not in self._assistant_audio_files:
                    self._assistant_audio_files.append(fname)
            return fname
        except Exception:
            return None

    def _sync_to_drive_bg(self, *, final: bool = False) -> None:
        if self.drive_root is None:
            return
        # Guard against Drive not being mounted (e.g., local Mac unit tests)
        drive_anchor = self.drive_root
        while drive_anchor != drive_anchor.parent and not drive_anchor.exists():
            drive_anchor = drive_anchor.parent
        if str(self.drive_root).startswith("/content/drive/") and not Path("/content/drive/MyDrive").is_dir():
            self._drive_status["error"] = "drive_not_mounted"
            return

        def _worker() -> None:
            if not self._sync_lock.acquire(blocking=final):
                return
            t0 = time.perf_counter()
            try:
                dst = self.drive_root / self.run_id
                dst.mkdir(parents=True, exist_ok=True)
                copied: list[str] = []
                for f in sorted(self.run_dir.iterdir()):
                    if not f.is_file() or f.name.endswith(".tmp"):
                        continue
                    # Periodic checkpoint syncs skip still-open WAV header; final sync copies EVERYTHING!
                    if not final and f.name == "user_audio.wav":
                        continue
                    shutil.copy2(f, dst / f.name)
                    copied.append(f.name)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                with self._lock:
                    self._drive_status.update({
                        "synced": True,
                        "final_synced": bool(final),
                        "synced_at": _utc_iso(),
                        "sync_ms": elapsed_ms,
                        "files_synced": copied,
                        "error": None,
                    })
                    self._write_summary_locked(status="finished" if self._closed else "active", end_reason=self._end_reason)
                # Copy refreshed summary.json containing the drive sync timestamp
                if self.summary_path.is_file():
                    shutil.copy2(self.summary_path, dst / self.summary_path.name)
                if final:
                    print(f"[DRIVE-SYNC] {self.run_id} -> {dst} ({len(copied)} files, {elapsed_ms}ms)", flush=True)
            except Exception as exc:
                with self._lock:
                    self._drive_status["error"] = str(exc)[:200]
                print(f"[DRIVE-SYNC] WARN {self.run_id}: {exc}", flush=True)
            finally:
                self._sync_lock.release()

        threading.Thread(target=_worker, name=f"drive-sync-{self.run_id}", daemon=True).start()

    def record_frame(self, pkt: dict[str, Any]) -> None:
        with self._lock:
            if self._closed:
                return
            self._frame_count += 1
            rms = float(pkt.get("rms") or 0.0)
            if rms >= 0.015:
                self._speech_frames += 1
            if rms > self._peak_rms:
                self._peak_rms = round(rms, 4)
            if pkt.get("speaking"):
                self._talkover_frames += 1

            lat = pkt.get("lat_ms") or {}
            if "total" in lat:
                self._lat_total.append(float(lat["total"]))
                self._lat_enc.append(float(lat.get("enc", 0.0)))
                self._lat_row0.append(float(lat.get("row0", 0.0)))
                self._lat_head.append(float(lat.get("head", 0.0)))

            it = pkt.get("internals") or {}
            bl = int(it.get("backlog_frames") or 0)
            if bl > self._max_backlog:
                self._max_backlog = bl

            ap = pkt.get("act_probs") or {}
            for k, v in ap.items():
                fv = float(v)
                if fv > self._peak_act_probs.get(k, -1.0):
                    self._peak_act_probs[k] = round(fv, 4)

            yi = pkt.get("yield_info") or {}
            yp = float(yi.get("prob") if "prob" in yi else (pkt.get("yield_prob") or 0.0))
            if yp > self._peak_yield_prob:
                self._peak_yield_prob = round(yp, 4)

            # Write compact lossless frame row (avoid duplicating bulky row1_event/arbiter_event already in events.jsonl)
            row = {
                "t": pkt.get("t"),
                "t_ms": pkt.get("t_ms"),
                "rms": pkt.get("rms"),
                "mode": pkt.get("mode"),
                "speaking": pkt.get("speaking"),
                "lat_ms": lat,
                "act_probs": ap,
                "ptr_probs": pkt.get("ptr_probs"),
                "yield_info": yi if yi else {
                    "prob": pkt.get("yield_prob"),
                    "base_logit": pkt.get("yield_base_logit"),
                    "delta_logit": pkt.get("yield_delta_logit"),
                },
                "internals": it,
                "has_row1": bool(pkt.get("row1_event")),
                "has_arbiter": bool(pkt.get("arbiter_event")),
            }
            self._frames_fp.write(_safe_json(row) + "\n")
            if self._frame_count % 25 == 0:
                self._frames_fp.flush()
                self._write_summary_locked(status="active")
                now_m = time.perf_counter()
                if now_m - self._last_drive_sync_mono >= 20.0:
                    self._last_drive_sync_mono = now_m
                    self._sync_to_drive_bg(final=False)

    def _build_summary_locked(self, *, status: str, end_reason: Optional[str] = None) -> dict[str, Any]:
        dur_s = round(time.perf_counter() - self._started_mono, 2)
        return {
            "run_id": self.run_id,
            "kind": self.kind,
            "status": status,
            "started_at": self.started_at,
            "updated_at": _utc_iso(),
            "duration_s": dur_s,
            "end_reason": end_reason,
            "client": self._client_info,
            "drive_mirror": dict(self._drive_status),
            "audio": {
                "has_wav": self._audio_samples > 0,
                "audio_seconds": round(self._audio_samples / 16000.0, 2),
                "assistant_wavs": list(self._assistant_audio_files),
                "total_frames": self._frame_count,
                "speech_frames": self._speech_frames,
                "talkover_frames": self._talkover_frames,
                "peak_rms": self._peak_rms,
            },
            "latency_ms": {
                "total_p50": _pct(self._lat_total, 50),
                "total_p95": _pct(self._lat_total, 95),
                "total_max": round(max(self._lat_total), 2) if self._lat_total else None,
                "enc_p50": _pct(self._lat_enc, 50),
                "row0_p50": _pct(self._lat_row0, 50),
                "head_p50": _pct(self._lat_head, 50),
                "max_backlog_frames": self._max_backlog,
            },
            "peak_probs": {
                "actions": self._peak_act_probs,
                "yield": self._peak_yield_prob,
            },
            "counts": dict(self._counts),
            "latest_config": {
                k: v for k, v in self._latest_config.items() if k not in ("tasks", "prefix_text")
            },
            "latest_tasks": self._latest_tasks,
            "param_changes": self._param_changes_brief,
            "decisions": self._decisions_brief,
            "tool_execs": self._tools_brief,
            "replies": self._replies_brief,
            "errors": self._errors_brief,
        }

    def _write_summary_locked(self, *, status: str, end_reason: Optional[str] = None) -> None:
        summary = self._build_summary_locked(status=status, end_reason=end_reason)
        tmp = self.summary_path.with_suffix(".json.tmp")
        tmp.write_text(_safe_json(summary), encoding="utf-8")
        tmp.replace(self.summary_path)

    def finish(self, reason: str = "closed") -> dict[str, Any]:
        with self._lock:
            if self._closed:
                return json.loads(self.summary_path.read_text(encoding="utf-8")) if self.summary_path.is_file() else {}
            self._end_reason = reason
            self._event_seq += 1
            rec = {
                "seq": self._event_seq,
                "ts": _utc_iso(),
                "elapsed_s": round(time.perf_counter() - self._started_mono, 3),
                "t_frame": self._frame_count,
                "event": "run_ended",
                "data": {"reason": reason},
            }
            self._events_fp.write(_safe_json(rec) + "\n")
            self._events_fp.flush()
            self._frames_fp.flush()
            self._write_summary_locked(status="finished", end_reason=reason)
            summary = self._build_summary_locked(status="finished", end_reason=reason)
            self._closed = True
            try:
                self._events_fp.close()
            except Exception:
                pass
            try:
                self._frames_fp.close()
            except Exception:
                pass
            if self._wav_fp is not None:
                try:
                    self._wav_fp.close()
                except Exception:
                    pass
                self._wav_fp = None
        # Fire completely non-blocking final mirror to Google Drive AFTER closing all file handles!
        self._sync_to_drive_bg(final=True)
        return summary


# ---------------------------------------------------------------------------
# Query Helpers for REST Inspection APIs (/api/runs*)
# ---------------------------------------------------------------------------
def list_recorded_runs(root_dir: Path = DEFAULT_RUN_LOGS_DIR, limit: int = 30) -> list[dict[str, Any]]:
    root = Path(root_dir)
    if not root.is_dir():
        return []
    dirs = sorted([d for d in root.iterdir() if d.is_dir()], key=lambda p: p.name, reverse=True)
    out = []
    for d in dirs[: max(1, min(200, limit))]:
        sp = d / "summary.json"
        if sp.is_file():
            try:
                s = json.loads(sp.read_text(encoding="utf-8"))
                out.append({
                    "run_id": s.get("run_id", d.name),
                    "kind": s.get("kind"),
                    "status": s.get("status"),
                    "started_at": s.get("started_at"),
                    "duration_s": s.get("duration_s"),
                    "end_reason": s.get("end_reason"),
                    "drive_mirror": s.get("drive_mirror"),
                    "audio": s.get("audio"),
                    "latency_ms": s.get("latency_ms"),
                    "peak_probs": s.get("peak_probs"),
                    "counts": s.get("counts"),
                    "decisions": s.get("decisions", [])[-6:],
                    "replies": s.get("replies", [])[-4:],
                    "errors": s.get("errors", [])[-3:],
                })
            except Exception as exc:
                out.append({"run_id": d.name, "error": str(exc)})
    return out


def load_recorded_run(
    run_id: str,
    *,
    root_dir: Path = DEFAULT_RUN_LOGS_DIR,
    include_frames: bool = False,
    frame_stride: int = 1,
    max_frames: int = 2000,
) -> Optional[dict[str, Any]]:
    root = Path(root_dir)
    if not root.is_dir():
        return None
    if run_id == "latest":
        dirs = sorted([d for d in root.iterdir() if d.is_dir()], key=lambda p: p.name, reverse=True)
        if not dirs:
            return None
        rdir = dirs[0]
    else:
        # Prevent path traversal
        clean = Path(run_id).name
        rdir = root / clean
        if not rdir.is_dir():
            return None

    sp = rdir / "summary.json"
    ep = rdir / "events.jsonl"
    fp = rdir / "frames.jsonl"
    summary = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else {"run_id": rdir.name}
    events = []
    if ep.is_file():
        for line in ep.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except Exception:
                    pass

    res: dict[str, Any] = {
        "run_id": rdir.name,
        "run_dir": str(rdir),
        "summary": summary,
        "events": events,
        "has_audio_wav": (rdir / "user_audio.wav").is_file(),
    }
    if include_frames and fp.is_file():
        stride = max(1, int(frame_stride))
        frames = []
        for idx, line in enumerate(fp.read_text(encoding="utf-8").splitlines()):
            if idx % stride != 0:
                continue
            line = line.strip()
            if line:
                try:
                    frames.append(json.loads(line))
                except Exception:
                    pass
            if len(frames) >= max_frames:
                break
        res["frames"] = frames
    return res
