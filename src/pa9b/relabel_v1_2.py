"""Recompute exact action-specific evidence_frame from already-cached edge-tts WordBoundary JSONs (0.3s)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _match_action_keyword_ms(ep: dict, boundaries: list[list], suffix_dur_ms: float) -> tuple[float, str]:
    action = ep["supervision"]["action"]
    yld = ep["supervision"]["yield_during_speech"]
    ep_id = ep["episode_id"]

    # Priority keyword groups strictly bound to the actual decisive clause (NEVER match '继续'/'keep' for HOLD!)
    if yld == 1:
        kws = ("别说", "先别说", "talking", "stop")
    elif action == "HOLD":
        kws = ("别发", "先别", "hold", "email")
    elif action == "CANCEL":
        kws = ("取消", "不用发", "算了", "别动", "别调", "cancel", "mind", "don't")
    elif action == "SUPERSEDE":
        # Wait until the revised value / recipient is actually spoken
        kws = ("度", "degrees", "emily", "陈辰", "alice", "王敏", "daniel", "李伟", "改成", "改给", "instead")
    elif action == "COMMIT":
        if ep_id.endswith("_early_commit"):
            kws = ("顺便", "yeah", "温度", "对")
        else:
            kws = ("发给", "send", "confirmed", "就这样")
    else:
        return suffix_dur_ms * 0.5, "WAIT_FULL"

    # Search word boundaries (both single chunk and cumulative text for split CJK chars)
    acc = ""
    for chunk_text, start_ms, end_ms in boundaries:
        low = str(chunk_text).lower()
        acc += low
        for kw in kws:
            if kw in low or kw in acc:
                return min(suffix_dur_ms, float(end_ms) + 80.0), kw

    return suffix_dur_ms * 0.65, "FALLBACK_65%"


def relabel_all(data_dir: Path, cache_dir: Path) -> None:
    printed = 0
    for sp in ("train", "dev", "cal"):
        p = data_dir / f"{sp}_ready.jsonl"
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        out_rows = []
        for r in rows:
            sk = hashlib.sha1(f"{r['speaker']}|{r['suffix_text']}".encode()).hexdigest()[:16]
            meta = json.loads((cache_dir / f"{sk}.json").read_text(encoding="utf-8"))
            ev_rel_ms, matched = _match_action_keyword_ms(r, meta.get("boundaries", []), float(meta["dur_ms"]))
            suffix_start_ms = float(r["audio_timing"]["suffix_start_ms"])
            ev_ms = suffix_start_ms + ev_rel_ms
            T = int(r["num_frames"])
            ev_frame = min(T - 2, max(int(r["suffix_start_frame"]), int(round(ev_ms / 80.0)) + 1))

            r_new = dict(r)
            r_new["audio_timing"] = dict(r["audio_timing"], evidence_ms=round(ev_ms, 1), matched_kw=matched)
            r_new["evidence_frame"] = ev_frame
            out_rows.append(r_new)
            if sp == "dev" and printed < 12:
                print(
                    f"  [RELABEL] {r['episode_id']} ({r['lang']}) act={r['supervision']['action']} yld={r['supervision']['yield_during_speech']} "
                    f"kw='{matched}' suf_f={r['suffix_start_frame']} -> ev_f={ev_frame}/{T} | {r['suffix_text']}",
                    flush=True,
                )
                printed += 1
        with p.open("w", encoding="utf-8") as f:
            for row in out_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("[RELABEL] Updated train/dev/cal evidence_frame in place.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    args = ap.parse_args()
    relabel_all(Path(args.data_dir), Path(args.cache_dir))
