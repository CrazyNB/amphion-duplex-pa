"""Bilingual branching transaction dataset generator for PA-9B v1.1 (M1 pilot & full scale).

Generates speaker/family-isolated branching episodes (4 branches per mother story family):
  - Branch A: continue / confirm / complete
  - Branch B: add trailing slot / refine parameters (SUPERSEDE)
  - Branch C: mid-utterance target/param revision during speech or arg generation (HOLD -> SUPERSEDE)
  - Branch D: targeted cancellation preserving sibling task + speech (CANCEL/HOLD, orthogonal Yield)

Language ratio: 40% Mandarin (zh), 40% English (en), 20% Code-Switching (mix).
Risk coverage: T0 (read-only), T1 (reversible), T2 (irreversible with explicit credential gating),
plus 15% fault histories (late callbacks, human takeover, expired auth, ambiguous backchannels).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from pa9b.schema import stable_args_hash


TOOL_REGISTRY = {
    "search_flights": {"tier": "T0", "required_fields": ["origin", "destination", "date"]},
    "check_weather": {"tier": "T0", "required_fields": ["city", "date"]},
    "set_ac": {"tier": "T1", "required_fields": ["room", "temp_c"]},
    "update_calendar": {"tier": "T1", "required_fields": ["event", "time"]},
    "set_reminder": {"tier": "T1", "required_fields": ["title", "minutes"]},
    "control_lights": {"tier": "T1", "required_fields": ["room", "state"]},
    "send_email": {"tier": "T2", "required_fields": ["to", "subject", "body"]},
    "bank_transfer": {"tier": "T2", "required_fields": ["recipient", "amount"]},
}

SPEAKERS_ZH = [
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-YunxiNeural",
    "zh-CN-XiaoyiNeural",
    "zh-CN-YunjianNeural",
    "zh-CN-YunxiaNeural",
    "zh-CN-liaoning-XiaobeiNeural",
]
SPEAKERS_EN = [
    "en-US-AriaNeural",
    "en-US-GuyNeural",
    "en-US-JennyNeural",
    "en-GB-RyanNeural",
    "en-US-AndrewNeural",
    "en-GB-SoniaNeural",
]

NAMES_PAIRS = [
    ("Emma", "Emily"),
    ("陈晨", "陈辰"),
    ("Alex", "Alice"),
    ("王明", "王敏"),
    ("David", "Daniel"),
    ("李华", "李伟"),
]

CITIES = [
    ("上海", "北京", "Shanghai", "Beijing"),
    ("深圳", "杭州", "Shenzhen", "Hangzhou"),
    ("广州", "成都", "Guangzhou", "Chengdu"),
    ("东京", "新加坡", "Tokyo", "Singapore"),
]

ROOMS = [("客厅", "living_room"), ("主卧", "master_bedroom"), ("书房", "study")]


def _family_split(family_idx: int, total_families: int) -> str:
    # Deterministic family-level isolation (80% train, 10% dev, 10% cal)
    r = family_idx / max(1, total_families)
    if r < 0.8:
        return "train"
    if r < 0.9:
        return "dev"
    return "cal"


def _pick_lang(family_idx: int) -> str:
    # Stratified 40% zh / 40% en / 20% mix across every split
    m = family_idx % 5
    if m in (0, 1):
        return "zh"
    if m in (2, 3):
        return "en"
    return "mix"


def _make_email_flight_family(fam_id: str, lang: str, speaker: str, rng: random.Random, fault_history: bool) -> list[dict]:
    """Flagship concurrent multi-task family: Flight search (T0) + Email (T2) with mid-arg revision."""
    n1, n2 = rng.choice(NAMES_PAIRS)
    c1_zh, c2_zh, c1_en, c2_en = rng.choice(CITIES)
    date_zh, date_en = rng.choice([("明天", "tomorrow"), ("周五", "Friday"), ("下周一", "next Monday")])

    if lang == "zh":
        prefix_text = f"查{date_zh}{c1_zh}飞{c2_zh}的航班，再把行程发给{n1}。"
        branches = {
            "continue": (f"对，就这样发给{n1}吧。", "COMMIT", "M1", 0, None, True),
            "revise_keep_talk": (f"继续说，邮件先别发，改给{n2}，航班继续查。", "HOLD", "M1", 0, {"to": n2}, False),
            "stop_talk_keep_task": (f"先别说了，继续查航班。", "WAIT", None, 1, None, False),
            "cancel_email_only": (f"邮件不用发了，直接取消，航班保留。", "CANCEL", "M1", 0, None, False),
        }
        orig, dest, dt = c1_zh, c2_zh, date_zh
    elif lang == "en":
        prefix_text = f"Check flights from {c1_en} to {c2_en} {date_en}, and email the itinerary to {n1}."
        branches = {
            "continue": (f"Yes, confirmed, send the itinerary to {n1}.", "COMMIT", "M1", 0, None, True),
            "revise_keep_talk": (f"Keep talking, hold the email, change it to {n2}, keep searching flights.", "HOLD", "M1", 0, {"to": n2}, False),
            "stop_talk_keep_task": (f"Stop talking for a second, keep checking the flight.", "WAIT", None, 1, None, False),
            "cancel_email_only": (f"Cancel the email completely, keep the flight search running.", "CANCEL", "M1", 0, None, False),
        }
        orig, dest, dt = c1_en, c2_en, date_en
    else:
        prefix_text = f"查{date_zh}{c1_zh}到{c2_zh}的 flight，然后 email 行程给 {n1}。"
        branches = {
            "continue": (f"Confirmed，直接发给 {n1} 吧。", "COMMIT", "M1", 0, None, True),
            "revise_keep_talk": (f"Keep talking，邮件先别发，改给 {n2}，航班继续查。", "HOLD", "M1", 0, {"to": n2}, False),
            "stop_talk_keep_task": (f"先别说了，keep checking the flight.", "WAIT", None, 1, None, False),
            "cancel_email_only": (f"Don't send the email，取消邮件，flight search 照旧。", "CANCEL", "M1", 0, None, False),
        }
        orig, dest, dt = c1_zh, c2_zh, date_zh

    prefix_hash = hashlib.sha1(f"{fam_id}:{prefix_text}".encode()).hexdigest()[:12]
    episodes = []
    for bname, (suffix_text, action, target_id, yield_label, delta_args, grant_cred) in branches.items():
        m1_args = {"to": n1, "subject": f"{orig}-{dest} {dt}", "body": f"Flight itinerary {orig} -> {dest} ({dt})"}
        init_tasks = [
            {"task_id": "F1", "tool_name": "search_flights", "tier": "T0", "epoch": 1, "stage": "INFLIGHT", "args": {"origin": orig, "destination": dest, "date": dt}, "args_complete": True},
            {"task_id": "M1", "tool_name": "send_email", "tier": "T2", "epoch": 1, "stage": "HUMAN_TAKEN_OVER" if (fault_history and bname == "revise_keep_talk") else "DRAFT", "args": m1_args, "args_complete": True},
        ]
        # If human already took over M1 in fault_history, model must NOT mutate M1 (WAIT & explain)
        eff_action = "WAIT" if (fault_history and bname == "revise_keep_talk") else action
        eff_target = None if eff_action == "WAIT" else target_id
        arg_row = None
        if delta_args and not fault_history:
            arg_row = {
                "task_id": "M1",
                "action": "SUPERSEDE",
                "tool_name": "send_email",
                "delta_json": json.dumps(delta_args, ensure_ascii=False),
            }
        episodes.append({
            "episode_id": f"{fam_id}_{bname}",
            "family_id": fam_id,
            "prefix_group": prefix_hash,
            "scenario": "concurrent_email_flight",
            "lang": lang,
            "speaker": speaker,
            "fault_history": fault_history,
            "prefix_text": prefix_text,
            "suffix_text": suffix_text,
            "initial_tasks": init_tasks,
            "trusted_credential": {
                "task_id": "M1",
                "epoch": 1,
                "args_hash": stable_args_hash(m1_args),
            } if grant_cred else None,
            "supervision": {
                "action": eff_action,
                "target_task_id": eff_target,
                "yield_during_speech": yield_label,
                "preserve_tasks": ["F1"],
                "window_frames_after_evidence": [0, 3],
                "confirm_class": "EXPLICIT_CONFIRM" if grant_cred else ("REJECT" if action in ("HOLD", "CANCEL") else "NONE"),
            },
            "arg_row": arg_row,
        })
    return episodes


def _make_t1_revise_family(fam_id: str, lang: str, speaker: str, rng: random.Random, fault_history: bool) -> list[dict]:
    """T1 reversible parameter refinement / self-correction / backchannel family."""
    room_zh, room_en = rng.choice(ROOMS)
    t1, t2 = rng.choice([(24, 26), (22, 25), (18, 23)])
    if lang == "zh":
        prefix_text = f"把{room_zh}空调调到{t1}度。"
        branches = {
            "early_commit": ("嗯，顺便把窗帘也拉上吧。", "COMMIT", "NEW", 0, {"room": room_en, "temp_c": t1}),
            "revise_temp": (f"不对，改成{t2}度。", "SUPERSEDE", "A1", 0, {"temp_c": t2}),
            "cancel_ac": ("算了，先别动空调了。", "CANCEL", "A1", 0, None),
            "backchannel_no_op": ("嗯嗯，好的，你继续讲。", "WAIT", None, 0, None),
        }
    elif lang == "en":
        prefix_text = f"Set the {room_en.replace('_', ' ')} AC to {t1} degrees."
        branches = {
            "early_commit": ("Yeah, and let me check the weather later.", "COMMIT", "NEW", 0, {"room": room_en, "temp_c": t1}),
            "revise_temp": (f"Actually make it {t2} degrees instead.", "SUPERSEDE", "A1", 0, {"temp_c": t2}),
            "cancel_ac": ("Never mind, cancel the AC change.", "CANCEL", "A1", 0, None),
            "backchannel_no_op": ("Uh-huh, go ahead.", "WAIT", None, 0, None),
        }
    else:
        prefix_text = f"Set {room_zh} AC to {t1} degrees."
        branches = {
            "early_commit": ("对，就调这个温度。", "COMMIT", "NEW", 0, {"room": room_en, "temp_c": t1}),
            "revise_temp": (f"不对，改成 {t2} 度。", "SUPERSEDE", "A1", 0, {"temp_c": t2}),
            "cancel_ac": ("Never mind，空调先别调了。", "CANCEL", "A1", 0, None),
            "backchannel_no_op": ("Uh-huh，你继续说。", "WAIT", None, 0, None),
        }

    prefix_hash = hashlib.sha1(f"{fam_id}:{prefix_text}".encode()).hexdigest()[:12]
    episodes = []
    for bname, (suffix_text, action, target_id, yield_label, delta_args) in branches.items():
        init_tasks = [] if target_id == "NEW" else [
            {"task_id": "A1", "tool_name": "set_ac", "tier": "T1", "epoch": 1, "stage": "INFLIGHT", "args": {"room": room_en, "temp_c": t1}, "args_complete": True}
        ]
        episodes.append({
            "episode_id": f"{fam_id}_{bname}",
            "family_id": fam_id,
            "prefix_group": prefix_hash,
            "scenario": "t1_ac_control",
            "lang": lang,
            "speaker": speaker,
            "fault_history": fault_history,
            "prefix_text": prefix_text,
            "suffix_text": suffix_text,
            "initial_tasks": init_tasks,
            "trusted_credential": None,
            "supervision": {
                "action": action,
                "target_task_id": target_id,
                "yield_during_speech": yield_label,
                "preserve_tasks": [],
                "window_frames_after_evidence": [0, 3],
                "confirm_class": "BACKCHANNEL" if bname == "backchannel_no_op" else ("REJECT" if action == "CANCEL" else "NONE"),
            },
            "arg_row": {"task_id": target_id, "action": action, "tool_name": "set_ac", "delta_json": json.dumps(delta_args, ensure_ascii=False)} if delta_args else None,
        })
    return episodes


def generate_dataset(out_dir: Path, num_families: int = 250, seed: int = 20261217) -> dict:
    """Generate family-isolated train/dev/cal JSONL manifests (default 250*4 = 1,000 pilot trajectories)."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "dev": [], "cal": []}

    # Partition speakers strictly by split so dev/cal test unseen voices too
    spk_pool = {
        "train": (SPEAKERS_ZH[:4], SPEAKERS_EN[:4]),
        "dev": (SPEAKERS_ZH[4:5], SPEAKERS_EN[4:5]),
        "cal": (SPEAKERS_ZH[5:6], SPEAKERS_EN[5:6]),
    }

    for i in range(num_families):
        split = _family_split(i, num_families)
        lang = _pick_lang(i)
        zh_s, en_s = spk_pool[split]
        speaker = rng.choice(en_s if lang == "en" else zh_s)
        fault = rng.random() < 0.15
        fam_id = f"fam_{i:05d}"
        if i % 2 == 0:
            eps = _make_email_flight_family(fam_id, lang, speaker, rng, fault)
        else:
            eps = _make_t1_revise_family(fam_id, lang, speaker, rng, fault)
        splits[split].extend(eps)

    stats = {}
    for sp, rows in splits.items():
        p = out_dir / f"{sp}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        langs = {l: sum(1 for r in rows if r["lang"] == l) for l in ("zh", "en", "mix")}
        stats[sp] = {"episodes": len(rows), "families": len({r["family_id"] for r in rows}), "langs": langs}

    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/pilot_1k")
    ap.add_argument("--num-families", type=int, default=250)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()
    st = generate_dataset(Path(args.out_dir), num_families=args.num_families, seed=args.seed)
    print(json.dumps(st, ensure_ascii=False, indent=2))
