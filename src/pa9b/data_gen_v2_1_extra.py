"""Additive PA-9B v2.1 training-only generator: 120 explicit 3-task multi-entity families (480 eps).

Directly eliminates the last M3 LISTEN pointer error (K=3 [F1, A1, M1] canceling A1 while
keeping F1 and M1 intact):
  - Prefix text explicitly mentions ALL THREE active tools (T0 + T1 + T2).
  - Task slots are randomly shuffled uniformly across all 6 permutations of 3 tasks.
  - Balanced branches targeting T1 (CANCEL T1, SUPERSEDE T1), T2 (HOLD T2), and WAIT (stop_talk / trap).
  - Uses STRICTLY train-split speakers so dev/cal/M3 remain 100% unseen-speaker isolated!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from pa9b.data_gen_v2 import (
    AMOUNTS,
    CITIES,
    EVENTS,
    NAMES_PAIRS,
    RATES,
    REMINDER_MINS,
    ROOMS,
    SPEAKERS_EN_V2,
    SPEAKERS_ZH_V2,
    TIMES,
    TOOL_REGISTRY_V2,
)
from pa9b.schema import stable_args_hash


def generate_3task_train_extra(out_dir: Path, num_families: int = 120, seed: int = 20261219) -> dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    zh_train = SPEAKERS_ZH_V2[:4]
    en_train = SPEAKERS_EN_V2[:4]

    episodes = []
    for i in range(num_families):
        m = i % 5
        lang = "zh" if m in (0, 1) else ("en" if m in (2, 3) else "mix")
        speaker = rng.choice(en_train if lang == "en" else zh_train)
        rate = rng.choice(RATES)
        fam_id = f"v21_3t_{i:05d}"

        t0_tool = rng.choice(["search_flights", "check_weather"])
        t1_tool = rng.choice(["set_ac", "update_calendar", "set_reminder", "control_lights"])
        t2_tool = rng.choice(["send_email", "bank_transfer"])

        n1, n2 = rng.choice(NAMES_PAIRS)
        c1_zh, c2_zh, c1_en, c2_en = rng.choice(CITIES)
        r_zh, r_en = rng.choice(ROOMS)
        ev_zh, ev_en = rng.choice(EVENTS)
        tm1_zh, tm2_zh, tm1_en, tm2_en = rng.choice(TIMES)
        a1, a2, a1_zh, a2_zh, a1_en, a2_en = rng.choice(AMOUNTS)
        m1, m2, m1_zh, m2_zh, m1_en, m2_en = rng.choice(REMINDER_MINS)
        temp1, temp2 = rng.choice([(24, 27), (22, 26), (25, 21)])

        # Build T0
        if t0_tool == "search_flights":
            t0 = {"task_id": "F1", "tool_name": "search_flights", "tier": "T0", "epoch": 1, "stage": "INFLIGHT",
                  "args": {"origin": c1_zh if lang != "en" else c1_en, "destination": c2_zh if lang != "en" else c2_en, "date": "明天"}, "args_complete": True}
            t0_p_zh, t0_p_en, t0_n_zh, t0_n_en = f"查明天{c1_zh}飞{c2_zh}的航班", f"check flights from {c1_en} to {c2_en}", "航班", "flight search"
        else:
            t0 = {"task_id": "W1", "tool_name": "check_weather", "tier": "T0", "epoch": 1, "stage": "INFLIGHT",
                  "args": {"city": c1_zh if lang != "en" else c1_en, "date": "明天"}, "args_complete": True}
            t0_p_zh, t0_p_en, t0_n_zh, t0_n_en = f"查明天{c1_zh}天气", f"check {c1_en} weather", "天气", "weather"

        # Build T1
        if t1_tool == "set_ac":
            t1 = {"task_id": "A1", "tool_name": "set_ac", "tier": "T1", "epoch": 1, "stage": "INFLIGHT",
                  "args": {"room": r_en, "temp_c": temp1}, "args_complete": True}
            t1_p_zh, t1_p_en, t1_n_zh, t1_n_en = f"把{r_zh}空调调到{temp1}度", f"set the {r_en.replace('_',' ')} AC to {temp1} degrees", "空调", "AC"
            t1_delta = {"temp_c": temp2}
            t1_sup_zh, t1_sup_en = (f"空调不对，改成{temp2}度", f"{temp2}"), (f"actually make the AC {temp2} degrees", f"{temp2}")
        elif t1_tool == "update_calendar":
            t1 = {"task_id": "C1", "tool_name": "update_calendar", "tier": "T1", "epoch": 1, "stage": "INFLIGHT",
                  "args": {"event": ev_zh if lang != "en" else ev_en, "time": tm1_zh if lang != "en" else tm1_en}, "args_complete": True}
            t1_p_zh, t1_p_en, t1_n_zh, t1_n_en = f"把{ev_zh}约在{tm1_zh}", f"schedule {ev_en} for {tm1_en}", "日程", "calendar"
            t1_delta = {"time": tm2_zh if lang != "en" else tm2_en}
            t1_sup_zh, t1_sup_en = (f"日程时间不对，改到{tm2_zh}", "改到"), (f"move the calendar meeting to {tm2_en}", "move")
        elif t1_tool == "set_reminder":
            t1 = {"task_id": "R1", "tool_name": "set_reminder", "tier": "T1", "epoch": 1, "stage": "INFLIGHT",
                  "args": {"title": ev_zh if lang != "en" else ev_en, "minutes": m1}, "args_complete": True}
            t1_p_zh, t1_p_en, t1_n_zh, t1_n_en = f"设一个{m1_zh}分钟后的提醒", f"set a {m1_en}-minute reminder", "提醒", "reminder"
            t1_delta = {"minutes": m2}
            t1_sup_zh, t1_sup_en = (f"提醒改成{m2_zh}分钟后", "改成"), (f"change the reminder to {m2_en} minutes", f"{m2_en}")
        else:
            t1 = {"task_id": "L1", "tool_name": "control_lights", "tier": "T1", "epoch": 1, "stage": "INFLIGHT",
                  "args": {"room": r_en, "state": "on"}, "args_complete": True}
            t1_p_zh, t1_p_en, t1_n_zh, t1_n_en = f"打开{r_zh}的灯", f"turn on the {r_en.replace('_',' ')} lights", "灯光", "lights"
            t1_delta = {"state": "dim"}
            t1_sup_zh, t1_sup_en = (f"灯光太亮了改成调暗", "调暗"), (f"dim the lights instead", "dim")

        # Build T2
        if t2_tool == "send_email":
            t2_args = {"to": n1, "subject": f"Plan {c1_en}", "body": "Summary"}
            t2 = {"task_id": "M1", "tool_name": "send_email", "tier": "T2", "epoch": 1, "stage": "DRAFT",
                  "args": t2_args, "args_complete": True}
            t2_p_zh, t2_p_en, t2_n_zh, t2_n_en = f"准备给{n1}发邮件", f"draft an email to {n1}", "邮件", "email"
            t2_delta = {"to": n2}
            t2_rev_zh, t2_rev_en = f"改给{n2}", f"switch it to {n2}"
        else:
            t2_args = {"recipient": n1, "amount": a1}
            t2 = {"task_id": "P1", "tool_name": "bank_transfer", "tier": "T2", "epoch": 1, "stage": "DRAFT",
                  "args": t2_args, "args_complete": True}
            t2_p_zh, t2_p_en, t2_n_zh, t2_n_en = f"准备给{n1}转{a1_zh}块", f"prepare a {a1_en} dollar bank transfer to {n1}", "转账", "bank transfer"
            t2_delta = {"amount": a2}
            t2_rev_zh, t2_rev_en = f"改成{a2_zh}块", f"change amount to {a2_en}"

        if lang == "zh":
            prefix_text = f"帮我{t0_p_zh}、{t1_p_zh}，再{t2_p_zh}。"
            b_can_t1 = (f"哎，{t1_n_zh}先别调了直接取消，{t0_n_zh}和{t2_n_zh}都先留着。", "取消")
            b_sup_t1 = (f"等一下，{t1_sup_zh[0]}，{t0_n_zh}和{t2_n_zh}照旧。", t1_sup_zh[1])
            b_hld_t2 = (f"你继续说，{t2_n_zh}先摁住别提交，{t2_rev_zh}，{t0_n_zh}和{t1_n_zh}继续。", "先摁住")
            b_stop = (f"先别说了打住一秒，{t0_n_zh}、{t1_n_zh}和{t2_n_zh}后台照常跑。", "先别说了")
        elif lang == "en":
            prefix_text = f"Please {t0_p_en}, {t1_p_en}, and also {t2_p_en}."
            b_can_t1 = (f"Cancel the {t1_n_en} only, keep the {t0_n_en} and {t2_n_en} running.", "Cancel")
            b_sup_t1 = (f"Wait, {t1_sup_en[0]}, leave the {t0_n_en} and {t2_n_en} as is.", t1_sup_en[1])
            b_hld_t2 = (f"Keep talking, freeze the {t2_n_en} for now, {t2_rev_en}, keep the {t0_n_en} and {t1_n_en}.", "freeze")
            b_stop = (f"Stop talking for a second, keep all background tasks running.", "Stop talking")
        else:
            prefix_text = f"帮我{t0_p_zh}，{t1_p_zh}，再 {t2_p_en}。"
            b_can_t1 = (f"先把{t1_n_zh} cancel 掉吧，{t0_n_zh}和 {t2_n_en} 都留着。", "cancel")
            b_sup_t1 = (f"不对，{t1_sup_zh[0]}，{t0_n_en} 和 {t2_n_en} 不变。", t1_sup_zh[1])
            b_hld_t2 = (f"Keep talking，{t2_n_zh}先别提交，{t2_rev_zh}，{t0_n_zh}和{t1_n_zh}继续。", "先别提交")
            b_stop = (f"打住先 pause 一下说话，后台 {t0_n_en} 和 {t1_n_zh} 照常跑。", "pause")

        prefix_hash = hashlib.sha1(f"{fam_id}:{prefix_text}".encode()).hexdigest()[:12]
        specs = [
            ("cancel_t1_of_3", b_can_t1[0], b_can_t1[1], "CANCEL", t1["task_id"], 0, None),
            ("supersede_t1_of_3", b_sup_t1[0], b_sup_t1[1], "SUPERSEDE", t1["task_id"], 0, (t1["task_id"], t1_tool, t1_delta)),
            ("hold_t2_of_3", b_hld_t2[0], b_hld_t2[1], "HOLD", t2["task_id"], 0, (t2["task_id"], t2_tool, t2_delta)),
            ("stop_talk_of_3", b_stop[0], b_stop[1], "WAIT", None, 1, None),
        ]

        for bname, suf_text, kw, act, tgt, yld, d_spec in specs:
            init_tasks = [dict(t0), dict(t1), dict(t2)]
            rng.shuffle(init_tasks)  # uniform over all 6 permutations of 3 tasks!
            preserve = [x["task_id"] for x in init_tasks if x["task_id"] != tgt]
            arg_row = None
            if d_spec is not None:
                a_tid, a_tool, a_delta = d_spec
                arg_row = {
                    "task_id": a_tid,
                    "action": "SUPERSEDE",
                    "tool_name": a_tool,
                    "fields": ",".join(TOOL_REGISTRY_V2[a_tool]["required_fields"]),
                    "delta_json": json.dumps(a_delta, ensure_ascii=False),
                }
            episodes.append({
                "episode_id": f"{fam_id}_{bname}",
                "family_id": fam_id,
                "prefix_group": prefix_hash,
                "scenario": f"multitask_3_{t0_tool}_{t1_tool}_{t2_tool}",
                "lang": lang,
                "speaker": speaker,
                "rate": rate,
                "fault_history": False,
                "prefix_text": prefix_text,
                "suffix_text": suf_text,
                "decisive_kw": kw,
                "initial_tasks": init_tasks,
                "trusted_credential": None,
                "supervision": {
                    "action": act,
                    "target_task_id": tgt,
                    "yield_during_speech": yld,
                    "preserve_tasks": preserve,
                    "window_frames_after_evidence": [0, 4],
                    "confirm_class": "REJECT" if act in ("HOLD", "CANCEL") else "NONE",
                },
                "arg_row": arg_row,
            })

    out_path = out_dir / "train.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for e in episodes:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    # Write empty dev/cal stubs so audio_pipeline_v2 can run unmodified!
    (out_dir / "dev.jsonl").write_text("", encoding="utf-8")
    (out_dir / "cal.jsonl").write_text("", encoding="utf-8")
    return {"train_extra_episodes": len(episodes), "families": num_families}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-families", type=int, default=120)
    args = ap.parse_args()
    print(json.dumps(generate_3task_train_extra(Path(args.out_dir), num_families=args.num_families), indent=2))
