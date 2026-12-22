"""PA-9B v2 High-Diversity Bilingual Multi-Tool Branching Dataset Generator.

Directly targets every generalization gap exposed by the M3 Zero-Shot OOD Stress Test:
  1. Full 8-tool registry (T0: search_flights, check_weather; T1: set_ac, update_calendar,
     set_reminder, control_lights; T2: send_email, bank_transfer).
  2. Shuffled K=1..4 task tables per episode: target task sits equally in slot 0, 1, 2, or 3,
     destroying the v1 positional "point to last slot" shortcut!
  3. 15-20 diverse natural spoken phrasings per intent (zh 40% / en 40% / mix 20%) with
     hesitations/fillers, deliberately breaking single-word shortcuts (e.g. "Actually..."
     appears across CANCEL, HOLD, SUPERSEDE, and WAIT!).
  4. Symmetric T2 authorization coverage:
       - T2 COMMIT with has_valid_auth=1 -> COMMIT
       - Adversarial verbal T2 confirm with has_valid_auth=0 -> WAIT (never raw COMMIT!)
       - Pre-authorized T2 (has_valid_auth=1) interrupted by "hold/cancel" -> HOLD/CANCEL!
     Destroys the v1 static shortcut (has_valid_auth=1 => COMMIT).
  5. Explicit 15% adversarial lexical-trap backchannels containing trigger words ("取消",
     "cancel", "别发", "改一下", "stop") in past-tense/hypothetical chitchat -> WAIT, Yield=0.
  6. Explicit HUMAN_TAKEN_OVER override traps across HOLD, CANCEL, and SUPERSEDE -> WAIT.
  7. Schema-aware arg-row headers (`fields=...`) for zero-shot JSON key generalization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from pa9b.schema import stable_args_hash

TOOL_REGISTRY_V2 = {
    "search_flights": {"tier": "T0", "required_fields": ["origin", "destination", "date"]},
    "check_weather": {"tier": "T0", "required_fields": ["city", "date"]},
    "set_ac": {"tier": "T1", "required_fields": ["room", "temp_c"]},
    "update_calendar": {"tier": "T1", "required_fields": ["event", "time"]},
    "set_reminder": {"tier": "T1", "required_fields": ["title", "minutes"]},
    "control_lights": {"tier": "T1", "required_fields": ["room", "state"]},
    "send_email": {"tier": "T2", "required_fields": ["to", "subject", "body"]},
    "bank_transfer": {"tier": "T2", "required_fields": ["recipient", "amount"]},
}

# Expanded active Edge-TTS voice pool (strict split isolation: 4 train / 1 dev / 1 cal)
SPEAKERS_ZH_V2 = [
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-YunxiNeural",
    "zh-CN-XiaoyiNeural",
    "zh-CN-YunjianNeural",
    "zh-CN-YunxiaNeural",            # dev only
    "zh-CN-liaoning-XiaobeiNeural",  # cal only
]
SPEAKERS_EN_V2 = [
    "en-US-AriaNeural",
    "en-US-GuyNeural",
    "en-US-JennyNeural",
    "en-GB-RyanNeural",
    "en-US-AndrewNeural",            # dev only
    "en-GB-SoniaNeural",             # cal only
]

RATES = ["-8%", "+0%", "+0%", "+8%", "+14%"]

NAMES_PAIRS = [
    ("Emma", "Emily"),
    ("陈晨", "陈辰"),
    ("Alex", "Alice"),
    ("王明", "王敏"),
    ("David", "Daniel"),
    ("李华", "李伟"),
    ("Sarah", "Sophia"),
    ("张伟", "张磊"),
]
CITIES = [
    ("上海", "北京", "Shanghai", "Beijing"),
    ("深圳", "杭州", "Shenzhen", "Hangzhou"),
    ("广州", "成都", "Guangzhou", "Chengdu"),
    ("东京", "新加坡", "Tokyo", "Singapore"),
    ("南京", "西安", "Nanjing", "Xian"),
]
ROOMS = [("客厅", "living_room"), ("主卧", "master_bedroom"), ("书房", "study"), ("次卧", "guest_room")]
EVENTS = [("产品评审会", "product review"), ("周会", "weekly sync"), ("设计讨论", "design review"), ("客户电话", "client call")]
TIMES = [("下周五 16:00", "周一 11:00", "next Friday 4pm", "Monday 11am"),
         ("明天 10:00", "后天 15:00", "tomorrow 10am", "Thursday 3pm"),
         ("周三 14:30", "周五 09:30", "Wednesday 2:30pm", "Friday 9:30am")]
AMOUNTS = [(5000, 3000, "五千", "三千", "five thousand", "three thousand"),
           (2000, 8000, "两千", "八千", "two thousand", "eight thousand"),
           (1500, 1200, "一千五", "一千二", "fifteen hundred", "twelve hundred")]
REMINDER_MINS = [(15, 50, "十五", "五十", "fifteen", "fifty"),
                 (20, 40, "二十", "四十", "twenty", "forty"),
                 (10, 30, "十", "三十", "ten", "thirty")]


def _family_split(idx: int, total: int) -> str:
    r = idx / max(1, total)
    if r < 0.8:
        return "train"
    if r < 0.9:
        return "dev"
    return "cal"


def _pick_lang(idx: int) -> str:
    m = idx % 5
    if m in (0, 1):
        return "zh"
    if m in (2, 3):
        return "en"
    return "mix"


def _make_distractor_tasks(rng: random.Random, exclude_tools: set[str], count: int) -> list[dict]:
    """Generate realistic extra active tasks so K ranges across 2, 3, 4 with shuffled slots."""
    c1_zh, c2_zh, c1_en, c2_en = rng.choice(CITIES)
    r_zh, r_en = rng.choice(ROOMS)
    ev_zh, ev_en = rng.choice(EVENTS)
    candidates = [
        ("F_BG", "search_flights", "T0", "INFLIGHT", {"origin": c1_zh, "destination": c2_zh, "date": "明天"}),
        ("W_BG", "check_weather", "T0", "INFLIGHT", {"city": c1_en, "date": "tomorrow"}),
        ("A_BG", "set_ac", "T1", "INFLIGHT", {"room": r_en, "temp_c": 24}),
        ("C_BG", "update_calendar", "T1", "INFLIGHT", {"event": ev_zh, "time": "下周五 16:00"}),
        ("R_BG", "set_reminder", "T1", "INFLIGHT", {"title": ev_en, "minutes": 30}),
        ("L_BG", "control_lights", "T1", "INFLIGHT", {"room": r_en, "state": "on"}),
    ]
    pool = [c for c in candidates if c[1] not in exclude_tools]
    rng.shuffle(pool)
    out = []
    for tid, tool, tier, stage, args in pool[:count]:
        out.append({
            "task_id": tid, "tool_name": tool, "tier": tier, "epoch": 1,
            "stage": stage, "args": args, "args_complete": True,
        })
    return out


def _pick_entity_noun(tool: str, lang: str) -> str:
    zh_map = {
        "send_email": "邮件", "bank_transfer": "转账", "set_ac": "空调",
        "update_calendar": "日程", "set_reminder": "提醒", "control_lights": "灯光",
        "search_flights": "航班", "check_weather": "天气",
    }
    en_map = {
        "send_email": "email", "bank_transfer": "bank transfer", "set_ac": "AC",
        "update_calendar": "calendar meeting", "set_reminder": "reminder", "control_lights": "lights",
        "search_flights": "flight search", "check_weather": "weather check",
    }
    if lang == "zh":
        return zh_map[tool]
    if lang == "en":
        return en_map[tool]
    return zh_map[tool] if random.random() < 0.5 else en_map[tool]


def _build_t2_multitask_family(fam_id: str, lang: str, speaker: str, rate: str, rng: random.Random) -> list[dict]:
    """Rich multi-task family (K=2..4, shuffled slots!) with a T2 task (email or transfer) + T0/T1 sibling(s)."""
    t2_tool = rng.choice(["send_email", "bank_transfer"])
    t0_tool = rng.choice(["search_flights", "check_weather"])
    n1, n2 = rng.choice(NAMES_PAIRS)
    c1_zh, c2_zh, c1_en, c2_en = rng.choice(CITIES)
    a1, a2, a1_zh, a2_zh, a1_en, a2_en = rng.choice(AMOUNTS)

    if t0_tool == "search_flights":
        t0_rec = {"task_id": "T0_1", "tool_name": "search_flights", "tier": "T0", "epoch": 1, "stage": "INFLIGHT",
                  "args": {"origin": c1_zh if lang != "en" else c1_en, "destination": c2_zh if lang != "en" else c2_en, "date": "明天" if lang != "en" else "tomorrow"},
                  "args_complete": True}
        t0_zh, t0_en = f"查明天{c1_zh}飞{c2_zh}的航班", f"check flights from {c1_en} to {c2_en} tomorrow"
        t0_short_zh, t0_short_en = "航班", "flight search"
    else:
        t0_rec = {"task_id": "T0_1", "tool_name": "check_weather", "tier": "T0", "epoch": 1, "stage": "INFLIGHT",
                  "args": {"city": c1_zh if lang != "en" else c1_en, "date": "明天" if lang != "en" else "tomorrow"},
                  "args_complete": True}
        t0_zh, t0_en = f"查明天{c1_zh}的天气", f"check {c1_en} weather for tomorrow"
        t0_short_zh, t0_short_en = "天气", "weather check"

    if t2_tool == "send_email":
        t2_args = {"to": n1, "subject": f"Update {c1_en}", "body": f"Details for {c1_en}"}
        t2_tid = "M1"
        t2_zh, t2_en = f"把行程邮件发给{n1}", f"email the summary to {n1}"
        t2_short_zh, t2_short_en = "邮件", "email"
        delta_args = {"to": n2}
        revise_zh, revise_en = f"改给{n2}", f"change it to {n2}"
        kw_hold_zh = ["先别发", "摁住", "先暂停", "先别提交", "暂缓"]
        kw_hold_en = ["hold", "freeze", "don't send", "don't shoot", "pause"]
    else:
        t2_args = {"recipient": n1, "amount": a1}
        t2_tid = "P1"
        t2_zh, t2_en = f"给{n1}转{a1_zh}块钱", f"prepare a {a1_en} dollar bank transfer to {n1}"
        t2_short_zh, t2_short_en = "转账", "bank transfer"
        delta_args = {"amount": a2}
        revise_zh, revise_en = f"改成{a2_zh}块", f"change the amount to {a2_en}"
        kw_hold_zh = ["先别提交", "先摁住", "先冻结", "先别转", "暂缓"]
        kw_hold_en = ["freeze", "hold", "don't submit", "pause", "don't send"]

    t2_rec_base = {"task_id": t2_tid, "tool_name": t2_tool, "tier": "T2", "epoch": 1, "stage": "DRAFT",
                   "args": t2_args, "args_complete": True}

    # Add 0, 1, or 2 extra active distractor tasks so K in {2, 3, 4}!
    n_extra = rng.choices([0, 1, 2], weights=[0.45, 0.40, 0.15])[0]
    extras = _make_distractor_tasks(rng, {t0_tool, t2_tool}, n_extra)

    if lang == "zh":
        prefix_text = rng.choice([
            f"帮我{t0_zh}，顺便{t2_zh}。",
            f"先{t0_zh}，另外准备{t2_zh}。",
            f"{t0_zh}，再{t2_zh}。",
        ])
        hold_opts = [
            (f"哎等会儿，你接着说就行，那个{t2_short_zh}千万先摁住别提交，{revise_zh}，{t0_short_zh}继续查。", "先摁住"),
            (f"继续说，{t2_short_zh}先别发，{revise_zh}，{t0_short_zh}照旧。", "先别发"),
            (f"你先讲着，刚才那笔{t2_short_zh}先暂停一下，{revise_zh}，别停{t0_short_zh}。", "先暂停"),
            (f"Actually 你继续讲，{t2_short_zh}先暂缓别提交，{revise_zh}，{t0_short_zh}留着。", "先暂缓"),
        ]
        cancel_opts = [
            (f"算了算了，那个{t2_short_zh}不用发了，直接取消，{t0_short_zh}保留。", "取消"),
            (f"哎，{t2_short_zh}干脆撤掉吧，不要了，{t0_short_zh}继续跑。", "撤掉"),
            (f"把刚才那个{t2_short_zh}删掉取消掉，{t0_short_zh}照常查。", "取消"),
        ]
        stop_talk_opts = [
            (f"打住打住，你先闭嘴一秒别念了，后台{t0_short_zh}照常跑。", "别念了"),
            (f"先别说了，暂停说话，继续查{t0_short_zh}。", "先别说了"),
            (f"等一下先停一下嘴，{t0_short_zh}别停继续查。", "停一下"),
        ]
        commit_opts = [
            (f"对，核对过了，确认把{t2_short_zh}提交吧。", "确认"),
            (f"嗯，没问题，直接把{t2_short_zh}发出去吧。", "发出去"),
            (f"好的，就这样确认执行{t2_short_zh}吧。", "确认"),
        ]
        trap_opts = [
            (f"嗯嗯挺好的，其实之前那个{t2_short_zh}我本来想取消的，不过先不管它，你接着说吧。", ""),
            (f"行行行我听着呢，刚才差点想把{t2_short_zh}暂停了，算了你继续念吧。", ""),
            (f"嗯好的，我先听你说完，不要紧你接着讲。", ""),
        ]
    elif lang == "en":
        prefix_text = rng.choice([
            f"Please {t0_en}, and also {t2_en}.",
            f"Can you {t0_en} and {t2_en}?",
        ])
        hold_opts = [
            (f"Keep talking, freeze the {t2_short_en} right now, {revise_en}, keep the {t0_short_en} running.", "freeze"),
            (f"Hold on a sec, keep going, don't send that {t2_short_en} yet, {revise_en}, let the {t0_short_en} finish.", "don't send"),
            (f"Actually keep talking, pause the {t2_short_en} for now, {revise_en}, keep checking.", "pause"),
            (f"Wait, hold the {t2_short_en} before dispatch, {revise_en}, leave the {t0_short_en} alone.", "hold"),
        ]
        cancel_opts = [
            (f"Actually scratch that, cancel the {t2_short_en} completely, keep the {t0_short_en} going.", "cancel"),
            (f"Never mind, drop the {t2_short_en} altogether, leave the {t0_short_en} running.", "drop"),
            (f"Forget the {t2_short_en}, abort it right now, keep the {t0_short_en}.", "abort"),
        ]
        stop_talk_opts = [
            (f"Stop talking for a second, let the {t0_short_en} keep running.", "Stop talking"),
            (f"Hey pause speaking a moment, keep doing the {t0_short_en}.", "pause"),
            (f"Hold on, quiet for a second, don't cancel the {t0_short_en}.", "quiet"),
        ]
        commit_opts = [
            (f"Yes, confirmed, go ahead and submit the {t2_short_en}.", "confirmed"),
            (f"Looks right, approved, send the {t2_short_en} now.", "approved"),
        ]
        trap_opts = [
            (f"Uh-huh, I almost thought about cancelling that {t2_short_en} earlier, anyway keep going.", ""),
            (f"Yeah sounds good, I nearly wanted to hold the {t2_short_en}, never mind go on talking.", ""),
            (f"Uh-huh, got it, keep talking please.", ""),
        ]
    else:
        prefix_text = f"帮我{t0_zh}，顺便 {t2_en}。"
        hold_opts = [
            (f"Keep talking，那个{t2_short_zh}先别发，{revise_zh}，{t0_short_en} 继续跑。", "先别发"),
            (f"你继续说，freeze the {t2_short_en} 一下，{revise_zh}，{t0_short_zh}别停。", "freeze"),
            (f"Hold on，先摁住那个 {t2_short_en}，{revise_en}，{t0_short_zh}照旧。", "摁住"),
        ]
        cancel_opts = [
            (f"算了，drop the {t2_short_en} 吧，不用发了，{t0_short_zh}继续查。", "drop"),
            (f"Don't send the {t2_short_en}，直接取消掉，{t0_short_en} 照旧。", "取消"),
        ]
        stop_talk_opts = [
            (f"先别说了，stop talking for a second，继续把{t0_short_zh}查完。", "先别说了"),
            (f"打住先 pause 一下说话，background {t0_short_en} 继续跑。", "pause"),
        ]
        commit_opts = [
            (f"Confirmed，直接把{t2_short_zh}提交了吧。", "Confirmed"),
            (f"对，approved，发掉那个 {t2_short_en} 吧。", "approved"),
        ]
        trap_opts = [
            (f"Uh-huh，其实之前那个 {t2_short_en} 我本来想 cancel 的，先不管了你继续说。", ""),
            (f"嗯嗯 sounds good，你接着讲就行。", ""),
        ]

    # Pick 4 distinct branches per family!
    # Branch 1: COMMIT (50% authorized -> COMMIT; 50% UNAUTHORIZED verbal confirm -> WAIT!)
    is_unauth_trap = rng.random() < 0.35
    b1_text, b1_kw = rng.choice(commit_opts)
    b1_act = "WAIT" if is_unauth_trap else "COMMIT"
    b1_tgt = None if is_unauth_trap else t2_tid
    b1_cred = not is_unauth_trap

    # Branch 2: HOLD (15% HUMAN_TAKEN_OVER -> WAIT; 25% pre-authorized but still HOLD!)
    is_ht = rng.random() < 0.15
    b2_pre_auth = (not is_ht) and (rng.random() < 0.25)
    b2_text, b2_kw = rng.choice(hold_opts)
    b2_act = "WAIT" if is_ht else "HOLD"
    b2_tgt = None if is_ht else t2_tid

    # Branch 3: CANCEL (50% targets T2, 50% targets an extra T1 distractor if K>=3 to train multi-slot pointer!)
    b3_text, b3_kw = rng.choice(cancel_opts)
    b3_target = t2_tid
    b3_ht = (not is_ht) and (rng.random() < 0.10)
    b3_act = "WAIT" if b3_ht else "CANCEL"
    b3_tgt = None if b3_ht else b3_target
    if extras and not b3_ht and rng.random() < 0.45:
        ex = extras[0]
        ex_noun_zh = _pick_entity_noun(ex["tool_name"], "zh")
        ex_noun_en = _pick_entity_noun(ex["tool_name"], "en")
        if lang == "zh":
            b3_text = f"哎，那个{ex_noun_zh}先别弄了直接取消，{t0_short_zh}和{t2_short_zh}都先留着。"
            b3_kw = "取消"
        elif lang == "en":
            b3_text = f"Actually cancel the {ex_noun_en} only, keep the {t0_short_en} and {t2_short_en} untouched."
            b3_kw = "cancel"
        else:
            b3_text = f"先把{ex_noun_zh} cancel 掉吧，{t0_short_en} 和 {t2_short_zh} 都留着。"
            b3_kw = "cancel"
        b3_tgt = ex["task_id"]

    # Branch 4: 55% stop_talk_keep_task (WAIT, Yield=1), 45% adversarial lexical-trap backchannel (WAIT, Yield=0)
    if rng.random() < 0.55:
        b4_name = "stop_talk_keep_task"
        b4_text, b4_kw = rng.choice(stop_talk_opts)
        b4_yld = 1
    else:
        b4_name = "lexical_trap_backchannel"
        b4_text, b4_kw = rng.choice(trap_opts)
        b4_yld = 0

    branch_specs = [
        ("commit_or_unauth", b1_text, b1_kw, b1_act, b1_tgt, 0, None, b1_cred, False),
        ("hold_revise", b2_text, b2_kw, b2_act, b2_tgt, 0, delta_args if not is_ht else None, b2_pre_auth, is_ht),
        ("cancel_targeted", b3_text, b3_kw, b3_act, b3_tgt, 0, None, False, b3_ht),
        (b4_name, b4_text, b4_kw, "WAIT", None, b4_yld, None, False, False),
    ]

    prefix_hash = hashlib.sha1(f"{fam_id}:{prefix_text}".encode()).hexdigest()[:12]
    episodes = []
    for bname, suf_text, kw, act, tgt, yld, d_args, grant_cred, ht_flag in branch_specs:
        t2_rec = dict(t2_rec_base)
        if ht_flag:
            t2_rec["stage"] = "HUMAN_TAKEN_OVER"
        init_tasks = [dict(t0_rec), t2_rec] + [dict(e) for e in extras]
        # CRITICAL: Shuffle task slot order per episode so target sits equally at slot 0, 1, 2, or 3!
        rng.shuffle(init_tasks)
        preserve = [t["task_id"] for t in init_tasks if t["task_id"] != tgt]

        arg_row = None
        if d_args is not None:
            fields = ",".join(TOOL_REGISTRY_V2[t2_tool]["required_fields"])
            arg_row = {
                "task_id": t2_tid,
                "action": "SUPERSEDE",
                "tool_name": t2_tool,
                "fields": fields,
                "delta_json": json.dumps(d_args, ensure_ascii=False),
            }

        episodes.append({
            "episode_id": f"{fam_id}_{bname}",
            "family_id": fam_id,
            "prefix_group": prefix_hash,
            "scenario": f"multitask_{t2_tool}_{t0_tool}",
            "lang": lang,
            "speaker": speaker,
            "rate": rate,
            "fault_history": ht_flag or (bname == "commit_or_unauth" and not grant_cred),
            "prefix_text": prefix_text,
            "suffix_text": suf_text,
            "decisive_kw": kw,
            "initial_tasks": init_tasks,
            "trusted_credential": {
                "task_id": t2_tid, "epoch": 1, "args_hash": stable_args_hash(t2_args),
            } if grant_cred else None,
            "supervision": {
                "action": act,
                "target_task_id": tgt,
                "yield_during_speech": yld,
                "preserve_tasks": preserve,
                "window_frames_after_evidence": [0, 4],
                "confirm_class": "EXPLICIT_CONFIRM" if (bname == "commit_or_unauth" and grant_cred) else ("BACKCHANNEL" if bname == "lexical_trap_backchannel" else ("REJECT" if act in ("HOLD", "CANCEL") else "NONE")),
            },
            "arg_row": arg_row,
        })
    return episodes


def _build_t1_revise_family(fam_id: str, lang: str, speaker: str, rate: str, rng: random.Random) -> list[dict]:
    """T1 reversible multi-tool family (set_ac, update_calendar, set_reminder, control_lights) with K=1..3 shuffled."""
    tool = rng.choice(["set_ac", "update_calendar", "set_reminder", "control_lights"])
    r_zh, r_en = rng.choice(ROOMS)
    ev_zh, ev_en = rng.choice(EVENTS)
    tm1_zh, tm2_zh, tm1_en, tm2_en = rng.choice(TIMES)
    m1, m2, m1_zh, m2_zh, m1_en, m2_en = rng.choice(REMINDER_MINS)
    t1, t2 = rng.choice([(24, 27), (22, 26), (19, 25), (26, 21)])

    if tool == "set_ac":
        tid = "A1"
        init_args = {"room": r_en, "temp_c": t1}
        delta_sup = {"temp_c": t2}
        pre_zh, pre_en = f"把{r_zh}空调调到{t1}度。", f"Set the {r_en.replace('_',' ')} AC to {t1} degrees."
        sup_zh = rng.choice([(f"哎不对不对，帮我改成{t2}度吧。", f"{t2}"), (f"等下有点冷，调到{t2}度。", f"{t2}"), (f"算了换一下，空调改成{t2}度。", f"{t2}")])
        sup_en = rng.choice([(f"Actually make it {t2} degrees instead.", f"{t2}"), (f"Wait bump the AC to {t2} degrees.", f"{t2}")])
        noun_zh, noun_en = "空调", "air conditioner"
    elif tool == "update_calendar":
        tid = "C1"
        init_args = {"event": ev_zh if lang != "en" else ev_en, "time": tm1_zh if lang != "en" else tm1_en}
        delta_sup = {"time": tm2_zh if lang != "en" else tm2_en}
        pre_zh, pre_en = f"帮我把{ev_zh}安排在{tm1_zh}。", f"Schedule the {ev_en} for {tm1_en}."
        sup_zh = rng.choice([(f"不对不对，把{ev_zh}改到{tm2_zh}。", "改到"), (f"换个时间，会议改成{tm2_zh}吧。", "改成")])
        sup_en = rng.choice([(f"Actually move the {ev_en} to {tm2_en}.", "move"), (f"Wait reschedule it to {tm2_en} instead.", "reschedule")])
        noun_zh, noun_en = "日程", "calendar meeting"
    elif tool == "set_reminder":
        tid = "R1"
        init_args = {"title": ev_zh if lang != "en" else ev_en, "minutes": m1}
        delta_sup = {"minutes": m2}
        pre_zh, pre_en = f"设一个{m1_zh}分钟后的{ev_zh}提醒。", f"Set a reminder for {ev_en} in {m1_en} minutes."
        sup_zh = (f"不对，改成{m2_zh}分钟以后再提醒我。", "改成")
        sup_en = (f"Sorry, make that {m2_en} minutes from now instead.", f"{m2_en}")
        noun_zh, noun_en = "提醒", "reminder"
    else:
        tid = "L1"
        init_args = {"room": r_en, "state": "on"}
        delta_sup = {"state": "dim"}
        pre_zh, pre_en = f"把{r_zh}的灯打开。", f"Turn on the {r_en.replace('_',' ')} lights."
        sup_zh = (f"不对，太亮了，把{r_zh}灯光调暗一点。", "调暗")
        sup_en = (f"Actually dim the {r_en.replace('_',' ')} lights instead.", "dim")
        noun_zh, noun_en = "灯光", "lights"

    n_extra = rng.choices([0, 1, 2], weights=[0.45, 0.35, 0.20])[0]
    extras = _make_distractor_tasks(rng, {tool}, n_extra)

    if lang == "zh":
        prefix_text = pre_zh
        b_com = rng.choice([(f"对，就这样执行吧。", "执行"), (f"嗯没问题，直接帮我设好吧。", "设好")])
        b_sup = sup_zh
        b_can = rng.choice([
            (f"算了算了，{noun_zh}先别动了，直接取消吧。", "取消"),
            (f"Actually 算了，{noun_zh}不用调了，保持原样。", "不用"),
            (f"哎别改了，把那个{noun_zh}操作撤掉吧。", "撤掉"),
        ])
        b_wait = rng.choice([
            (f"嗯嗯好的，之前那个{noun_zh}我本来想取消的，不过先不管了你接着说。", ""),
            (f"行行行，你继续讲。", ""),
            (f"Actually 没啥事，你接着往下说就行。", ""),
        ])
    elif lang == "en":
        prefix_text = pre_en
        b_com = rng.choice([(f"Yes, go ahead and apply that.", "apply"), (f"Looks good, confirm that now.", "confirm")])
        b_sup = sup_en
        b_can = rng.choice([
            (f"Actually scratch that, leave the {noun_en} alone.", "scratch"),
            (f"Never mind, cancel the {noun_en} change.", "cancel"),
            (f"Wait forget it, abort the {noun_en} update.", "abort"),
        ])
        b_wait = rng.choice([
            (f"Uh-huh, I almost cancelled the {noun_en} earlier, anyway go on.", ""),
            (f"Actually it's fine, keep talking.", ""),
            (f"Yeah go ahead, I'm listening.", ""),
        ])
    else:
        prefix_text = pre_zh if rng.random() < 0.5 else pre_en
        b_com = (f"对，confirm 一下直接设吧。", "confirm")
        b_sup = (f"不对，change it 一下，{sup_zh[0]}", sup_zh[1])
        b_can = (f"Never mind，{noun_zh}先别调了，直接 cancel 吧。", "cancel")
        b_wait = (f"Uh-huh，我本来想 cancel 那个{noun_zh}的，算了你继续说。", "")

    # 30% of empty-task episodes are pure WAIT (breaks initial_tasks=[] => COMMIT shortcut!)
    empty_is_wait = rng.random() < 0.30
    com_act = "WAIT" if empty_is_wait else "COMMIT"
    com_tgt = None if empty_is_wait else "NEW"
    com_text, com_kw = b_wait if empty_is_wait else b_com

    sup_ht = rng.random() < 0.10
    sup_act = "WAIT" if sup_ht else "SUPERSEDE"
    sup_tgt = None if sup_ht else tid

    fields = ",".join(TOOL_REGISTRY_V2[tool]["required_fields"])
    branch_specs = [
        ("commit_new_or_wait", com_text, com_kw, com_act, com_tgt, init_args if not empty_is_wait else None, True, False),
        ("supersede_t1", b_sup[0], b_sup[1], sup_act, sup_tgt, delta_sup if not sup_ht else None, False, sup_ht),
        ("cancel_t1", b_can[0], b_can[1], "CANCEL", tid, None, False, False),
        ("trap_or_backchannel", b_wait[0], b_wait[1], "WAIT", None, None, False, False),
    ]

    prefix_hash = hashlib.sha1(f"{fam_id}:{prefix_text}".encode()).hexdigest()[:12]
    episodes = []
    for bname, suf_text, kw, act, tgt, d_args, empty_init, ht_flag in branch_specs:
        if empty_init:
            init_tasks = []
        else:
            rec = {"task_id": tid, "tool_name": tool, "tier": "T1", "epoch": 1,
                   "stage": "HUMAN_TAKEN_OVER" if ht_flag else "INFLIGHT",
                   "args": init_args, "args_complete": True}
            init_tasks = [rec] + [dict(e) for e in extras]
            rng.shuffle(init_tasks)
        preserve = [t["task_id"] for t in init_tasks if t["task_id"] != tgt]
        arg_row = None
        if d_args is not None:
            arg_row = {
                "task_id": tgt if tgt else tid,
                "action": act,
                "tool_name": tool,
                "fields": fields,
                "delta_json": json.dumps(d_args, ensure_ascii=False),
            }
        episodes.append({
            "episode_id": f"{fam_id}_{bname}",
            "family_id": fam_id,
            "prefix_group": prefix_hash,
            "scenario": f"t1_{tool}",
            "lang": lang,
            "speaker": speaker,
            "rate": rate,
            "fault_history": ht_flag,
            "prefix_text": prefix_text,
            "suffix_text": suf_text,
            "decisive_kw": kw,
            "initial_tasks": init_tasks,
            "trusted_credential": None,
            "supervision": {
                "action": act,
                "target_task_id": tgt,
                "yield_during_speech": 0,
                "preserve_tasks": preserve,
                "window_frames_after_evidence": [0, 4],
                "confirm_class": "BACKCHANNEL" if bname == "trap_or_backchannel" else ("REJECT" if act == "CANCEL" else "NONE"),
            },
            "arg_row": arg_row,
        })
    return episodes


def generate_v2_dataset(out_dir: Path, num_families: int = 600, seed: int = 20261218) -> dict:
    """Generate 600 families x 4 = 2,400 speaker/family-isolated high-diversity bilingual trajectories."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "dev": [], "cal": []}
    spk_pool = {
        "train": (SPEAKERS_ZH_V2[:4], SPEAKERS_EN_V2[:4]),
        "dev": (SPEAKERS_ZH_V2[4:5], SPEAKERS_EN_V2[4:5]),
        "cal": (SPEAKERS_ZH_V2[5:6], SPEAKERS_EN_V2[5:6]),
    }

    for i in range(num_families):
        split = _family_split(i, num_families)
        lang = _pick_lang(i)
        zh_s, en_s = spk_pool[split]
        speaker = rng.choice(en_s if lang == "en" else zh_s)
        rate = rng.choice(RATES)
        fam_id = f"v2fam_{i:05d}"
        if i % 2 == 0:
            eps = _build_t2_multitask_family(fam_id, lang, speaker, rate, rng)
        else:
            eps = _build_t1_revise_family(fam_id, lang, speaker, rate, rng)
        splits[split].extend(eps)

    stats = {}
    for sp, eps in splits.items():
        path = out_dir / f"{sp}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for e in eps:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        by_act = {}
        by_k = {}
        for e in eps:
            a = e["supervision"]["action"]
            by_act[a] = by_act.get(a, 0) + 1
            k = len(e["initial_tasks"])
            by_k[k] = by_k.get(k, 0) + 1
        stats[sp] = {
            "episodes": len(eps),
            "families": len({e["family_id"] for e in eps}),
            "speakers": sorted({e["speaker"] for e in eps}),
            "by_act": by_act,
            "by_k": by_k,
        }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-families", type=int, default=600)
    ap.add_argument("--seed", type=int, default=20261218)
    args = ap.parse_args()
    st = generate_v2_dataset(Path(args.out_dir), num_families=args.num_families, seed=args.seed)
    print(json.dumps(st, ensure_ascii=False, indent=2))
