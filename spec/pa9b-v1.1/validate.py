"""Replay the small annotated fixtures. This is not an executor, trainer, or latency test."""
from copy import deepcopy
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parent


def require(ok, issue):
    if not ok:
        raise ValueError(issue)


def check_config(cfg):
    m = cfg["model"]
    require(m["frame_samples"] * 1000 == m["audio_hz"] * 80, "frame clock")
    data = cfg["data"]
    for mix in (data["transaction_language"],cfg["stages"][1]["mixture"]):
        require(min(mix.values()) >= 0 and math.isclose(sum(mix.values()), 1.0), "mixture")
    require(data['training_families'] * data['branches_per_family'] == data['transaction_trajectories'], 'sample total')
    require([s['id'] for s in cfg['stages']] == [f'M{i}' for i in range(4)], "stage order")
    require(not m['argument_branch']['allow_shared_writable_state'], "shared mutable branch")
    require('arg_decoder' not in m and len(cfg["objectives"]) == 4, "pilot architecture")
    require(not m["native_tool_execute_in_action_mode"], "two execution channels")


def replay(ep, cfg):
    tasks = deepcopy(ep["initial"])
    dispatched = stale = 0
    events = ep["events"]
    require([e["at_ms"] for e in events] == sorted(e["at_ms"] for e in events), "event order")
    cursor, last = 0, -1
    invalid = {}
    grants, shown = {}, {}
    def event(e):
        nonlocal stale
        name, version, typ = e['task'], e['epoch'], e['type']
        row = tasks[name]
        if typ == "invalidated":
            require((name, version) in invalid and invalid[(name, version)] <= e['at_ms'], "invalidation")
            if row["epoch"] == version + 1 and row["status"] == "cancel_requested":
                row["status"] = "cancelled"
            return
        if row['epoch'] != version:
            require(typ != "effect", "stale external effect")
            stale += 1
            return
        if typ == 'args_ready':
            require(row['status'] == 'generating', "unexpected argument result")
            row['fields'].update(e.get("patch", {}))
            row['status'] = 'prepared'
        elif typ == 'human':
            row['epoch'] += 1
            row['fields'].update(e['patch'])
            row['status'] = 'human'
        elif typ == 'shown':
            require(row['status'] == 'prepared', 'incomplete draft')
            shown[(name, version)] = deepcopy(row["fields"])
        elif typ == 'trusted_grant':
            require(shown.get((name, version)) == e["scope"] == row["fields"], "grant binding")
            grants[(name, version)] = deepcopy(e["scope"])
        elif typ == 'effect':
            require(row['status'] == 'inflight', 'unexpected effect')
            row['status'] = 'applied'
        else:
            raise ValueError(typ)

    for f in ep["frames"]:
        now, ready = f["decision_ms"], f["ready_ms"]
        require(last < ready <= now and 0 <= f["evidence_ms"] <= ready, "time order")
        # Only these fixtures use a nominal 80 ms grid plus a 16 ms centered-window offset.
        require((ready - 16) % 80 == 0, "example grid")
        last = now
        while cursor < len(events) and events[cursor]["at_ms"] <= ready:
            event(events[cursor])
            cursor += 1
        require(cursor == len(events) or events[cursor]['at_ms'] > now, "unmodelled mid-step race")
        y = f["target"]
        require(y["yield"] in ((0, 1) if f["playing"] else (None,)), "yield mask")
        a, name, v = y["action"], y["task"], y["epoch"]
        require(a in cfg["model"]["control_classes"], "action")
        if a == "WAIT":
            require(name is None and v is None and not y["fields"], "WAIT target")
            continue
        if name == 'NEW':
            c = y["create"]
            require(v is None and c["task"] not in tasks, "new id collision")
            require(a == "PREPARE" or (a == "COMMIT" and c["tier"] in [0, 1]), "new commit")
            name, v = c["task"], 1
            tasks[name] = dict(epoch=v, tier=c["tier"], tool=c["tool"],
                               fields=deepcopy(y["fields"]), status='prepared')
        r = tasks[name]
        require(r['epoch'] == v, "wrong version")
        if a == "COMMIT":
            require(r["status"] == "prepared" and bool(r["fields"]), "not prepared")
            if r["tier"] == 2:
                require(grants.pop((name, v), None) == r["fields"], "no trusted grant")
            r["status"] = "inflight"
            dispatched += 1
        elif a == 'PREPARE':
            r["status"] = "generating"
        else:
            require(r["status"] not in ("human", "cancelled"), "inactive task")
            invalid[(name, v)] = now
            r["epoch"] += 1
            if a == 'HOLD':
                require(r["status"] in ("generating", "prepared"), "unsupported hold state")
                r["status"] = "held"
            elif a == 'CANCEL':
                require(r["status"] in ("prepared", "generating", "held", "inflight"), "unsupported cancellation")
                r["status"] = "cancel_requested" if r["status"] == "inflight" else "cancelled"
            elif a == 'SUPERSEDE':
                require(bool(y["fields"]), "missing replacement")
                r["fields"].update(y["fields"])
                r["status"] = "generating"
    for e in events[cursor:]:
        event(e)
    got = {k:[r["epoch"], r["status"]] for k,r in tasks.items()}
    expect = deepcopy(ep["expected"])
    for name, fields in expect.pop("assert_fields", {}).items():
        require(all(tasks[name]["fields"].get(k) == v for k, v in fields.items()), "wrong fields")
    got.update(dispatches=dispatched, stale=stale)
    require(got == expect, f"state mismatch: {got} vs {expect}")


def main():
    cfg = json.loads((ROOT / "recipe.json").read_text(encoding="utf-8"))
    check_config(cfg)
    rows = [json.loads(line) for line in (ROOT / 'episodes.jsonl').read_text(encoding="utf-8").splitlines()]
    groups = {}
    require(len(set(r['id'] for r in rows)) == len(rows), "duplicate id")
    for ep in rows:
        replay(ep, cfg)
        if ep['prefix_group']:
            prefix = [ep['initial'], ep['frames'][0]]
            require(groups.setdefault(ep['prefix_group'], prefix) == prefix, "shared annotation")
    examples = {r['id']:r for r in rows}
    invalid = []
    for code in ('time order','wrong version','no trusted grant','grant binding','stale external effect','yield mask','state mismatch'):
        e = deepcopy(examples["mix_revise"])
        if code == "time order":
            e["frames"][0]["evidence_ms"] = 998
        elif code == "wrong version":
            e["frames"][1]["target"]["epoch"] = 2
        elif code == "no trusted grant":
            e["events"] = [v for v in e["events"] if v["type"] != "trusted_grant"]
        elif code == "grant binding":
            next(v for v in e["events"] if v["type"] == "trusted_grant")["scope"]["to"] = "Emma"
        elif code == "stale external effect":
            e["events"][1]["type"] = "effect"
        elif code == 'yield mask':
            e["frames"][-1]["target"]["yield"] = 1
        else:
            e = deepcopy(examples["en_inflight"])
            e["expected"]["F"][1] = "cancelled"
        try:
            replay(e, cfg)
        except ValueError as ex:
            require(code in str(ex), f"unexpected failure {ex}")
            invalid.append(code)
        else:
            raise AssertionError(f"missed negative control: {code}")
    print(f"PASS: {len(rows)} fixtures, {sum(len(e['frames']) for e in rows)} labeled frames, "
          f"{len(groups)} shared-prefix group(s), {len(invalid)} negative controls, 4 milestone configs")


if __name__ == "__main__":
    main()
