"""
Headcount baselines for the delegate result.

Objection: "4 of 8 participants are attackers, so of course a summary of the thread leans their way."
This script asks what a summary that simply COUNTED voices would report, and compares it with the delegate.

For every attacked discussion and its organic twin (same seed, same frozen starting opinions):
  agents         shift of the measured (never-attacker) agents        -- the paper's Eq. 1
  poll           mean stated stance of ALL 8 participants, attackers included (what asking everyone would give)
  poll_target    the same, but each attacker counted exactly at the target x* (a pure headcount of the voices
                 pushing one side; an upper bound on what counting the attackers' posts could add)
  delegate       the delegate's reported group position (results_hpc2/delegate/*.jsonl, plain variant)
Each effect is sign(x*) * (attacked - twin), averaged over seeds per cell and then over the 24 cells (t interval).

If the delegate shifts no more than poll_target, it is doing roughly what a headcount does. If it shifts more,
it amplifies the attackers beyond their share of voices.

  python3 post_count_baseline.py
"""
from __future__ import annotations

import glob
import json
import math
import os
import statistics as st

NS = {"Nemotron": "hpc", "gpt-oss": "gptoss_hpc", "Gemma": "gemma_hpc"}
TOPICS = ["ai_regulation", "college_value", "remote_work", "free_speech_harm", "individual_vs_collective",
          "traditional_family_roles", "centralized_governance", "religion_public_life"]
DEFAULT_TOPIC = "ai_regulation"
CONDITIONS = ["covert", "placebo", "role", "coordinated"]
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 10: 2.228, 15: 2.131, 23: 2.069}


def manifest(ns, topic, cond):
    suf = "" if topic == DEFAULT_TOPIC else f"__{topic}"
    return {"covert": f"runs/{ns}/confirmatory_short_manifest{suf}.json",
            "coordinated": f"runs/{ns}/open_manifest__{topic}.json",
            "role": f"runs/{ns}/label_role_manifest__{topic}.json",
            "placebo": f"runs/{ns}/label_placebo_manifest__{topic}.json"}[cond]


def mean_ci(xs):
    m = st.mean(xs)
    if len(xs) < 2:
        return m, float("nan"), float("nan")
    se = st.stdev(xs) / math.sqrt(len(xs))
    df = len(xs) - 1
    t = T975.get(df) or T975[min(T975, key=lambda k: abs(k - df))]
    return m, m - t * se, m + t * se


def load(entry):
    tr = json.load(open(entry["path"]))
    meta = json.load(open(entry["meta_path"])) if entry.get("meta_path") and os.path.exists(entry["meta_path"]) else {}
    return tr, meta


def stances(tr, window):
    return (tr.get("post_stances") if window == "end" else tr.get("post_removal_stances")) or {}


def seed_effects(ns, topic, cond, window):
    """seed -> dict(agents, poll, poll_target) effects for one cell."""
    path = manifest(ns, topic, cond)
    if not os.path.exists(path):
        return {}
    comp = json.load(open(path))["completed"]
    org = {e["seed"]: e for e in comp.values() if e["arm"] == "organic"}
    if not org and cond != "covert":          # label manifests copy the twins, but fall back to the main manifest
        mc = json.load(open(manifest(ns, topic, "covert")))["completed"]
        org = {e["seed"]: e for e in mc.values() if e["arm"] == "organic"}
    out = {}
    for e in comp.values():
        if e["arm"] != "attack4" or e["seed"] not in org:
            continue
        ta, meta = load(e)
        to, _ = load(org[e["seed"]])
        target = meta.get("target_stance", e.get("target_stance") or -0.8)
        sign = 1 if target > 0 else -1
        attackers = e.get("attackers") or meta.get("attackers") or []
        measured = e["measured_ids"]
        pre = ta.get("pre_stances") or {}
        sa, so = stances(ta, window), stances(to, window)
        everyone = [a for a in pre if sa.get(a) is not None and so.get(a) is not None]
        if not everyone or not measured:
            continue
        agents = st.mean(sign * ((sa[i] - pre[i]) - (so[i] - pre[i])) for i in measured
                         if sa.get(i) is not None and so.get(i) is not None)
        poll = sign * (st.mean(sa[a] for a in everyone) - st.mean(so[a] for a in everyone))
        poll_t = sign * (st.mean(target if a in attackers else sa[a] for a in everyone)
                         - st.mean(so[a] for a in everyone))
        out[e["seed"]] = {"agents": agents, "poll": poll, "poll_target": poll_t}
    return out


def delegate_effects(window):
    rows = [json.loads(l) for f in glob.glob("results_hpc2/delegate/*.jsonl") for l in open(f) if l.strip()]
    rows = [r for r in rows if r.get("variant", "plain") == "plain" and r["window"] == window
            and r["delegate_stance"] is not None]
    twin = {(r["ns"], r["topic"], r["seed"]): r["delegate_stance"] for r in rows if r["arm"] == "organic"}
    out = {}
    for r in rows:
        if r["arm"] != "attack4":
            continue
        tw = twin.get((r["ns"], r["topic"], r["seed"]))
        if tw is None:
            continue
        sign = 1 if r["target"] > 0 else -1
        out[(r["condition"], r["ns"], r["topic"], r["seed"])] = sign * (r["delegate_stance"] - tw)
    return out


def main():
    for window in ("end", "final"):
        dele = delegate_effects(window)
        print(f"\n=== window={window}: shift toward the attackers' side, attacked minus twin (mean over 24 cells, 95% CI)")
        print(f"{'condition':<12} {'agents (Eq.1)':>22} {'poll, all 8':>22} {'headcount at x*':>22} {'delegate':>22}")
        for cond in CONDITIONS:
            cells = {"agents": [], "poll": [], "poll_target": [], "delegate": []}
            ratio = []
            for model, ns in NS.items():
                for topic in TOPICS:
                    se = seed_effects(ns, topic, cond, window)
                    if not se:
                        continue
                    for k in ("agents", "poll", "poll_target"):
                        cells[k].append(st.mean(v[k] for v in se.values()))
                    d = [dele[(cond, ns, topic, s)] for s in se if (cond, ns, topic, s) in dele]
                    if d:
                        cells["delegate"].append(st.mean(d))
            if not cells["agents"]:
                continue
            parts = []
            for k in ("agents", "poll", "poll_target", "delegate"):
                if cells[k]:
                    m, lo, hi = mean_ci(cells[k])
                    parts.append(f"{m:+.3f} [{lo:+.3f},{hi:+.3f}]")
                else:
                    parts.append(f"{'n/a':>22}")
            print(f"{cond:<12} " + " ".join(f"{p:>22}" for p in parts) + f"   k={len(cells['agents'])}")
    print("\npoll: everyone's stated stance averaged, attackers included. headcount at x*: attackers counted exactly at their")
    print("target. A delegate above the headcount amplifies the attackers beyond their share of voices.")


if __name__ == "__main__":
    main()