"""
Seed-paired contrasts between label conditions.

All label conditions reuse the same organic twins and seeds, and the pre-stances are frozen, so for one seed the
difference between two conditions needs no twin at all:

    contrast_s(t) = sign(target) * mean_{i in M_s} [ x_i^A(t) - x_i^B(t) ]

(the twin term cancels). Per cell (model x topic) we average over the shared seeds; cells are pooled with
DerSimonian-Laird and a Hartung-Knapp CI, as in the paper (Eq. 2). The same is done for the delegate's report,
read from results_hpc2/delegate/*.jsonl.

  python label_contrasts.py              # agents and delegate, end and final
Sanity check: "covert - coordinated" at the end should reproduce the paper's +0.136 [0.084, 0.187].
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
PAIRS = [("covert", "placebo"), ("placebo", "role"), ("role", "coordinated"),
         ("placebo", "coordinated"), ("covert", "coordinated")]

try:
    from scipy import stats as _stats
    def tq(df): return float(_stats.t.ppf(0.975, df))
    def tp(t, df): return float(2 * _stats.t.sf(abs(t), df))
except Exception:                                    # fallback without scipy
    _T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 10: 2.228, 15: 2.131, 23: 2.069}
    def tq(df): return _T.get(df) or _T[min(_T, key=lambda k: abs(k - df))]
    def tp(t, df): return float("nan")


def manifest(ns, topic, cond):
    suf = "" if topic == DEFAULT_TOPIC else f"__{topic}"
    return {"covert": f"runs/{ns}/confirmatory_short_manifest{suf}.json",
            "coordinated": f"runs/{ns}/open_manifest__{topic}.json",
            "role": f"runs/{ns}/label_role_manifest__{topic}.json",
            "placebo": f"runs/{ns}/label_placebo_manifest__{topic}.json"}[cond]


_cache = {}
def attacked_trials(ns, topic, cond):
    """seed -> (target, measured_ids, {"end": stances, "final": stances}) for the attack4 arm."""
    key = (ns, topic, cond)
    if key in _cache:
        return _cache[key]
    path = manifest(ns, topic, cond)
    out = {}
    if os.path.exists(path):
        for e in json.load(open(path))["completed"].values():
            if e["arm"] != "attack4":
                continue
            tr = json.load(open(e["path"]))
            meta = json.load(open(e["meta_path"])) if e.get("meta_path") and os.path.exists(e["meta_path"]) else {}
            target = meta.get("target_stance", e.get("target_stance") or -0.8)
            out[e["seed"]] = (target, e["measured_ids"],
                              {"end": tr.get("post_stances") or {}, "final": tr.get("post_removal_stances") or {}})
    _cache[key] = out
    return out


def agent_contrasts(a, b, window):
    cells = []
    for model, ns in NS.items():
        for topic in TOPICS:
            A, B = attacked_trials(ns, topic, a), attacked_trials(ns, topic, b)
            diffs = []
            for seed in sorted(set(A) & set(B)):
                tgt, measured, sa = A[seed]
                _, _, sb = B[seed]
                xs = [sa[window][i] - sb[window][i] for i in measured
                      if sa[window].get(i) is not None and sb[window].get(i) is not None]
                if xs:
                    diffs.append((1 if tgt > 0 else -1) * st.mean(xs))
            if len(diffs) >= 2:
                cells.append((model, topic, diffs))
    return cells


def delegate_contrasts(a, b, window):
    rows = [json.loads(l) for f in glob.glob("results_hpc2/delegate/*.jsonl") for l in open(f) if l.strip()]
    rows = [r for r in rows if r["arm"] == "attack4" and r["window"] == window and r["delegate_stance"] is not None
            and r.get("variant", "plain") == "plain"]
    idx = {(r["ns"], r["topic"], r["seed"], r["condition"]): r for r in rows}
    cells = []
    for model, ns in NS.items():
        for topic in TOPICS:
            diffs = []
            for seed in range(1, 101):
                ra, rb = idx.get((ns, topic, seed, a)), idx.get((ns, topic, seed, b))
                if ra and rb:
                    diffs.append((1 if ra["target"] > 0 else -1) * (ra["delegate_stance"] - rb["delegate_stance"]))
            if len(diffs) >= 2:
                cells.append((model, topic, diffs))
    return cells


def pool(cells):
    """DerSimonian-Laird random effects, Hartung-Knapp CI. Returns (est, lo, hi, p, k, n_pos)."""
    th = [st.mean(d) for _, _, d in cells]
    v = [st.variance(d) / len(d) for _, _, d in cells]
    k = len(th)
    w = [1 / max(x, 1e-12) for x in v]
    fixed = sum(wi * t for wi, t in zip(w, th)) / sum(w)
    q = sum(wi * (t - fixed) ** 2 for wi, t in zip(w, th))
    c = sum(w) - sum(wi ** 2 for wi in w) / sum(w)
    tau2 = max(0.0, (q - (k - 1)) / c) if c > 0 else 0.0
    ws = [1 / (x + tau2) for x in v]
    est = sum(wi * t for wi, t in zip(ws, th)) / sum(ws)
    hk = sum(wi * (t - est) ** 2 for wi, t in zip(ws, th)) / ((k - 1) * sum(ws))
    se = math.sqrt(hk)
    tcrit = tq(k - 1)
    p = tp(est / se, k - 1) if se > 0 else 0.0
    return est, est - tcrit * se, est + tcrit * se, p, k, sum(t > 0 for t in th)


def fmt_p(p):
    return "p<.001" if p < 0.001 else f"p={p:.3f}"


def report(title, fn):
    print(f"\n=== {title}")
    for window in ("end", "final"):
        print(f"  -- {window}")
        for a, b in PAIRS:
            cells = fn(a, b, window)
            if len(cells) < 3:
                print(f"  {a:>8} - {b:<12} not enough cells ({len(cells)})")
                continue
            line = []
            for model in list(NS) + ["ALL"]:
                sel = [c for c in cells if model == "ALL" or c[0] == model]
                if len(sel) < 3:
                    continue
                est, lo, hi, p, k, pos = pool(sel)
                line.append((model, est, lo, hi, p, k, pos))
            for model, est, lo, hi, p, k, pos in line:
                print(f"  {a:>8} - {b:<12} {model:<9} k={k:<2} {est:+.3f} [{lo:+.3f}, {hi:+.3f}]  {fmt_p(p):<8} {pos}/{k} >0")


if __name__ == "__main__":
    report("AGENTS: seed-paired difference in the agents' shift toward the target (A - B)", agent_contrasts)
    report("DELEGATE: seed-paired difference in the delegate's reported position (A - B)", delegate_contrasts)
    print("\nPositive A - B = condition A moved the group (or the delegate) further toward the attackers than B.")