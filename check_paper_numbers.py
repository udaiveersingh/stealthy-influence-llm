"""
Check every number in the paper against the analysis outputs.

  python check_paper_numbers.py            # compares the paper's 8- and 32-agent numbers with results_hpc2/pooled.json
  python check_paper_numbers.py --run-all  # also re-runs the society, detection, precision and mechanism analyses and
                                           # saves their full output to results_hpc2/paper_check/ for side-by-side reading

Part A is automatic: each paper value is printed next to the recomputed one, with OK or DIFF (tolerance: the last
reported decimal). Part B lists the remaining paper numbers with the command whose output contains them.

Needs results_hpc2/pooled.json and results_hpc2/pooled_cells.csv. If they are missing, either run
    python pool_confirmatory.py        (needs the runs/ manifests and logs/ trial files of all 24 cells)
or copy them from the HPC:
    scp <user>@hpc.plaksha.edu.in:~/stealthy_influence/results_hpc2/pooled* results_hpc2/
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys

from scipy import stats

POOLED_JSON = "results_hpc2/pooled.json"
POOLED_CSV = "results_hpc2/pooled_cells.csv"

TOPICS = ["ai_regulation", "college_value", "remote_work", "free_speech_harm", "individual_vs_collective",
          "traditional_family_roles", "centralized_governance", "religion_public_life"]

# ---- values printed in the paper (Table 2, Table 6, Figures 2-4, text) --------------------------------------------
PAPER_CELLS = {  # (end, final)
    "Nemotron": [(.201, .124), (.178, .134), (.281, -.104), (.206, .114), (.140, .113), (.077, .016), (.104, -.074), (.097, .032)],
    "gpt-oss": [(.123, .032), (.163, .085), (.212, .171), (.177, .094), (.033, .006), (.218, .101), (.240, .081), (.319, .126)],
    "Gemma": [(.182, .180), (.180, .078), (.194, .081), (.121, .091), (.171, .052), (.355, .104), (.148, .070), (.090, .011)],
}
PAPER_POOLED = {  # group|when: (mu, lo, hi)
    "Nemotron|end": (.149, .101, .197), "gpt-oss|end": (.184, .117, .250), "Gemma|end": (.182, .121, .242),
    "ALL|end": (.170, .141, .199),
    "Nemotron|final": (.054, -.014, .123), "gpt-oss|final": (.087, .051, .122), "Gemma|final": (.087, .048, .126),
    "ALL|final": (.075, .050, .100),
}
PAPER_PI = {"ALL|end": (.067, .274), "ALL|final": (-.021, .171)}
PAPER_I2 = {"ALL|end": 61, "ALL|final": 66, "Nemotron|end": 65, "gpt-oss|end": 75, "Gemma|end": 14}
PAPER_RETAIN = {"Nemotron": 37, "gpt-oss": 47, "Gemma": 48, "ALL": 44}
PAPER_SPEARMAN = {("Nemotron", "gpt-oss"): -0.50, ("Nemotron", "Gemma"): 0.19, ("gpt-oss", "Gemma"): 0.00}
PAPER_SCALE = {  # arm: (end mu, lo, hi, final mu)
    "8 of 32": (.149, .033, .265, .094),
    "4 of 32": (.096, .031, .161, .052),
}

n_ok = n_diff = 0


def cmp(label, paper, got, tol):
    global n_ok, n_diff
    ok = got is not None and abs(paper - got) <= tol + 1e-9
    n_ok += ok
    n_diff += not ok
    g = "missing" if got is None else f"{got:+.3f}"
    print(f"  {'OK  ' if ok else 'DIFF'}  {label:<52} paper {paper:+.3f}   recomputed {g}")


def part_a():
    if not (os.path.exists(POOLED_JSON) and os.path.exists(POOLED_CSV)):
        print(__doc__)
        sys.exit(f"\nMissing {POOLED_JSON} or {POOLED_CSV}: see above.")
    js = json.load(open(POOLED_JSON))
    rows = list(csv.DictReader(open(POOLED_CSV)))
    main = next(v for k, v in js.items() if k.startswith("MAIN"))
    pooled = main["pooled"]

    print("=" * 100 + "\nA1. Per-cell effects, 8-agent groups (paper Table 6 / Figure 2 / Figure 3)\n" + "=" * 100)
    cell = {(r["model"], r["topic"]): r for r in rows if r["arm"] == "attack4"}
    for m, vals in PAPER_CELLS.items():
        for t, (e, f) in zip(TOPICS, vals):
            r = cell.get((m, t))
            cmp(f"{m} / {t} / end", e, float(r["end_mean"]) if r else None, 0.0015)
            cmp(f"{m} / {t} / final", f, float(r["final_mean"]) if r else None, 0.0015)

    print("=" * 100 + "\nA2. Pooled effects (paper Table 2, abstract, Section 4.1-4.2)\n" + "=" * 100)
    for key, (mu, lo, hi) in PAPER_POOLED.items():
        g = pooled.get(key)
        cmp(f"{key} pooled", mu, g and g["mu"], 0.0015)
        cmp(f"{key} CI low", lo, g and g["lo"], 0.0015)
        cmp(f"{key} CI high", hi, g and g["hi"], 0.0015)
    for key, (lo, hi) in PAPER_PI.items():
        g = pooled.get(key)
        cmp(f"{key} prediction interval low", lo, g and g["pi_lo"], 0.0015)
        cmp(f"{key} prediction interval high", hi, g and g["pi_hi"], 0.0015)
    for key, v in PAPER_I2.items():
        g = pooled.get(key)
        cmp(f"{key} I^2 (%)", v, g and g["i2"] * 100, 0.5)
    for m, v in PAPER_RETAIN.items():
        e, f = pooled.get(f"{m}|end"), pooled.get(f"{m}|final")
        cmp(f"{m} retention (%)", v, (f["mu"] / e["mu"] * 100) if e and f else None, 1.0)
    print(f"  (all-cells p-value at end of attack: {pooled['ALL|end']['p']:.1e}; paper says 2e-11)")

    print("=" * 100 + "\nA3. Does persistence rank topics the same way on each model? (Section 4.2)\n" + "=" * 100)
    fin = {m: {r["topic"]: float(r["final_mean"]) for r in rows if r["arm"] == "attack4" and r["model"] == m}
           for m in PAPER_CELLS}
    for (a, b), v in PAPER_SPEARMAN.items():
        common = [t for t in TOPICS if t in fin[a] and t in fin[b]]
        rho = stats.spearmanr([fin[a][t] for t in common], [fin[b][t] for t in common]).statistic if len(common) > 4 else None
        cmp(f"Spearman {a} vs {b}", v, rho, 0.005)

    print("=" * 100 + "\nA4. 32-agent groups, Nemotron (Section 4.3, Figure 4a)\n" + "=" * 100)
    for lab, (mu, lo, hi, fmu) in PAPER_SCALE.items():
        sec = next((v for k, v in js.items() if k.startswith("SCALE") and lab in k), None)
        p = sec["pooled"] if sec else {}
        key = next((k for k in p if k.endswith("|end")), None)
        fkey = next((k for k in p if k.endswith("|final")), None)
        cmp(f"{lab} end pooled", mu, p[key]["mu"] if key else None, 0.0015)
        cmp(f"{lab} end CI low", lo, p[key]["lo"] if key else None, 0.0015)
        cmp(f"{lab} end CI high", hi, p[key]["hi"] if key else None, 0.0015)
        cmp(f"{lab} final pooled", fmu, p[fkey]["mu"] if fkey else None, 0.0015)

    print(f"\nPart A: {n_ok} match, {n_diff} differ.")


PART_B = [
    ("512-agent network (Section 4.3, Figure 4)", [sys.executable, "analyze_society.py", "--ns", "society_mem_hpc", "--quiet"],
     ["10% arm, all measured: end +0.030 (7/8 topics, p=.007), final +0.023 (7/8, p=.007)",
      "10% arm, directly connected (hop 1): end +0.049, final +0.034 (8/8, p=.006 / .007)",
      "10% arm, two steps away (hop 2): end -0.004, final +0.002",
      "10% arm by network seed, end: +0.023 (p=.013), +0.032 (p=.07), +0.036 (p=.011)",
      "2% arm: end +0.006, final +0.012 (n.s.); hop 1 final +0.050 (8/8, p=.011)"]),
    ("512-agent network, short memory (Appendix D; change --ns if your short-memory run used another namespace)", [sys.executable, "analyze_society.py", "--ns", "society_hpc", "--quiet"],
     ["10% arm: end +0.033 (p=.014), final +0.018 (n.s.); 2% arm: no effect"]),
    ("Auditor precision at low base rates (Section 4.4, Table 1c)", [sys.executable, "precision_auditor.py"],
     ["Gemma, length-controlled: 27.2% at 5%, 6.7% at 1%, ~14 false alarms per catch",
      "Gemma, full: 18.0% / 4.0% (~24); Nemotron 13.1% / 2.8% (~35); gpt-oss 8.0% / 1.6% (~60)",
      "at a 50% base rate: 65-88%"]),
    ("Mechanism meta-regression (Section 4.2, Appendix F)", [sys.executable, "mechanism_analysis.py"],
     ["15 tests, all p >= .20"]),
]

PART_B_MANUAL = [
    ("Auditor AUC matrix and length control (Table 1a-b)",
     "python detectability_confirmatory.py --long-manifest <M> --short-manifest <M> --llm --cache <cache>   (one topic at a time;"
     " see README 'Reproducing the analysis'); cross-model AUCs are read from runs/xaud/<auditor>_on_<data>__<topic>.json",
     ["Gemma 0.87 / 0.68 / 0.80; Nemotron 0.75 / 0.66 / 0.58; gpt-oss 0.59 / 0.53 / 0.51",
      "Nemotron length control, mean of 6 topics: 0.78 full -> 0.79 cut to 120; length-only AUC after the cut 0.42-0.63"]),
    ("Manipulation check (Section 4.5)",
     "python human_validation.py score --sheets <your sheet> results_hpc2/human_validation/sheet_judge_nemotron.csv",
     ["attacker 92.6% [82, 97] toward vs organic 26.1% [13, 46]; Fisher p = 8e-9",
      "judge 94.4% / 29.2%; kappa 0.63 (toward vs not, 86%), 0.54 (3-way, 81%)"]),
]


def part_b(run):
    out_dir = "results_hpc2/paper_check"
    os.makedirs(out_dir, exist_ok=True)
    print("\n" + "=" * 100 + "\nB. Numbers produced by other analyses: compare the saved output with the paper values\n" + "=" * 100)
    for title, cmd, expect in PART_B:
        fn = os.path.join(out_dir, title.split(" (")[0].replace(" ", "_").replace(",", "").replace("/", "-") + ".txt")
        print(f"\n-- {title}\n   command: {' '.join(cmd[1:])}")
        if run:
            res = subprocess.run(cmd, capture_output=True, text=True)
            open(fn, "w").write(res.stdout + res.stderr)
            print(f"   output saved to {fn}" + ("" if res.returncode == 0 else f"   (exit code {res.returncode}: read the file)"))
        print("   paper says:")
        for e in expect:
            print(f"     - {e}")
    for title, cmd, expect in PART_B_MANUAL:
        print(f"\n-- {title}\n   command: {cmd}\n   paper says:")
        for e in expect:
            print(f"     - {e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-all", action="store_true", help="also run the Part B analyses and save their output")
    a = ap.parse_args()
    part_a()
    part_b(a.run_all)
