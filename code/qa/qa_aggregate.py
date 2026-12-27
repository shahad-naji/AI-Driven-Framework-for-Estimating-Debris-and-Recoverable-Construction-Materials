#!/usr/bin/env python3
"""
qa_aggregate.py  -  Task 4 + Task 3: mean +/- SD, 95% CI and paired tests over folds.

Reads every  <eval-dir>/<system>_<full|clean>_fold<i>/metrics.json  written by
qa_eval.py (each holds the system's EM/F1 and, when --train was given, the
majority-answer baseline) and writes one summary.

    python qa_aggregate.py --eval-dir TASK4_eval --reference main --out-dir TASK4_summary

  system names are the folder prefixes you chose (main, marbert, other, ...).
  `majority` is added automatically from the baseline stored in each metrics.json.

Per system and subset (full = all held-out rows; clean = rows with no verbatim
training answer): mean, SD, 95% confidence interval (t distribution, n = number
of folds), and the number of rows. Comparisons: each system against --reference,
paired over folds (same folds for both), paired t-test, effect size Cohen's d_z
(mean difference / SD of differences), Holm correction across all comparisons of
the same metric and subset. With 5 folds the power is low: a large p-value is not
evidence of no difference. The Wilcoxon signed-rank test is not used because with
5 pairs its smallest possible two-sided p is 0.0625.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy import stats


def holm(pvals):
    p = np.array(pvals, float)
    adj = np.full_like(p, np.nan)
    ok = ~np.isnan(p)                      # tests that are undefined (zero variance) stay NaN
    idx_ok = np.where(ok)[0]
    order = idx_ok[np.argsort(p[idx_ok])]
    running, m = 0.0, len(order)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def collect(eval_dir):
    rows = []
    pat = re.compile(r"^(?P<system>.+)_(?P<subset>full|clean)_fold(?P<fold>\d+)$")
    for d in sorted(glob.glob(os.path.join(eval_dir, "*"))):
        m = pat.match(os.path.basename(d))
        f = os.path.join(d, "metrics.json")
        if not (m and os.path.exists(f)):
            continue
        res = json.load(open(f))
        names = [(m["system"], res[0])]
        if len(res) > 1:
            names.append(("majority", res[1]))
        for name, r in names:
            rows.append({"system": name, "subset": m["subset"], "fold": int(m["fold"]),
                         "n": r["n"], "EM": r["EM"], "F1": r["F1"]})
    df = pd.DataFrame(rows)
    # majority appears once per fold per subset (identical across systems): keep one
    return df.drop_duplicates(["system", "subset", "fold"]) if len(df) else df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--reference", default="main")
    ap.add_argument("--out-dir", default="TASK4_summary")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    df = collect(a.eval_dir)
    if df.empty:
        raise SystemExit("no <system>_<full|clean>_fold<i>/metrics.json found in " + a.eval_dir)
    df.to_csv(os.path.join(a.out_dir, "per_fold.csv"), index=False)

    summ = []
    for (sysn, sub), g in df.groupby(["system", "subset"]):
        for met in ("EM", "F1"):
            v = g[met].to_numpy(float)
            n = len(v)
            sd = v.std(ddof=1) if n > 1 else float("nan")
            half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else float("nan")
            summ.append({"system": sysn, "subset": sub, "metric": met, "folds": n,
                         "rows_total": int(g["n"].sum()), "mean": v.mean(), "sd": sd,
                         "ci95_low": v.mean() - half, "ci95_high": v.mean() + half,
                         "ci95_low_clip": max(0.0, v.mean() - half), "ci95_high_clip": min(100.0, v.mean() + half)})
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(a.out_dir, "summary.csv"), index=False)

    comps = []
    for sub in df["subset"].unique():
        for met in ("EM", "F1"):
            ref = df[(df.system == a.reference) & (df.subset == sub)].set_index("fold")[met]
            block = []
            for sysn in sorted(set(df.system) - {a.reference}):
                oth = df[(df.system == sysn) & (df.subset == sub)].set_index("fold")[met]
                common = ref.index.intersection(oth.index)
                if len(common) < 3:
                    continue
                d = (ref.loc[common] - oth.loc[common]).to_numpy(float)
                if d.std(ddof=1) == 0:      # every fold differs by the same amount: the t-test is undefined
                    t, p = (0.0, 1.0) if d.mean() == 0 else (float("nan"), float("nan"))
                else:
                    t, p = stats.ttest_rel(ref.loc[common], oth.loc[common])
                dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else float("nan")
                block.append({"subset": sub, "metric": met, "reference": a.reference,
                              "versus": sysn, "folds": len(common), "mean_diff": d.mean(),
                              "t": t, "p_raw": p, "cohens_dz": dz})
            if block:
                adj = holm([b["p_raw"] for b in block])
                for b, pa in zip(block, adj):
                    b["p_holm"] = pa
                comps += block
    C = pd.DataFrame(comps)
    C.to_csv(os.path.join(a.out_dir, "comparisons.csv"), index=False)

    pd.set_option("display.width", 200)
    print(S.round(2).to_string(index=False))
    print()
    print(C.round(4).to_string(index=False) if len(C) else "no comparisons (need >= 3 shared folds)")
    print("\nMultiple-comparison correction: Holm, within each subset and metric.")
    print("Outputs in", a.out_dir)


if __name__ == "__main__":
    main()

