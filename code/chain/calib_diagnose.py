#!/usr/bin/env python3
"""calib_diagnose.py - why is the xBD building-level accuracy low? Run on all_probs.csv.
  python pipeline\\calib_diagnose.py --csv TASK10_123_data\\all_probs.csv
Prints: class counts, confusion matrix (rows = true, cols = predicted by argmax),
recall per class, mean predicted probabilities per true class, and the same
per disaster. No model needed."""
import argparse
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--severity", action="store_true",
                help="threshold-free check for the CORRECTED (4-class) model: how well do the summed "
                     "probabilities rank damaged vs undamaged buildings (AUC), and recall/precision at several thresholds")
ap.add_argument("--shifted", action="store_true",
                help="test the label-shift hypothesis: read (p1,p2,p3) as (none, minor, major+destroyed)")
a = ap.parse_args()
df = pd.read_csv(a.csv)
P = df[["p0", "p1", "p2", "p3"]].to_numpy()
df["pred"] = P.argmax(1)
names = ["none", "minor", "major", "destroyed"]
print("buildings:", len(df), "| accuracy: %.3f" % (df["pred"] == df["y"]).mean())
print("\ntrue class counts:", df["y"].value_counts().sort_index().to_dict())
print("share of true classes:", (df["y"].value_counts(normalize=True).sort_index().round(3)).to_dict())
cm = pd.crosstab(df["y"], df["pred"]).reindex(index=range(4), columns=range(4), fill_value=0)
cm.index = ["true " + n for n in names]; cm.columns = ["pred " + n for n in names]
print("\nconfusion matrix (counts):\n", cm.to_string())
print("\nrecall per true class:", (np.diag(cm.values) / cm.values.sum(1).clip(1)).round(3).tolist())
print("\nmean predicted probability by true class (rows true, cols p0..p3):")
print(df.groupby("y")[["p0", "p1", "p2", "p3"]].mean().round(3).to_string())
print("\naccuracy per disaster:")
print(df.assign(ok=df["pred"] == df["y"]).groupby("disaster")["ok"].agg(["mean", "size"]).round(3).to_string())

if a.shifted:
    S = P[:, 1:4]
    S = S / S.sum(1, keepdims=True)
    y3 = df["y"].clip(upper=2).to_numpy()
    pr = S.argmax(1)
    cm3 = pd.crosstab(y3, pr).reindex(index=range(3), columns=range(3), fill_value=0)
    cm3.index = ["true none", "true minor", "true major+destroyed"]
    cm3.columns = ["pred none", "pred minor", "pred major+destr."]
    print("\n=== SHIFTED reading (p1,p2,p3) = (none, minor, major+destroyed), 3 classes ===")
    print("accuracy: %.3f   (always-none baseline: %.3f)" % ((pr == y3).mean(), (y3 == 0).mean()))
    print(cm3.to_string())
    print("recall:", (np.diag(cm3.values) / cm3.values.sum(1).clip(1)).round(3).tolist())
    print("mean p0 (the 'background' output) by true class:", df.groupby("y")["p0"].mean().round(3).to_dict())

def _auc(score, pos):
    """Mann-Whitney AUC: probability that a random positive outranks a random negative."""
    from scipy.stats import rankdata
    r = rankdata(score)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else float("nan")


if a.severity:
    y = df["y"].to_numpy()
    tests = [("any damage (minor+)", P[:, 1:].sum(1), y >= 1),
             ("major or destroyed", P[:, 2:].sum(1), y >= 2),
             ("destroyed", P[:, 3], y == 3)]
    print("\n=== SEVERITY check (4-class model): threshold-free AUC and recall/precision by threshold ===")
    for name, sc, pos in tests:
        print("\n%s  (positives %d of %d)  AUC = %.3f" % (name, pos.sum(), len(pos), _auc(sc, pos)))
        for t in (0.5, 0.3, 0.2, 0.1):
            pr = sc >= t
            tp = (pr & pos).sum()
            print("  score >= %.1f : recall %.3f  precision %.3f  (flagged %d)"
                  % (t, tp / max(pos.sum(), 1), tp / max(pr.sum(), 1), pr.sum()))

