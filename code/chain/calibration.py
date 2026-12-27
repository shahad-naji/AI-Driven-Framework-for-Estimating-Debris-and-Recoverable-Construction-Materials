#!/usr/bin/env python3
"""
calibration.py  -  Task 10 step 3: are the damage probabilities trustworthy?

Input: a CSV with one row per building (or per sample): the true class (0-3)
and the four predicted class probabilities.

    python pipeline\calibration.py --val TASK10_123_data\val_probs.csv --test TASK10_123_data\test_probs.csv `
    --label-col y --prob-cols p0 p1 p2 p3 --out-dir TASK10_123_calib

  --val   held-out split used ONLY to fit the temperature T
  --test  a different held-out split, used to report calibration before / after
Never fit T and report on the same rows. Rows must come from images the damage
model was not trained on, and the two files must not share images.

Reports expected calibration error (ECE, top-label, equal-width bins), the
multiclass Brier score and the negative log-likelihood, before and after
temperature scaling, with a bootstrap 95% interval for ECE, and draws the
reliability diagram for both.

Temperature scaling here divides log-probabilities by T and renormalises. The
damage model is ordinal (cumulative sigmoid outputs converted to class
probabilities), so this is an approximation to scaling the cumulative logits;
say so in the paper, or scale the cumulative logits directly if you have them.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


def softmax_T(p, T):
    lp = np.log(np.clip(p, 1e-12, 1.0)) / T
    lp -= lp.max(1, keepdims=True)
    e = np.exp(lp)
    return e / e.sum(1, keepdims=True)


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def brier(p, y):
    oh = np.eye(p.shape[1])[y]
    return float(((p - oh) ** 2).sum(1).mean())


def ece_bins(p, y, n_bins=15):
    conf, pred = p.max(1), p.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    e, rows = 0.0, []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            gap = abs(acc[m].mean() - conf[m].mean())
            e += m.mean() * gap
            rows.append((b, int(m.sum()), float(conf[m].mean()), float(acc[m].mean())))
    return float(e), rows


def classwise_bins(p, y, k, n_bins=15):
    """One-vs-rest reliability for class k: predicted probability of k against how
    often k really occurs, in equal-width bins. Returns (ECE_k, rows)."""
    q = p[:, k]
    o = (y == k).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(q, edges[1:-1]), 0, n_bins - 1)
    e, rows = 0.0, []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(o[m].mean() - q[m].mean())
            rows.append((b, int(m.sum()), float(q[m].mean()), float(o[m].mean())))
    return float(e), rows


def ece_ci(p, y, n_boot=300, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        vals.append(ece_bins(p[i], y[i])[0])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def fit_T(p, y):
    r = minimize_scalar(lambda t: nll(softmax_T(p, t), y), bounds=(0.05, 20), method="bounded")
    return float(r.x)


def load(path, label_col, prob_cols, shifted3=False):
    df = pd.read_csv(path)
    p, y = df[prob_cols].to_numpy(float), df[label_col].to_numpy(int)
    if shifted3:   # read (p1,p2,p3) as (none, minor, major+destroyed); drop the background output
        p = p[:, 1:4]
        p = p / p.sum(1, keepdims=True)
        y = np.minimum(y, 2)
    return p, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--label-col", default="y")
    ap.add_argument("--prob-cols", nargs="+", default=["p0", "p1", "p2", "p3"])
    ap.add_argument("--shifted3", action="store_true",
                    help="3-class reading of the current damage model: (p1,p2,p3) = (none, minor, "
                         "major+destroyed), probabilities renormalised, true classes 2 and 3 merged")
    ap.add_argument("--out-dir", default="TASK10_calib")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    # guard: the validation and test files must not share images
    try:
        iv = set(pd.read_csv(a.val, usecols=["image"])["image"])
        it = set(pd.read_csv(a.test, usecols=["image"])["image"])
        if iv & it:
            raise SystemExit("ERROR: %d images are in BOTH the validation and the test file. "
                             "Use val_probs.csv for --val (not all_probs.csv) so T is not fitted on test images."
                             % len(iv & it))
    except ValueError:
        print("note: no 'image' column, could not check that val and test are disjoint")
    pv, yv = load(a.val, a.label_col, a.prob_cols, a.shifted3)
    pt, yt = load(a.test, a.label_col, a.prob_cols, a.shifted3)
    T = fit_T(pv, yv)
    pt2 = softmax_T(pt, T)

    res = {"temperature": T, "n_val": int(len(yv)), "n_test": int(len(yt))}
    bins, cwbins = {}, {}
    for name, p in (("before", pt), ("after", pt2)):
        e, rows = ece_bins(p, yt)
        lo, hi = ece_ci(p, yt)
        res[name] = {"ECE": e, "ECE_ci95": [lo, hi], "Brier": brier(p, yt),
                     "NLL": nll(p, yt), "accuracy": float((p.argmax(1) == yt).mean())}
        bins[name] = rows
        cw = [classwise_bins(p, yt, k) for k in range(p.shape[1])]
        res[name]["classwise_ECE"] = [c[0] for c in cw]
        res[name]["classwise_ECE_mean"] = float(np.mean([c[0] for c in cw]))
        cwbins[name] = [c[1] for c in cw]
    json.dump(res, open(os.path.join(a.out_dir, "calibration.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for k, name in enumerate(("before", "after")):
        r = np.array(bins[name])
        ax[k].plot([0, 1], [0, 1], "--", color="gray", label="perfect")
        ax[k].plot(r[:, 2], r[:, 3], "o-", label="observed")
        ax[k].set_title("%s scaling  ECE %.3f" % (name, res[name]["ECE"]))
        ax[k].set_xlabel("mean confidence")
        ax[k].legend()
    ax[0].set_ylabel("accuracy")
    fig.suptitle("Reliability diagram (test split, T = %.2f fitted on validation split)" % T)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "reliability.png"), dpi=200)
    # class-wise reliability: one panel per class, before and after
    K = pt.shape[1]
    names = ["no damage", "minor", "major", "destroyed"] if K == 4 else (
        ["none", "minor", "major+destroyed"] if K == 3 else ["class %d" % i for i in range(K)])
    fig, axs = plt.subplots(1, K, figsize=(3.3 * K, 3.6), sharex=True, sharey=True)
    for k in range(K):
        ax = np.atleast_1d(axs)[k]
        ax.plot([0, 1], [0, 1], "--", color="gray")
        for name, col in (("before", "tab:red"), ("after", "tab:blue")):
            r = np.array(cwbins[name][k])
            ax.plot(r[:, 2], r[:, 3], "o-", ms=3, color=col,
                    label="%s ECE %.3f" % (name, res[name]["classwise_ECE"][k]))
        ax.set_title(names[k])
        ax.set_xlabel("predicted probability")
        ax.legend(fontsize=7)
    np.atleast_1d(axs)[0].set_ylabel("observed frequency")
    fig.suptitle("Class-wise reliability (one vs rest), test split, T = %.2f" % T)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "reliability_classwise.png"), dpi=200)
    json.dump(res, open(os.path.join(a.out_dir, "calibration.json"), "w"), indent=2)
    print("class-wise ECE before:", [round(v, 4) for v in res["before"]["classwise_ECE"]])
    print("class-wise ECE after: ", [round(v, 4) for v in res["after"]["classwise_ECE"]])
    print("wrote", a.out_dir)


if __name__ == "__main__":
    main()

