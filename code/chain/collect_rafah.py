"""Collect the Rafah runs RAFAH/seed<s>_T and RAFAH/seed<s>_noT into the tables and figure of the paper.
Usage: python collect_rafah.py --root RAFAH
Writes in <root>:
  rafah_summary.csv        every run: point estimate, Monte Carlo median and 90% interval (generated/recovered/landfill, tonnes)
  rafah_over_seeds.csv     the same, mean and sample SD over seeds, with own T and with T = 1
  rafah_by_material.csv    recovered tonnes per material, literature composition and photo composition, per run
  rafah_damage_classes.csv expected number of buildings per class, per run (shows what the temperature changes)
  rafah_sensitivity.csv    the five most influential parameters, mean over runs
  rafah_summary.png        median and 90% interval of recovered material, per seed, with and without T
A cell is left empty when its run or file is missing; nothing is estimated."""
import argparse, glob, os, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="RAFAH"); a = ap.parse_args()
runs = []
for d in sorted(glob.glob(os.path.join(a.root, "seed*_*"))):
    m = re.match(r"seed(\d+)_(T|noT)$", os.path.basename(d))
    if m and os.path.isdir(d): runs.append((int(m[1]), "own T" if m[2] == "T" else "T=1", d))
def rd(d, *p):
    f = os.path.join(d, *p); return pd.read_csv(f) if os.path.exists(f) else None
def out(df, name):
    df.to_csv(os.path.join(a.root, name), index=False, float_format="%.3f"); return df

tot, mat, cls, sens = [], [], [], []
for s, t, d in runs:
    r = rd(d, "stage2_conversion", "summary_results.csv")
    if r is not None:
        r = r.iloc[0]
        for k in ("generated", "recovered", "landfill"):
            tot.append({"seed": s, "temperature": t, "quantity": k, "point_t": r[k + "_t_point"],
                        "mc_median_t": r[k + "_t_mc_median"], "p05_t": r[k + "_t_mc_p05"], "p95_t": r[k + "_t_mc_p95"]})
    c = rd(d, "stage3_composition_comparison.csv")
    if c is not None:
        c.insert(0, "temperature", t); c.insert(0, "seed", s); mat.append(c)
    k = rd(d, "stage2_conversion", "damage_class_summary.csv")
    if k is not None:
        k.insert(0, "temperature", t); k.insert(0, "seed", s); cls.append(k)
    z = rd(d, "stage2_conversion", "sensitivity_analysis.csv")
    if z is not None:
        z = z[z["type"] != "alternative"][["scenario", "rec_range_pct"]].copy(); z["seed"] = s; z["temperature"] = t; sens.append(z)

if not tot: raise SystemExit("No finished runs found in " + a.root)
T = out(pd.DataFrame(tot), "rafah_summary.csv"); print(T.to_string(index=False))
g = T.groupby(["temperature", "quantity"])[["point_t", "mc_median_t", "p05_t", "p95_t"]].agg(["mean", "std"])
g.to_csv(os.path.join(a.root, "rafah_over_seeds.csv"), float_format="%.1f")
print("\nMean and sample SD over %d seed(s):" % T["seed"].nunique()); print(g.round(0).to_string())
if mat: out(pd.concat(mat), "rafah_by_material.csv")
if cls: out(pd.concat(cls), "rafah_damage_classes.csv")
if sens:
    S = pd.concat(sens).groupby("scenario")["rec_range_pct"].mean().sort_values(ascending=False).head(5).reset_index()
    out(S, "rafah_sensitivity.csv"); print("\nMost influential parameters (mean recovered-mass swing, %):"); print(S.round(1).to_string(index=False))

R = T[T["quantity"] == "recovered"].sort_values(["seed", "temperature"])
fig, ax = plt.subplots(figsize=(7, 3.8))
for i, (t, col) in enumerate((("own T", "#1f5f99"), ("T=1", "#9a9a9a"))):
    q = R[R["temperature"] == t]; x = np.arange(len(q)) + (i - 0.5) * 0.18
    ax.errorbar(x, q["mc_median_t"] / 1e3, yerr=[(q["mc_median_t"] - q["p05_t"]) / 1e3, (q["p95_t"] - q["mc_median_t"]) / 1e3],
                fmt="o", color=col, capsize=4, label=("with its own temperature" if t == "own T" else "no temperature (T = 1)"))
seeds = sorted(R["seed"].unique()); ax.set_xticks(range(len(seeds))); ax.set_xticklabels(["seed %d" % s for s in seeds])
ax.set_ylabel("recoverable material (thousand t)"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Monte Carlo median and 90% interval", fontsize=10)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(a.root, "rafah_summary.png"), dpi=250)
print("\nWrote tables and rafah_summary.png in", a.root)

