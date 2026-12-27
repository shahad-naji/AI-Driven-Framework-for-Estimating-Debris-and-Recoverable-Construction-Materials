"""Task 7 - ablation of the chain: the same tiles, the same Monte Carlo, four ways of carrying the damage forward.
  ordinal_soft  the full chain: every building keeps its four class probabilities (the main result)
  ordinal_hard  each building takes its most probable class (no probabilities)
  binary        damaged / undamaged only: P(damaged) = 1 - P(no damage); every damaged building is treated as
                destroyed (1 t per m2 rule of the external reference; ASSUMED definition)
  uniform       every building gets the same class probabilities, the area-weighted regional mean
                (same expected damage, but where the damage is has been removed; ASSUMED definition)
Reads <run>/stage2_conversion/detected_buildings.csv of finished chain runs (so no images are needed).
Usage: python chain_ablation.py --root RAFAH [--ref-area-km2 65 --covered-km2 3.1]   -> <root>/rafah_ablation.csv"""
import argparse, glob, os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import task1_v2 as pp

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="RAFAH"); ap.add_argument("--n-mc", type=int, default=1000)
ap.add_argument("--seed", type=int, default=42); ap.add_argument("--gf-mode", default="source")
ap.add_argument("--gsd-uncertainty", type=float, default=0.033)
ap.add_argument("--ref-t", type=float, default=3651420.0, help="reference debris (t), Rafah governorate, July 2024")
ap.add_argument("--ref-area-km2", type=float, default=None); ap.add_argument("--covered-km2", type=float, default=None)
a = ap.parse_args()

def variants(B):
    p = B["probs"]; w = B["area_m2"]
    hard = np.eye(4)[p.argmax(1)]
    pd_ = 1.0 - p[:, 0]
    binary = np.stack([1 - pd_, np.zeros_like(pd_), np.zeros_like(pd_), pd_], 1)
    mean = (p * w[:, None]).sum(0) / w.sum()
    return {"ordinal_soft": p, "ordinal_hard": hard, "binary": binary, "uniform": np.tile(mean, (len(p), 1))}

P = pp.apply_gf_mode(pp.default_params(), a.gf_mode); P["gsd_unc"] = a.gsd_uncertainty
rows = []
for d in sorted(glob.glob(os.path.join(a.root, "seed*_*"))):
    m = re.match(r"seed(\d+)_(T|noT)$", os.path.basename(d)); f = os.path.join(d, "stage2_conversion", "detected_buildings.csv")
    if not m or not os.path.exists(f): continue
    df = pd.read_csv(f)
    B0 = {"area_m2": df["area_m2"].to_numpy(float),
          "probs": df[["P_no_damage", "P_minor", "P_major", "P_destroyed"]].to_numpy(float),
          "struct_idx": df["structure"].map({s: i for i, s in enumerate(pp.STRUCTS)}).to_numpy(int)}
    for name, pr in variants(B0).items():
        B = dict(B0); B["probs"] = pr; B["legacy"] = pr.argmax(1)
        est = pp.point_estimate(B, P, "soft")
        out, _ = pp.monte_carlo(B, P, a.n_mc, np.random.default_rng(a.seed))
        S = pp.mc_summary(out)
        r = {"seed": int(m[1]), "temperature": "own T" if m[2] == "T" else "T=1", "variant": name,
             "generated_point_t": est["gen_kg"] / 1e3, "recovered_point_t": est["rec_kg"] / 1e3, "unep_style_point_t": est["unep_t"]}
        for k in ("generated", "recovered"):
            r[k + "_median_t"] = S[k]["median"] / 1e3; r[k + "_p05_t"] = S[k]["p05"] / 1e3; r[k + "_p95_t"] = S[k]["p95"] / 1e3
        r["unep_style_median_t"] = S["unep"]["median"]
        if a.ref_area_km2 and a.covered_km2:
            r["density_ratio_to_reference"] = (S["unep"]["median"] / a.covered_km2) / (a.ref_t / a.ref_area_km2)
        rows.append(r)
if not rows: raise SystemExit("No finished runs with detected_buildings.csv in " + a.root)
R = pd.DataFrame(rows); R.to_csv(os.path.join(a.root, "rafah_ablation.csv"), index=False, float_format="%.1f")
print(R.to_string(index=False))
g = R.groupby(["temperature", "variant"])[["recovered_median_t", "unep_style_median_t"]].agg(["mean", "std"]).round(0)
print("\nMean and sample SD over seeds:"); print(g.to_string())

