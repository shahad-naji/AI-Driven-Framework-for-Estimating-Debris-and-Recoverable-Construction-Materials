#!/usr/bin/env python3
"""
xbd_gsd.py - measure the real ground sample distance of xBD images from their
own label files, by comparing building positions in pixels (features.xy) with
the same buildings in lon/lat (features.lng_lat). No assumptions about the
metadata 'gsd' field.

    python xbd_gsd.py --labels "xView2_Project\\xBD\\train\\labels" [--max 800]

Per image: take building centroids, form all pairs more than 150 px apart,
and compute metres / pixels for each pair (equirectangular distance, fine at
these sizes). The image GSD is the median ratio. The script prints the
distribution across images next to the metadata 'gsd' field.
"""
import argparse
import glob
import json
import math
import re

import numpy as np

R = 6371008.8


def centroid(wkt):
    nums = re.findall(r"(-?\d+\.?\d*(?:[eE][-+]?\d+)?)\s+(-?\d+\.?\d*(?:[eE][-+]?\d+)?)", wkt)
    a = np.array([[float(x), float(y)] for x, y in nums])
    return a.mean(0)


def image_gsd(path, min_px=150.0, max_pairs=400):
    d = json.load(open(path))
    f = d["features"]
    xy = {o["properties"].get("uid"): centroid(o["wkt"]) if "wkt" in o
          else centroid(o["properties"]["wkt"]) for o in f["xy"]}
    ll = {o["properties"].get("uid"): centroid(o["wkt"]) if "wkt" in o
          else centroid(o["properties"]["wkt"]) for o in f["lng_lat"]}
    uids = [u for u in xy if u in ll]
    if len(uids) < 2:
        return None
    P = np.array([xy[u] for u in uids])
    G = np.array([ll[u] for u in uids])
    rng = np.random.default_rng(0)
    ratios = []
    idx = [(i, j) for i in range(len(uids)) for j in range(i + 1, len(uids))]
    if len(idx) > 20000:
        idx = [idx[k] for k in rng.choice(len(idx), 20000, replace=False)]
    for i, j in idx:
        dp = float(np.hypot(*(P[i] - P[j])))
        if dp < min_px:
            continue
        lat0 = math.radians((G[i, 1] + G[j, 1]) / 2)
        dx = math.radians(G[i, 0] - G[j, 0]) * math.cos(lat0) * R
        dy = math.radians(G[i, 1] - G[j, 1]) * R
        ratios.append(math.hypot(dx, dy) / dp)
        if len(ratios) >= max_pairs:
            break
    if not ratios:
        return None
    return float(np.median(ratios)), float(np.std(ratios) / np.median(ratios)), d.get("metadata", {}).get("gsd")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--max", type=int, default=800)
    ap.add_argument("--pattern", default="*_pre_disaster.json")
    a = ap.parse_args()
    files = sorted(glob.glob(a.labels + "/" + a.pattern))[:: max(1, len(glob.glob(a.labels + "/" + a.pattern)) // a.max or 1)]
    out = []
    for p in files:
        try:
            r = image_gsd(p)
        except Exception as e:
            continue
        if r:
            out.append(r)
    if not out:
        print("No usable files (check --labels / --pattern)")
        return
    m = np.array([[o[0], o[1], o[2] if o[2] else np.nan] for o in out])
    print("images measured: %d" % len(m))
    print("measured GSD m/px  min %.3f | p10 %.3f | median %.3f | p90 %.3f | max %.3f"
          % (m[:, 0].min(), *np.percentile(m[:, 0], [10, 50, 90]), m[:, 0].max()))
    print("median within-image spread: %.1f%%" % (100 * np.median(m[:, 1])))
    ok = ~np.isnan(m[:, 2])
    if ok.any():
        print("metadata gsd / measured gsd: median %.2f (min %.2f, max %.2f)"
              % (np.median(m[ok, 2] / m[ok, 0]), (m[ok, 2] / m[ok, 0]).min(), (m[ok, 2] / m[ok, 0]).max()))


if __name__ == "__main__":
    main()

