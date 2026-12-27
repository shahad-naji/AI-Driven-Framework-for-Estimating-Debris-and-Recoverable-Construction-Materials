#!/usr/bin/env python3
r"""
xbd_calib_export.py - Task 10 part A: export per-building damage probabilities on
xBD images the model has NOT trained on, with the true class, for calibration.py.

Reads <test-dir>\images\*_pre_disaster.png / *_post_disaster.png and
<test-dir>\labels\*_post_disaster.json (xBD polygons in pixel coordinates, with
properties.subtype). For every labelled building it runs the SAME inference as
chain_core.py (tile 512, no legacy resize), averages the four class
probabilities over the polygon (the same aggregation the pipeline uses), and
records the true class and the footprint area.

  python pipeline\xbd_calib_export.py `
    --test-dir xView2_Project\test --out-dir TASK10_123_data --seed 1

Writes (one row per building):
  all_probs.csv                       every building
  val_probs.csv / test_probs.csv      split BY IMAGE (no image in both), 50/50
Columns: image, disaster, uid, y (0..3), p0..p3, area_m2, gsd

Fit T on val_probs.csv, report on test_probs.csv:
  python pipeline\\calibration.py --val TASK10_v2_data\\val_probs.csv --test TASK10_v2_data\\test_probs.csv --out-dir TASK10_calib

Notes (state them in the paper):
  * Uses the labelled xBD footprints, so localisation errors are not included; this
    calibrates the CLASSIFICATION probabilities only.
  * "un-classified" buildings are skipped.
  * Images must be unseen by the damage model. Different images of the same
    disasters as training are still the same disasters.
  * Not run by me (needs your weights): use --limit 3 first, then the full set.
  * `python xbd_calib_export.py --self-test` checks the label parsing offline.
"""
import argparse, glob, json, os, re, sys, types

import numpy as np

CLS = {"no-damage": 0, "minor-damage": 1, "major-damage": 2, "destroyed": 3}
_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def wkt_rings(wkt):
    """Outer rings of a POLYGON / MULTIPOLYGON WKT as Nx2 arrays (holes ignored)."""
    body = wkt[wkt.index("("):]
    rings = []
    for grp in re.findall(r"\(\s*\(([^()]*)\)", body):   # first ring of each polygon
        nums = [float(x) for x in _NUM.findall(grp)]
        if len(nums) >= 6:
            rings.append(np.array(nums, dtype=np.float64).reshape(-1, 2))
    return rings


def parse_labels(path):
    d = json.load(open(path, encoding="utf-8"))
    gsd = d.get("metadata", {}).get("gsd")
    out = []
    for f in d["features"]["xy"]:
        sub = f["properties"].get("subtype")
        if sub not in CLS:
            continue
        out.append({"uid": f["properties"].get("uid"), "y": CLS[sub], "rings": wkt_rings(f["wkt"])})
    return out, gsd


def polygon_mask(rings, shape):
    import cv2
    m = np.zeros(shape, np.uint8)
    for r in rings:
        cv2.fillPoly(m, [np.round(r).astype(np.int32)], 1)
    return m.astype(bool)


def self_test():
    import tempfile
    w = "POLYGON ((10 10, 30 10, 30 20, 10 20, 10 10))"
    r = wkt_rings(w)
    assert len(r) == 1 and r[0].shape == (5, 2)
    m = polygon_mask(r, (40, 50))
    assert 150 <= m.sum() <= 250, m.sum()
    lab = {"metadata": {"gsd": 0.46}, "features": {"xy": [
        {"properties": {"uid": "a", "subtype": "destroyed"}, "wkt": w},
        {"properties": {"uid": "b", "subtype": "un-classified"}, "wkt": w}]}}
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "x_post_disaster.json")
        json.dump(lab, open(p, "w"))
        b, g = parse_labels(p)
    assert len(b) == 1 and b[0]["y"] == 3 and g == 0.46
    print("self-test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--test-dir", default=r"xView2_Project\test")
    ap.add_argument("--out-dir", default="TASK10_data")
    ap.add_argument("--model", default=None)
    ap.add_argument("--loc-model", default=None)
    ap.add_argument("--project-root", default=None)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--legacy-resize", action="store_true",
                    help="squeeze each whole image to tile x tile (the pipeline's old behaviour) "
                         "instead of tiling at native scale")
    ap.add_argument("--rgb", action="store_true", help="swap colour channels (BGR->RGB) before inference")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (trial run)")
    a = ap.parse_args()
    if a.self_test:
        return self_test()

    import cv2
    import pandas as pd
    import task1_v2 as pp            # must sit next to this file
    args = types.SimpleNamespace(
        model=a.model or pp.DEFAULT_MODEL, loc_model=a.loc_model or pp.DEFAULT_LOC_MODEL,
        project_root=a.project_root or pp.DEFAULT_PROJECT_ROOT)
    models = pp.load_models(args)

    labs = sorted(glob.glob(os.path.join(a.test_dir, "labels", "*_post_disaster.json")))
    if a.limit:
        labs = labs[:a.limit]
    if not labs:
        sys.exit("no *_post_disaster.json in " + os.path.join(a.test_dir, "labels"))
    rows = []
    for k, lp in enumerate(labs):
        base = os.path.basename(lp)[:-len("_post_disaster.json")]
        pre = cv2.imread(os.path.join(a.test_dir, "images", base + "_pre_disaster.png"))
        post = cv2.imread(os.path.join(a.test_dir, "images", base + "_post_disaster.png"))
        if pre is None or post is None:
            print("missing images for", base); continue
        blds, gsd = parse_labels(lp)
        if a.rgb:
            pre, post = pre[..., ::-1].copy(), post[..., ::-1].copy()
        _, cum = pp.predict(models, pre, post, a.tile, a.legacy_resize)
        pm = pp.cumulative_to_probs(cum)                     # (4,H,W)
        H, W = pre.shape[:2]
        disaster = base.rsplit("_", 1)[0]
        n0 = len(rows)
        for b in blds:
            m = polygon_mask(b["rings"], (H, W))
            if m.sum() == 0:
                continue
            p = [float(pm[c][m].mean()) for c in range(4)]
            rows.append({"image": base, "disaster": disaster, "uid": b["uid"], "y": b["y"],
                         "p0": p[0], "p1": p[1], "p2": p[2], "p3": p[3],
                         "area_m2": float(m.sum()) * (gsd or 0.465) ** 2, "gsd": gsd})
        print("[%d/%d] %s: %d buildings" % (k + 1, len(labs), base, len(rows) - n0), flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(a.out_dir, exist_ok=True)
    df.to_csv(os.path.join(a.out_dir, "all_probs.csv"), index=False)
    rng = np.random.default_rng(a.seed)
    imgs = np.array(sorted(df["image"].unique()))
    rng.shuffle(imgs)
    val_imgs = set(imgs[: len(imgs) // 2])
    v = df[df["image"].isin(val_imgs)]
    t = df[~df["image"].isin(val_imgs)]
    v.to_csv(os.path.join(a.out_dir, "val_probs.csv"), index=False)
    t.to_csv(os.path.join(a.out_dir, "test_probs.csv"), index=False)
    print("buildings: %d  (val %d from %d images | test %d from %d images)"
          % (len(df), len(v), len(val_imgs), len(t), len(imgs) - len(val_imgs)))
    print("accuracy (argmax): %.3f" % (df[["p0", "p1", "p2", "p3"]].to_numpy().argmax(1) == df["y"].to_numpy()).mean())
    print("class counts (all):", df["y"].value_counts().sort_index().to_dict())
    json.dump({"test_dir": a.test_dir, "model": args.model, "tile": a.tile, "legacy_resize": a.legacy_resize, "rgb": a.rgb, "seed": a.seed,
               "n_images": int(len(imgs)), "n_buildings": int(len(df))},
              open(os.path.join(a.out_dir, "export_config.json"), "w"), indent=2)


if __name__ == "__main__":
    main()

