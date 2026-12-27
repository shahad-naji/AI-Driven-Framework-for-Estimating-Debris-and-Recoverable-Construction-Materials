#!/usr/bin/env python3
"""
=============================================================================
PHOENIX CHAIN v1 - the full case-study run for Task 2
=============================================================================
Runs the chain in sequence on one region, times every stage, records the
hardware, and writes the tables Task 2 asks for:

  Stage 1  Damage        satellite pre/post tiles -> buildings, footprint
                         area, class probabilities   (chain_core.py)
  Stage 2  Conversion    damage + area + floors + literature coefficients
                         -> generated debris, recoverable / landfill mass,
                         low / central / high, +/-20% sensitivity
  Stage 3  Materials     YOLOv8-seg on GROUND PHOTOS of debris -> measured
                         material mix (bootstrap over photos), used as an
                         alternative composition in Stage 2

IMPORTANT, stated honestly in the outputs and the paper:
  * Stage 3 runs on a different kind of image (ground photos, not
    satellite). It cannot pass pixels or building masks to Stage 1/2. It is
    linked to the chain through ONE parameter: the material composition.
  * The photos are not a random sample of the district and are not tied to
    the buildings in the tiles.
  * YOLO measures visible-surface AREA share. Treating it as MASS share is an
    UNSOURCED assumption, so the YOLO composition is a VARIANT; the main
    result keeps the sourced literature composition (Malia 2010).

ONE COMMAND (extra options are passed through to chain_core.py):

  python chain_run.py --gsd 0.3833 --target-gsd 0.93 --gf-mode source --gsd-uncertainty 0.033 ^
      --model <damage weights> --temperature <T of that model> ^
      --image-folder <satellite tiles> --ground-photos <ground photo folder> ^
      --material-model <best.pt> --pre-date "<date>" --post-date "<date>" ^
      --out-dir TASK2_run --seed 42
=============================================================================
"""
import os
import sys
import glob
import json
import time
import copy
import argparse
import platform

import numpy as np
import pandas as pd
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import task1_v2 as pp
except ImportError:                                  # your file name on disk
    import task1_v2 as pp

CHAIN_VERSION = "1.0"

# YOLO class -> Task 1 material. Declared mapping (ASSUMPTION, state it in the paper):
#   "metal" is treated as steel; every class that is not concrete, brick, steel or timber
#   is pooled into "other" (glass, plastic, foam, general waste, gypsum board, pipes, stone).
#   Tile goes with brick because the pipeline's literature composition counts tiles and ceramics
#   (17 01 03) in the brick stream; stone stays in "other" because it has no matching stream;
#   the mapping is written to chain_config.json so each run records it.
YOLO_TO_MATERIAL = {"wood": "timber", "metal": "steel", "glass": "other",
                    "concrete": "concrete", "brick": "brick", "plastic": "other",
                    "foam": "other", "general_w": "other", "gypsum_board": "other",
                    "pipes": "other", "stone": "other", "tile": "brick"}

REFERENCE = {
    "source": "UNOSAT / UNEP, Gaza Strip - Preliminary Debris Quantification",
    "damage_assessment_date": "4 April 2025",
    "published": "May 2025",
    "tonnes": 6503788,
    "method": "1 t of debris per built m2 of every damaged structure, unweighted; "
              "not field validated",
}


def log(m=""):
    print(m, flush=True)


def extra_args(argv):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--ground-photos", required=True,
                    help="folder of ground photos for Stage 3")
    ap.add_argument("--material-model", required=True, help="YOLOv8-seg best.pt")
    ap.add_argument("--yolo-conf", type=float, default=0.25)
    ap.add_argument("--yolo-imgsz", type=int, default=None,
                    help="inference size; default = ultralytics default. Use the "
                         "imgsz from the training args.yaml")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--pre-date", default="UNRECORDED")
    ap.add_argument("--post-date", default="UNRECORDED")
    ap.add_argument("--reference-t", type=float, default=REFERENCE["tonnes"])
    ap.add_argument("--reference-area-km2", type=float, default=None,
                    help="area the reference figure covers (only if you have a "
                         "source for it); enables a density comparison")
    return ap.parse_known_args(argv)


# =============================================================================
# STAGE 1
# =============================================================================
def run_stage1(args, models, scale, gsd_work):
    pre_paths = sorted(glob.glob(os.path.join(args.image_folder, "*pre*.png")))
    if not pre_paths:
        sys.exit("No *pre*.png images in " + args.image_folder)
    parts, covered_m2, n_pairs = [], 0.0, 0
    for pre_path in pre_paths:
        post_path = pre_path.replace("_pre_", "_post_")
        if not os.path.exists(post_path):
            log("Missing post image: " + post_path)
            continue
        pre, post = cv2.imread(pre_path), cv2.imread(post_path)
        if pre is None or post is None:
            log("Cannot read pair: " + pre_path)
            continue
        if pre.shape != post.shape:
            post = cv2.resize(post, (pre.shape[1], pre.shape[0]))
        name = os.path.basename(pre_path)
        pp.B_dims[name] = (pre.shape[1], pre.shape[0])
        n_pairs += 1
        covered_m2 += pre.shape[0] * pre.shape[1] * args.gsd ** 2
        loc, cum = pp.predict(models, pp.resample(pre, scale), pp.resample(post, scale),
                              args.tile, args.legacy_resize)
        det, labels = pp.extract_buildings(loc, cum, args, gsd_work)
        if det is None:
            log("%s: no buildings" % name)
            continue
        n = len(det["area_m2"])
        det["tile"] = np.array([name] * n)
        det["cx_orig"] = det["cx"] / scale
        det["cy_orig"] = det["cy"] / scale
        parts.append(det)
        log("%s: %d buildings" % (name, n))
    if not parts:
        sys.exit("No buildings detected in any tile.")
    return parts, covered_m2, n_pairs


# =============================================================================
# STAGE 3
# =============================================================================
def analyse_ground_photos(args):
    """Return one row per photo with the mask area (px, union per class) of
    every YOLO class. The only function that needs ultralytics."""
    from ultralytics import YOLO
    model = YOLO(args.material_model)
    names = list(model.names.values())
    unknown = [n for n in names if n not in YOLO_TO_MATERIAL]
    if unknown:
        sys.exit("Classes not in YOLO_TO_MATERIAL: %s" % unknown)
    paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        paths += glob.glob(os.path.join(args.ground_photos, ext))
    if not paths:
        sys.exit("No photos in " + args.ground_photos)
    rows = []
    for p in sorted(paths):
        kw = dict(source=p, conf=args.yolo_conf, verbose=False, save=False)
        if args.yolo_imgsz:
            kw["imgsz"] = args.yolo_imgsz
        r = model.predict(**kw)[0]
        areas = {n: 0.0 for n in names}
        n_det = 0
        if r.masks is not None and len(r.masks.data):
            md = r.masks.data.cpu().numpy() > 0.5
            cls = r.boxes.cls.cpu().numpy().astype(int)
            for k in set(cls.tolist()):
                areas[model.names[k]] = float(md[cls == k].any(axis=0).sum())
            n_det = int(len(cls))
        rows.append({"image": os.path.basename(p), "n_detections": n_det, **areas})
    return pd.DataFrame(rows)


def material_shares(df, materials):
    """Per-photo share of each Task 1 material (rows sum to 1); photos with no
    detections are dropped."""
    cols = [c for c in YOLO_TO_MATERIAL if c in df.columns]
    A = df[cols].to_numpy(float)
    tot = A.sum(1)
    keep = tot > 0
    S = A[keep] / tot[keep, None]
    M = np.zeros((len(S), len(materials)))
    for j, c in enumerate(cols):
        M[:, materials.index(YOLO_TO_MATERIAL[c])] += S[:, j]
    return M, keep


def bootstrap_shares(M, n_boot, rng):
    idx = rng.integers(0, len(M), (n_boot, len(M)))
    boot = M[idx].mean(1)
    return {"mean": M.mean(0), "p05": np.percentile(boot, 5, axis=0),
            "p95": np.percentile(boot, 95, axis=0)}


# =============================================================================
# MAIN
# =============================================================================
def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ex, rest = extra_args(argv)
    args = pp.get_args(rest)
    out = args.out_dir
    os.makedirs(out, exist_ok=True)
    t_all = time.time()
    rng = np.random.default_rng(args.seed)

    P = pp.apply_gf_mode(pp.default_params(), args.gf_mode)
    P["gsd_unc"] = args.gsd_uncertainty
    if args.floors is not None:
        P["floors"] = {c: args.floors for c in pp.CLASSES}
    scale = (args.gsd / args.target_gsd) if args.target_gsd else 1.0
    gsd_work = args.target_gsd if args.target_gsd else args.gsd
    if args.legacy_resize:
        scale, gsd_work = 1.0, args.gsd

    timings = {}
    # ---------------- Stage 1 ----------------
    log("=== Stage 1: damage assessment (satellite) ===")
    t0 = time.time()
    models = pp.load_models(args)
    timings["model_loading_s"] = time.time() - t0
    t0 = time.time()
    parts, covered_m2, n_pairs = run_stage1(args, models, scale, gsd_work)
    B = pp.build_building_set(parts, args, None)
    if args.temperature != 1.0:      # the same rescaling as chain_core.py
        B["probs"] = pp.temperature_scale(B["probs"], args.temperature)
        log("Damage probabilities rescaled with temperature T = %.3f (fitted on xBD)" % args.temperature)
    timings["stage1_damage_s"] = time.time() - t0
    hard = B["probs"].argmax(1)
    s1 = {"tile_pairs": n_pairs, "buildings": len(hard),
          "buildings_touching_tile_edge": int(B["touches_border"].sum()),
          "footprint_m2_total": float(B["area_m2"].sum()),
          "covered_area_km2_if_no_overlap": covered_m2 / 1e6}
    for k, c in enumerate(pp.CLASSES):
        s1["n_argmax_" + c] = int((hard == k).sum())
        s1["n_expected_" + c] = float(B["probs"][:, k].sum())

    # ---------------- Stage 2 ----------------
    log("=== Stage 2: damage -> debris -> recoverable material ===")
    t0 = time.time()
    est = pp.point_estimate(B, P, args.damage_mode)
    mc_out, mc_rec = pp.monte_carlo(B, P, args.n_mc, np.random.default_rng(args.seed))
    mc = pp.mc_summary(mc_out)
    sens = pp.run_sensitivity(B, P, args.damage_mode)
    timings["stage2_conversion_s"] = time.time() - t0
    run_info = {"chain_version": CHAIN_VERSION, "pipeline_version": pp.VERSION,
                "args": vars(args), "extra_args": vars(ex)}
    s2 = pp.write_outputs(B, P, args, est, mc, mc_rec, sens, run_info,
                          os.path.join(out, "stage2_conversion"))
    pp.report(s2, mc, sens, args)

    # ---------------- Stage 3 ----------------
    log("\n=== Stage 3: material identification (ground photos) ===")
    t0 = time.time()
    df = analyse_ground_photos(ex)
    df.to_csv(os.path.join(out, "stage3_ground_photo_areas.csv"), index=False)
    M, keep = material_shares(df, pp.MATERIALS)
    if len(M) < 2:
        sys.exit("Fewer than two photos with detections; cannot bootstrap.")
    bs = bootstrap_shares(M, ex.n_boot, np.random.default_rng(args.seed + 1))
    timings["stage3_materials_s"] = time.time() - t0
    pd.DataFrame({"image": df["image"], "used": keep}).to_csv(
        os.path.join(out, "stage3_photos_used.csv"), index=False)
    # provenance sheet to be filled by hand; nothing is guessed here
    pd.DataFrame({"image": df["image"], "source": "", "date": "", "location": "",
                  "licence": ""}).to_csv(os.path.join(out, "ground_photo_provenance_TO_FILL.csv"),
                                         index=False)

    # variant: YOLO composition for RC
    P_y = copy.deepcopy(P)
    P_y["comp"]["RC"] = {m: (float(bs["p05"][j]), float(bs["mean"][j]), float(bs["p95"][j]))
                         for j, m in enumerate(pp.MATERIALS)}
    est_y = pp.point_estimate(B, P_y, args.damage_mode)
    mcy_out, mcy_rec = pp.monte_carlo(B, P_y, args.n_mc, np.random.default_rng(args.seed))
    mcy = pp.mc_summary(mcy_out)
    lit_share = pp._arrays(P)[1][0]
    comp = pd.DataFrame({
        "material": pp.MATERIALS,
        "literature_share": lit_share,
        "photo_share_mean": bs["mean"], "photo_share_p05": bs["p05"],
        "photo_share_p95": bs["p95"],
        "recovered_t_literature_point": est["R_km"].sum(0) / 1000,
        "recovered_t_photo_point": est_y["R_km"].sum(0) / 1000,
        "recovered_t_literature_mc_median": np.median(mc_rec, 0) / 1000,
        "recovered_t_photo_mc_median": np.median(mcy_rec, 0) / 1000,
        "recovered_t_photo_mc_p05": np.percentile(mcy_rec, 5, axis=0) / 1000,
        "recovered_t_photo_mc_p95": np.percentile(mcy_rec, 95, axis=0) / 1000})
    comp.to_csv(os.path.join(out, "stage3_composition_comparison.csv"), index=False,
                float_format="%.4f")
    s3 = {"photos_total": len(df), "photos_with_detections": int(keep.sum()),
          "detections_total": int(df["n_detections"].sum())}

    # ---------------- comparison with the external reference ----------------
    ours = mc["unep"]
    cmp_row = {
        "reference": REFERENCE["source"],
        "reference_damage_assessment_date": REFERENCE["damage_assessment_date"],
        "reference_published": REFERENCE["published"],
        "reference_method": REFERENCE["method"],
        "reference_t": ex.reference_t,
        "our_unep_style_t_point": s2["unep_style_debris_t_point"],
        "our_unep_style_t_mc_median": ours["median"],
        "our_unep_style_t_mc_p05": ours["p05"], "our_unep_style_t_mc_p95": ours["p95"],
        "our_to_reference_ratio_median": ours["median"] / ex.reference_t,
        "our_pre_imagery": ex.pre_date, "our_post_imagery": ex.post_date,
        "our_covered_area_km2_if_no_overlap": s1["covered_area_km2_if_no_overlap"],
        "NOTE": "Our tiles cover only part of Rafah, hand-selected, and post imagery "
                "predates the reference damage assessment. The ratio is NOT a "
                "validation; explain the gap (coverage, dates, method).",
    }
    if ex.reference_area_km2:
        cmp_row["reference_t_per_km2"] = ex.reference_t / ex.reference_area_km2
        cmp_row["our_unep_style_t_per_km2"] = ours["median"] / s1["covered_area_km2_if_no_overlap"]
    pd.DataFrame([cmp_row]).to_csv(os.path.join(out, "comparison_with_reference.csv"), index=False)

    # ---------------- stage table, runtime, hardware ----------------
    timings["total_wall_clock_s"] = time.time() - t_all
    stage_rows = [
        {"stage": "1 Damage (satellite)", "input": "%d pre/post tile pairs, %.4g m/px resampled to %.4g"
         % (n_pairs, args.gsd, gsd_work),
         "output": "%d buildings; argmax classes %s" % (
             s1["buildings"], [s1["n_argmax_" + c] for c in pp.CLASSES]),
         "runtime_s": timings["stage1_damage_s"] + timings["model_loading_s"]},
        {"stage": "2 Conversion", "input": "building areas, class probabilities, coefficients",
         "output": "generated %.0f t (MC median %.0f, 90%% %.0f-%.0f); recoverable %.0f t (MC median %.0f, 90%% %.0f-%.0f)"
         % (s2["generated_t_point"], mc["generated"]["median"] / 1000,
            mc["generated"]["p05"] / 1000, mc["generated"]["p95"] / 1000,
            s2["recovered_t_point"], mc["recovered"]["median"] / 1000,
            mc["recovered"]["p05"] / 1000, mc["recovered"]["p95"] / 1000),
         "runtime_s": timings["stage2_conversion_s"]},
        {"stage": "3 Materials (ground photos)",
         "input": "%d ground photos" % s3["photos_total"],
         "output": "material shares (area), recoverable by material under photo composition: %.0f t (MC median %.0f)"
         % (est_y["rec_kg"] / 1000, mcy["recovered"]["median"] / 1000),
         "runtime_s": timings["stage3_materials_s"]},
    ]
    pd.DataFrame(stage_rows).to_csv(os.path.join(out, "stage_by_stage_table.csv"), index=False)
    pd.DataFrame([timings]).to_csv(os.path.join(out, "runtime_table.csv"), index=False,
                                   float_format="%.2f")
    hw = {"python": platform.python_version(), "os": platform.platform(),
          "cpu": platform.processor(), "numpy": np.__version__, "opencv": cv2.__version__,
          "device": str(getattr(models, "device", "unknown"))}
    try:
        import torch
        hw["torch"] = torch.__version__
        hw["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except Exception:
        pass
    try:
        import ultralytics
        hw["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    pd.DataFrame([hw]).to_csv(os.path.join(out, "hardware_table.csv"), index=False)

    cfg = {"chain_version": CHAIN_VERSION, "args": vars(args), "extra": vars(ex),
           "seed": args.seed, "yolo_to_material": YOLO_TO_MATERIAL, "reference": REFERENCE,
           "timings_s": timings, "hardware": hw, "stage1": s1, "stage3": s3}
    with open(os.path.join(out, "chain_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, default=str)

    # ---------------- console summary ----------------
    log("\n" + "=" * 72)
    log("CHAIN SUMMARY")
    log("=" * 72)
    for r in stage_rows:
        log("%-28s %7.1f s | %s" % (r["stage"], r["runtime_s"], r["output"]))
    log("Total wall-clock: %.1f s (hardware: %s)" % (timings["total_wall_clock_s"], hw.get("gpu", hw["device"])))
    log("UNEP-style on our tiles: median %.0f t (90%% %.0f-%.0f) vs reference %.0f t for all of Rafah"
        % (ours["median"], ours["p05"], ours["p95"], ex.reference_t))
    log("Coverage: about %.2f km2 of tiles, hand-selected; this is not a like-for-like total."
        % s1["covered_area_km2_if_no_overlap"])
    log("Photo composition vs literature (share): ")
    for _, r in comp.iterrows():
        log("  %-9s literature %.3f | photos %.3f (%.3f-%.3f)" % (
            r["material"], r["literature_share"], r["photo_share_mean"],
            r["photo_share_p05"], r["photo_share_p95"]))
    log("Outputs in: " + out)


if __name__ == "__main__":
    main()

