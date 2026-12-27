#!/usr/bin/env python3
"""
=============================================================================
PHOENIX PIPELINE v2  -  satellite damage -> recoverable construction material
=============================================================================
Runs the whole chain on pre/post screenshot pairs:
    localisation model -> damage model -> building extraction -> debris
    generation -> material mix -> recoverable / landfill mass
    -> Monte Carlo uncertainty -> +/-20% sensitivity -> CSV / PNG / TXT outputs

ONE COMMAND (everything else has a default; --gsd has none on purpose):

    python chain_core.py --gsd 0.3833 --target-gsd 0.465 \
        --image-folder <folder with *_pre_*.png and *_post_*.png> \
        --out-dir TASK1_run

    --gsd         metres per pixel of YOUR screenshots (measure it: see
                  check_scale.py). Required: no silent default.
    --target-gsd  resample the screenshots to this metres/pixel before the
                  model sees them, so they look like the xBD training imagery
                  (xBD: "below 0.8 m GSD", Gupta et al. 2019, Sec. 3.2; the
                  CVPRW version says about 0.5 m). Omit to keep native scale.

WHAT CHANGED FROM THE VERSION THAT PRODUCED THE REPORT
  1. Scale is explicit and consistent. One --gsd for the area, recorded in
     run_config.json. Inference runs in tiles at native or target GSD; the
     old whole-image resize to 512x512 is only available as --legacy-resize.
  2. Floors. The Malia rate is kg per m2 of FLOOR area; the old code applied
     it to footprint area, under-counting by the number of storeys. Now
     floors by damage class come from Abdelnour & Roy 2025 Table 1.
  3. Undamaged buildings generate no debris, and generation factors are the
     sourced 0.30 / 0.75 / 1.00 (Abdelnour & Roy 2025, from UNOSAT 2014).
  4. Soft damage. The ordinal outputs are kept as class probabilities per
     building (needed for Task 10). --damage-mode soft|hard|legacy15.
  5. All buildings are RC by default (AbuHamed 2023: 78-88% of damaged
     buildings in Gaza were concrete). The area-based light/masonry/RC rule
     is only used with --structure-types and is UNSOURCED.
  6. RC composition now derives from Malia 2010 Table 7; destroyed-concrete
     recovery comes from Gaza data (0.79-0.91); other recovery fractions are
     declared assumptions. Unverified citations were removed.
  7. Monte Carlo samples ONE set of parameters per run, shared by all
     buildings (the old per-building sampling averages out and gives a
     misleadingly tight interval), and also samples pixel size, floors,
     generation factors, composition and each building's damage class.
  8. Sensitivity is reported on generated AND recovered mass, and includes
     pixel size, floors, generation factors and alternative conventions.
  9. Seeded, command-line driven, georeference-ready, no plt.show().
 10. Building-extraction parameters are in metres, so they do not change
     meaning when the working resolution changes. peak_local_max no longer
     drops buildings near the tile border (exclude_border=False); they are
     flagged in the CSV (touches_border) instead.
 11. The per-building Monte Carlo columns were dropped; uncertainty is
     reported for the area total (what the plan and Task 10 need).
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
import warnings

import numpy as np
import pandas as pd
import cv2
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

warnings.filterwarnings("ignore")

VERSION = "2.2"

CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
MATERIALS = ["concrete", "brick", "steel", "timber", "other"]
STRUCTS = ["RC", "MASONRY", "LIGHT"]

# The user's original locations; override on the command line.
DEFAULT_IMAGE_FOLDER = r"C:\Users\bolaky\PycharmProjects\Rebuild\xView2_Project\rafah_new"
DEFAULT_MODEL = r"C:\Users\bolaky\PycharmProjects\Rebuild\res34_ordinal_cutmix_sampler.pth"
DEFAULT_LOC_MODEL = r"C:\Users\bolaky\PycharmProjects\Rebuild\xView2_Project\weights\res34_loc_0_1_best"
DEFAULT_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# =============================================================================
# CITATIONS - only papers that were opened. Removed from the old version
# until a person opens them: Villoria-Saez & Osmani 2020, Llatas 2011,
# FEMA 2010 (P-831), Steel Construction Institute 2016, Cochran 2007 (as the
# composition source) and Bergsdal 2007 (as the recovery source).
# =============================================================================
CITATIONS = {
    "Malia2010": ("Malia M.A.B. (2010). Construction and demolition waste "
                  "indicators. Extended abstract, Instituto Superior Tecnico, "
                  "Lisbon, October 2010. Table 7 (p. 9)."),
    "Malia2013": ("Malia M., de Brito J., Pinheiro M.D., Bravo M. (2013). "
                  "Construction and demolition waste indicators. Waste "
                  "Management & Research 31(3):241-255. "
                  "doi:10.1177/0734242X12471707 (metadata and abstract "
                  "checked; full text not read)."),
    "Abdelnour2025": ("Abdelnour S., Roy N. (2025). Processing debris from "
                      "destroyed and damaged buildings in Gaza: carbon "
                      "emissions, time frames, and implications for "
                      "rebuilding. Environ. Res.: Infrastruct. Sustain. 5, "
                      "035002. doi:10.1088/2634-4505/adeadc"),
    "AbuHamed2023": ("AbuHamed H., Al Bursh W., Abu Mfarreh S., Yoshida M. "
                     "(2023). Managing post-conflict demolition wastes in "
                     "Gaza Strip: a case study on May 2021 conflict. J. "
                     "Mater. Cycles Waste Manag. 25:684-693. "
                     "doi:10.1007/s10163-022-01570-y"),
    "UNEP2025": ("UNOSAT / UNEP (2025). Gaza Strip - Preliminary Debris "
                 "Quantification (damage assessment 4 April 2025, "
                 "published May 2025)."),
    "UNOSAT2014": ("UNOSAT (2014). Impact of the 2014 conflict in the Gaza "
                   "Strip. Cited through Abdelnour & Roy 2025; NOT opened: "
                   "open it before citing."),
    "xBD2019": ("Gupta R. et al. (2019). xBD: A Dataset for Assessing "
                "Building Damage from Satellite Imagery. arXiv:1911.09296 "
                "(GSD target below 0.8 m, Sec. 3.2; CVPRW version: about "
                "0.5 m)."),
}

# =============================================================================
# PARAMETERS
# Status words: SOURCED, DERIVED, PARTLY SOURCED, ASSUMED, UNSOURCED, MEASURED
# =============================================================================
# Recovery fraction MODES per damage class and material.
# ASSUMED (author-declared) except destroyed concrete (see REC_OVERRIDE).
REC_MODE = {
    "no-damage":    {"concrete": 0.00, "brick": 0.00, "steel": 0.00, "timber": 0.00, "other": 0.00},
    "minor-damage": {"concrete": 0.30, "brick": 0.40, "steel": 0.70, "timber": 0.50, "other": 0.20},
    "major-damage": {"concrete": 0.60, "brick": 0.55, "steel": 0.85, "timber": 0.30, "other": 0.35},
    "destroyed":    {"concrete": 0.85, "brick": 0.70, "steel": 0.95, "timber": 0.15, "other": 0.10},
}
REC_BAND = 0.15  # ASSUMED +/- band around each assumed mode (Monte Carlo)
# Destroyed concrete: Abdelnour & Roy 2025 p.9 (10% hazardous, 88% concrete
# elements -> about 0.79 viable) and AbuHamed 2023 p.690 (111,621 of 122,525 t
# delivered rubble crushed = 0.911). The mode 0.85 is an assumption.
REC_OVERRIDE = {("destroyed", "concrete"): (0.79, 0.85, 0.91)}

# The recovery table of the pipeline that produced the report (falls with
# severity; attributed there to Bergsdal / FEMA / SCI, none of which were
# opened). Kept ONLY as an alternative scenario in the sensitivity analysis.
REC_ORIGINAL_FALLING = {
    "no-damage":    {"concrete": 0.85, "brick": 0.75, "steel": 0.98, "timber": 0.60, "other": 0.40},
    "minor-damage": {"concrete": 0.60, "brick": 0.53, "steel": 0.90, "timber": 0.42, "other": 0.28},
    "major-damage": {"concrete": 0.45, "brick": 0.38, "steel": 0.88, "timber": 0.25, "other": 0.18},
    "destroyed":    {"concrete": 0.25, "brick": 0.18, "steel": 0.70, "timber": 0.10, "other": 0.08},
}


def rec_triplet(cls, mat):
    if (cls, mat) in REC_OVERRIDE:
        return REC_OVERRIDE[(cls, mat)]
    mode = REC_MODE[cls][mat]
    if mode == 0:
        return (0.0, 0.0, 0.0)
    return (max(0.0, mode - REC_BAND), mode, min(1.0, mode + REC_BAND))


def default_params():
    # --- RC composition: Malia 2010 Table 7, residential demolition,
    # concrete-structure buildings, kg/m2 per waste stream (range) ---------
    rc_ranges = {
        "concrete": (492.0, 840.0),                      # 17 01 01
        "brick":    (170.0 + 10.6, 486.0 + 17.6),        # 17 01 02 + 17 01 03
        "steel":    (9.8, 28.4),                         # 17 04 07 mixed metals
        "timber":   (12.0, 58.0),                        # 17 02 01
        "other":    (0.4 + 0.4 + 0.2 + 0.1 + 10.8 + 0.4,  # glass, plastic,
                     2.6 + 7.4 + 1.9 + 2.2 + 64.3 + 0.6),  # bitumen, insul.,
    }                                                    # gypsum, hazardous mix
    comp = {"RC": {m: (lo, (lo + hi) / 2.0, hi)
                   for m, (lo, hi) in rc_ranges.items()}}
    # UNSOURCED fractions kept from the old version, with an ASSUMED +/-20%
    # band; only used with --structure-types.
    unsourced_frac = {
        "MASONRY": {"concrete": 0.15, "brick": 0.70, "steel": 0.03, "timber": 0.07, "other": 0.05},
        "LIGHT":   {"concrete": 0.10, "brick": 0.08, "steel": 0.04, "timber": 0.65, "other": 0.13},
    }
    for s, fr in unsourced_frac.items():
        comp[s] = {m: (0.8 * f, f, 1.2 * f) for m, f in fr.items()}

    return {
        # kg of CDW per m2 of gross FLOOR area: (low, mode, high)
        "wgr": {
            "RC": (805.0, 1088.0, 1371.0),      # Malia 2010 Table 7; mode = midpoint
            "MASONRY": (302.0, 483.0, 664.0),   # UNSOURCED
            "LIGHT": (195.0, 460.0, 725.0),     # UNSOURCED
        },
        "comp": comp,
        # Share of the building's waste that the damage turned into debris.
        # Point value = Abdelnour & Roy 2025 weights; range = UNOSAT 2014
        # class definitions as quoted there (mode = midpoint, ASSUMED).
        "gf_point": {"no-damage": 0.0, "minor-damage": 0.30,
                     "major-damage": 0.75, "destroyed": 1.0},
        "gf_range": {"no-damage": (0.0, 0.0, 0.0),
                     "minor-damage": (0.05, 0.175, 0.30),
                     "major-damage": (0.30, 0.525, 0.75),
                     "destroyed": (0.75, 0.875, 1.0)},
        # Storeys by damage class, Gaza-wide census averages of damaged
        # buildings (Abdelnour & Roy 2025 Table 1). No-damage value is the
        # building-weighted mean of the three (my division); it is unused
        # because undamaged buildings generate no debris.
        "floors": {"no-damage": 2.18, "minor-damage": 2.44,
                   "major-damage": 2.31, "destroyed": 1.92},
        "rec": {c: {m: rec_triplet(c, m) for m in MATERIALS} for c in CLASSES},
        "gsd_unc": 0.033,     # ASSUMED band: 2 x the 1.6% spread of two Ruler measurements in one tile
        "floors_unc": 0.20,   # ASSUMED
    }


def apply_gf_mode(P, mode):
    """Where the Monte Carlo puts the most likely value of the debris generation factor.
    midpoint: the middle of each UNOSAT range (my assumption; the original v2 setting).
    source:   the Abdelnour & Roy weight (0.30 / 0.75 / 1.00), the top of each range, so
              the point estimate is also the most likely value of the sampled factor and
              the range only allows LOWER values. Same bounds either way."""
    P["gf_mode"] = mode
    if mode == "source":
        P["gf_range"] = {c: (lo, P["gf_point"][c], hi)
                         for c, (lo, _m, hi) in P["gf_range"].items()}
    return P


def parameter_table(P, gsd, target_gsd):
    r = P["rec"]
    rows = [
        ("RC total CDW rate (low / mode / high)", "805 / 1088 / 1371", "kg per m2 floor area",
         CITATIONS["Malia2010"] + " Residential demolition, concrete structure. "
         "Mode is the midpoint, not published. Check the same totals in "
         + CITATIONS["Malia2013"], "SOURCED"),
        ("Masonry and light CDW rate", "302/483/664 and 195/460/725", "kg per m2 floor area",
         "No source. Malia gives no per-structure rates; 302 and 664 are single "
         "values from other studies in his Table 4.", "UNSOURCED (only with --structure-types)"),
        ("RC composition", "concrete 60.1%, brick 30.9%, steel 1.7%, timber 3.2%, other 4.1%",
         "share of CDW mass", CITATIONS["Malia2010"] + " Midpoints of the per-stream "
         "kg/m2 ranges, normalised. Steel is only the scrap-metal stream, so it is "
         "probably low.", "DERIVED"),
        ("Masonry and light composition", "old fractions +/-20%", "share of CDW mass",
         "No source.", "UNSOURCED (only with --structure-types)"),
        ("Structure type", "all RC", "-",
         CITATIONS["AbuHamed2023"] + " p.686: 88% of partially and 78.2% of totally "
         "damaged buildings were concrete.", "SUPPORTED"),
        ("Debris generation factor, point", "0 / 0.30 / 0.75 / 1.00", "fraction of building waste",
         CITATIONS["Abdelnour2025"] + " p.10 and Table 1 (weights), from "
         + CITATIONS["UNOSAT2014"] + " Mapping UNOSAT moderate/severe to xBD "
         "minor/major is an assumption.", "SOURCED; class mapping ASSUMED"),
        ("Debris generation factor, range", "5-30%, 30-75%, 75-100%", "fraction",
         "UNOSAT 2014 damage-class ranges as quoted in " + CITATIONS["Abdelnour2025"]
         + (" Mode set to the Abdelnour and Roy weight, the top of each range, so the point "
            "estimate is the most likely value and the range allows only lower values "
            "(assumption)." if P.get("gf_mode") == "source"
            else " Mode set to the midpoint (assumption)."), "SOURCED (secondary)"),
        ("Storeys by damage class", "2.44 / 2.31 / 1.92", "storeys",
         CITATIONS["Abdelnour2025"] + " Table 1 (Gaza-wide, PCBS census). Applied to "
         "Rafah as an assumption.", "SOURCED; transfer ASSUMED"),
        ("Destroyed-building concrete recovery", "0.79 / 0.85 / 0.91", "fraction of debris",
         CITATIONS["Abdelnour2025"] + " p.9 (about 80% viable for crushing) and "
         + CITATIONS["AbuHamed2023"] + " p.690 (91.1% of delivered rubble crushed). "
         "Mode 0.85 is an assumption.", "PARTLY SOURCED"),
        ("All other recovery fractions", "modes in REC_MODE, +/-%.2f" % REC_BAND,
         "fraction of debris", "No source found. Declared assumptions, tested in the "
         "sensitivity analysis; the old FEMA/SCI/Bergsdal attributions are removed.",
         "ASSUMED"),
        ("Image scale (GSD)", "%.4g" % gsd, "m per pixel",
         "Measured from Google Earth Pro (see check_scale.py).", "MEASURED"),
        ("Working scale after resampling",
         "%.4g" % (target_gsd if target_gsd else gsd), "m per pixel",
         CITATIONS["xBD2019"], "SET BY USER"),
        ("GSD uncertainty", "+/-%.0f%%" % (100 * P["gsd_unc"]), "-",
         "Twice the 1.6% spread of two Ruler measurements in one tile (assumed band); replace by the spread over more tiles if measured.", "ASSUMED"),
        ("Storey uncertainty", "+/-%.0f%%" % (100 * P["floors_unc"]), "-",
         "Same convention as the plan's +/-20% sensitivity.", "ASSUMED"),
        ("UNEP-style debris", "1 t per m2 of floor area of every damaged building",
         "t", CITATIONS["UNEP2025"] + " " + CITATIONS["Abdelnour2025"] + " Sec. 2.",
         "SOURCED"),
    ]
    return pd.DataFrame(rows, columns=["Parameter", "Value", "Unit", "Source", "Status"])


# =============================================================================
# SMALL HELPERS
# =============================================================================
def tri(rng, lo, mode, hi):
    """One triangular draw; degenerate ranges return the mode."""
    if hi <= lo:
        return float(mode)
    return float(rng.triangular(lo, min(max(mode, lo), hi), hi))


def tri_arr(rng, lo, mode, hi):
    hi = np.maximum(hi, lo + 1e-9)
    mode = np.clip(mode, lo, hi)
    return rng.triangular(lo, mode, hi)


def temperature_scale(p, T):
    """Temperature scaling of class probabilities, identical to calibration.py softmax_T:
    p_i proportional to p_i ** (1/T). T = 1 leaves them unchanged. T is fitted on xBD
    (calibration.py), never on the study area."""
    if abs(T - 1.0) < 1e-9:
        return p
    lp = np.log(np.clip(p, 1e-12, 1.0)) / T
    lp -= lp.max(1, keepdims=True)
    e = np.exp(lp)
    return e / e.sum(1, keepdims=True)


def log(msg=""):
    print(msg, flush=True)


# =============================================================================
# MODELS AND TILED INFERENCE  (torch is imported only here)
# =============================================================================
class Models:
    pass


def load_models(args):
    import torch
    import torch.nn as nn
    sys.path.insert(0, args.project_root)
    from xView2_Project.zoo.models import Res34_Unet_Loc, Res34_Unet_Double
    from xView2_Project.utils import preprocess_inputs

    m = Models()
    m.torch = torch
    m.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m.preprocess = preprocess_inputs

    dmg = Res34_Unet_Double()
    dmg.res = nn.Conv2d(96, 3, kernel_size=1)          # ordinal head, 3 outputs
    ckpt = torch.load(args.model, map_location=m.device)
    dmg.load_state_dict(ckpt["model"])
    m.dmg = dmg.to(m.device).eval()

    loc = Res34_Unet_Loc()
    ckpt = torch.load(args.loc_model, map_location=m.device, weights_only=False)
    state = {(k[7:] if k.startswith("module.") else k): v
             for k, v in ckpt["state_dict"].items()}
    loc.load_state_dict(state)
    m.loc = loc.to(m.device).eval()
    return m


def _run_tile(m, pre_t, post_t):
    """Same pre-processing as the original script, per tile."""
    torch = m.torch
    xl = m.preprocess(pre_t).transpose(2, 0, 1)
    xd = m.preprocess(np.concatenate([pre_t, post_t], axis=2)).transpose(2, 0, 1)
    xl = torch.tensor(xl, dtype=torch.float32).unsqueeze(0).to(m.device)
    xd = torch.tensor(xd, dtype=torch.float32).unsqueeze(0).to(m.device)
    with torch.no_grad():
        loc = torch.sigmoid(m.loc(xl)).squeeze().cpu().numpy()
        cum = torch.sigmoid(m.dmg(xd)).squeeze(0).cpu().numpy()   # (3,h,w)
    return loc, cum


def predict(m, pre, post, tile, legacy_resize):
    """Return loc probability (H,W) and the 3 cumulative damage probabilities
    (3,H,W) at the resolution of the images passed in."""
    H, W = pre.shape[:2]
    if legacy_resize:        # original behaviour: whole image squeezed to tile x tile
        p = cv2.resize(pre, (tile, tile))
        q = cv2.resize(post, (tile, tile))
        loc, cum = _run_tile(m, p, q)
        loc = cv2.resize(loc, (W, H))
        cum = np.stack([cv2.resize(c, (W, H)) for c in cum])
        return loc.astype(np.float32), cum.astype(np.float32)

    ph, pw = (-H) % tile, (-W) % tile
    pre_p = cv2.copyMakeBorder(pre, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
    post_p = cv2.copyMakeBorder(post, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
    Hp, Wp = pre_p.shape[:2]
    loc = np.zeros((Hp, Wp), np.float32)
    cum = np.zeros((3, Hp, Wp), np.float32)
    for y in range(0, Hp, tile):
        for x in range(0, Wp, tile):
            l, c = _run_tile(m, pre_p[y:y + tile, x:x + tile],
                             post_p[y:y + tile, x:x + tile])
            loc[y:y + tile, x:x + tile] = l
            cum[:, y:y + tile, x:x + tile] = c
    return loc[:H, :W], cum[:, :H, :W]


def resample(img, scale):
    if abs(scale - 1.0) < 1e-6:
        return img
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp)


# =============================================================================
# BUILDING EXTRACTION  (pure numpy / scipy / skimage)
# =============================================================================
def split_merged_buildings(mask, gsd, cfg):
    """Split touching buildings with a distance-transform watershed. All
    length parameters are in metres and converted with the working GSD."""
    def px(metres):
        return max(1, int(round(metres / gsd)))

    min_dist = px(cfg.split_min_dist_m)
    peak_h = cfg.split_peak_m / gsd
    resplit_px = cfg.resplit_area_m2 / gsd ** 2
    resplit_dist = px(cfg.resplit_dist_m)
    min_area_px = max(1, int(round(cfg.min_building_m2 / gsd ** 2)))

    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN,
                         np.ones((3, 3), np.uint8)).astype(bool)
    m = ndimage.binary_fill_holes(m)
    if not m.any():
        return np.zeros(mask.shape, np.int32)

    dist = ndimage.distance_transform_edt(m)
    coords = peak_local_max(dist, min_distance=min_dist, threshold_abs=peak_h,
                            labels=m.astype(np.int32), exclude_border=False)
    if len(coords) == 0:
        lab, _ = ndimage.label(m)
        return lab.astype(np.int32)

    markers = np.zeros(m.shape, np.int32)
    for i, (y, x) in enumerate(coords, start=1):
        markers[y, x] = i
    labels = watershed(-dist, markers, mask=m).astype(np.int32)

    counts = np.bincount(labels.ravel())
    small = counts < min_area_px
    small[0] = False
    labels[small[labels]] = 0

    # second, tighter pass on regions that are still very large
    counts = np.bincount(labels.ravel())
    big = np.where(counts > resplit_px)[0]
    next_id = int(labels.max()) + 1
    for bid in big[big > 0]:
        reg = labels == bid
        sd = ndimage.distance_transform_edt(reg)
        sub = peak_local_max(sd, min_distance=resplit_dist, threshold_abs=peak_h,
                             labels=reg.astype(np.int32), exclude_border=False)
        if len(sub) < 2:
            continue
        mk = np.zeros(labels.shape, np.int32)
        for (y, x) in sub:
            mk[y, x] = next_id
            next_id += 1
        sl = watershed(-sd, mk, mask=reg)
        labels[reg] = sl[reg]
    return labels


def cumulative_to_probs(cum):
    """(3,H,W) cumulative P(y>=1), P(y>=2), P(y>=3) -> (4,H,W) class
    probabilities that sum to 1 (monotonicity enforced)."""
    c1 = cum[0]
    c2 = np.minimum(c1, cum[1])
    c3 = np.minimum(c2, cum[2])
    return np.stack([1 - c1, c1 - c2, c2 - c3, c3])


def extract_buildings(loc_prob, cum, cfg, gsd_work):
    """Return (dict of per-building arrays or None, label image)."""
    mask = loc_prob > cfg.loc_threshold
    labels = split_merged_buildings(mask, gsd_work, cfg)
    ids = np.unique(labels)
    ids = ids[ids > 0]
    if len(ids) == 0:
        return None, labels
    areas_px = np.bincount(labels.ravel())[ids].astype(np.float64)

    probs_map = cumulative_to_probs(cum)
    probs = np.stack([ndimage.mean(probs_map[k], labels, ids) for k in range(4)], axis=1)

    hard_map = ((cum[0] > 0.5).astype(np.uint8) + (cum[1] > 0.5) + (cum[2] > 0.5))
    counts = np.stack([ndimage.sum((hard_map == k).astype(np.float32), labels, ids)
                       for k in range(4)], axis=1)
    legacy = np.empty(len(ids), dtype=int)
    for i, c in enumerate(counts):
        tot = c.sum()
        dmg = c[1:].sum()
        legacy[i] = (int(c[1:].argmax()) + 1) if (tot > 0 and dmg / tot > 0.15 and dmg > 0) \
            else int(c.argmax())

    cy_cx = np.array(ndimage.center_of_mass(np.ones_like(labels, np.float32), labels, ids))
    objs = ndimage.find_objects(labels)
    H, W = labels.shape
    touches = np.array([
        objs[i - 1] is not None and (objs[i - 1][0].start == 0 or objs[i - 1][1].start == 0
                                     or objs[i - 1][0].stop == H or objs[i - 1][1].stop == W)
        for i in ids])
    return {"area_m2": areas_px * gsd_work ** 2, "probs": probs, "legacy": legacy,
            "cy": cy_cx[:, 0], "cx": cy_cx[:, 1], "touches_border": touches}, labels


# =============================================================================
# ESTIMATION  (deterministic point estimate, vectorised)
# =============================================================================
def damage_matrix(B, mode):
    if mode == "soft":
        return B["probs"]
    cls = np.argmax(B["probs"], axis=1) if mode == "hard" else B["legacy"]
    return np.eye(4)[cls]


def _arrays(P):
    T = np.array([P["wgr"][s][1] for s in STRUCTS])
    cm = np.array([[P["comp"][s][m][1] for m in MATERIALS] for s in STRUCTS])
    share = cm / cm.sum(1, keepdims=True)
    gf = np.array([P["gf_point"][c] for c in CLASSES])
    fl = np.array([P["floors"][c] for c in CLASSES])
    rec = np.array([[P["rec"][c][m][1] for m in MATERIALS] for c in CLASSES])
    return T, share, gf, fl, rec


def point_estimate(B, P, mode="soft", area_scale=1.0):
    T, share, gf, fl, rec = _arrays(P)
    area = B["area_m2"] * area_scale ** 2
    S = B["struct_idx"]
    probs = damage_matrix(B, mode)
    gen_bk = area[:, None] * fl[None, :] * gf[None, :] * T[S][:, None]     # (N,K)
    G = probs[:, :, None] * gen_bk[:, :, None] * share[S][:, None, :]      # (N,K,M)
    R = G * rec[None, :, :]
    unep = float((area[:, None] * probs[:, 1:] * fl[None, 1:]).sum())       # t, 1 t/m2
    return {"gen_kg": float(G.sum()), "rec_kg": float(R.sum()),
            "G_km": G.sum(0), "R_km": R.sum(0),
            "gen_b": G.sum((1, 2)), "rec_bm": R.sum(1), "G_bm": G.sum(1),
            "unep_t": unep}


# =============================================================================
# MONTE CARLO  (one parameter set per run, shared by every building)
# =============================================================================
def monte_carlo(B, P, n, rng):
    N = len(B["area_m2"])
    S = B["struct_idx"]
    area0 = B["area_m2"]
    pcum = np.cumsum(B["probs"], axis=1)
    fl0 = np.array([P["floors"][c] for c in CLASSES])
    rl = np.array([[P["rec"][c][m][0] for m in MATERIALS] for c in CLASSES])
    rm = np.array([[P["rec"][c][m][1] for m in MATERIALS] for c in CLASSES])
    rh = np.array([[P["rec"][c][m][2] for m in MATERIALS] for c in CLASSES])

    out = {k: np.empty(n) for k in ("generated", "recovered", "landfill", "unep")}
    rec_mat = np.empty((n, len(MATERIALS)))
    for i in range(n):
        s = tri(rng, 1 - P["gsd_unc"], 1.0, 1 + P["gsd_unc"])
        fm = tri(rng, 1 - P["floors_unc"], 1.0, 1 + P["floors_unc"])
        T = np.array([tri(rng, *P["wgr"][st]) for st in STRUCTS])
        raw = np.array([[tri(rng, *P["comp"][st][m]) for m in MATERIALS] for st in STRUCTS])
        share = raw / raw.sum(1, keepdims=True)
        gfs = np.array([tri(rng, *P["gf_range"][c]) for c in CLASSES])
        rec = tri_arr(rng, rl, rm, rh)
        c = np.minimum((rng.random(N)[:, None] > pcum).sum(1), 3)
        area = area0 * s * s
        gen = area * fl0[c] * fm * gfs[c] * T[S]
        R = gen[:, None] * share[S] * rec[c]
        out["generated"][i] = gen.sum()
        out["recovered"][i] = R.sum()
        out["landfill"][i] = gen.sum() - R.sum()
        out["unep"][i] = float((area * fl0[c] * fm * (c >= 1)).sum())
        rec_mat[i] = R.sum(0)
    return out, rec_mat


def mc_summary(out):
    rows = {}
    for k, v in out.items():
        rows[k] = {"mean": v.mean(), "median": np.median(v),
                   "p05": np.percentile(v, 5), "p95": np.percentile(v, 95)}
    return rows


# =============================================================================
# SENSITIVITY
# =============================================================================
def _scaled(P, path, f, cap=None):
    P2 = copy.deepcopy(P)
    d = P2
    for k in path[:-1]:
        d = d[k]
    val = d[path[-1]]

    def sc(x):
        y = x * f
        return min(cap, y) if cap is not None else y
    d[path[-1]] = tuple(sc(x) for x in val) if isinstance(val, tuple) else sc(val)
    return P2


def _scaled_share(P, struct, mat, f):
    """Scale one material's share and renormalise the others."""
    T, share, _, _, _ = _arrays(P)
    si, mi = STRUCTS.index(struct), MATERIALS.index(mat)
    sh = share[si].copy()
    new = min(0.99, sh[mi] * f)
    others = np.arange(len(MATERIALS)) != mi
    sh[others] *= (1 - new) / sh[others].sum()
    sh[mi] = new
    P2 = copy.deepcopy(P)
    for j, m in enumerate(MATERIALS):
        P2["comp"][struct][m] = (sh[j], sh[j], sh[j])
    return P2


def run_sensitivity(B, P, mode, variation=0.20):
    base = point_estimate(B, P, mode)

    def pct(r):
        return (100 * (r["gen_kg"] / base["gen_kg"] - 1) if base["gen_kg"] else 0.0,
                100 * (r["rec_kg"] / base["rec_kg"] - 1) if base["rec_kg"] else 0.0)

    def scale_all(Pin, section, classes=None):
        P2 = copy.deepcopy(Pin)
        for c in (classes or CLASSES):
            for m in MATERIALS:
                P2[section][c][m] = tuple(min(1.0, x * 1) for x in P2[section][c][m])
        return P2

    def rec_scaled(f, classes):
        P2 = copy.deepcopy(P)
        for c in classes:
            for m in MATERIALS:
                P2["rec"][c][m] = tuple(min(1.0, x * f) for x in P["rec"][c][m])
        return P2

    def floors_scaled(f):
        P2 = copy.deepcopy(P)
        P2["floors"] = {c: v * f for c, v in P["floors"].items()}
        return P2

    # (name, builder(f) -> (P2, area_scale))
    tests = [
        ("Pixel size (GSD)", lambda f: (P, f)),
        ("RC total CDW rate", lambda f: (_scaled(P, ("wgr", "RC"), f), 1.0)),
        ("RC concrete share", lambda f: (_scaled_share(P, "RC", "concrete", f), 1.0)),
        ("Storeys", lambda f: (floors_scaled(f), 1.0)),
        ("Generation factor: minor (cap 1)", lambda f: (_scaled(P, ("gf_point", "minor-damage"), f, 1.0), 1.0)),
        ("Generation factor: major (cap 1)", lambda f: (_scaled(P, ("gf_point", "major-damage"), f, 1.0), 1.0)),
        ("Generation factor: destroyed (cap 1)", lambda f: (_scaled(P, ("gf_point", "destroyed"), f, 1.0), 1.0)),
        ("Recovery: destroyed concrete (cap 1)", lambda f: (_scaled(P, ("rec", "destroyed", "concrete"), f, 1.0), 1.0)),
        ("Recovery: destroyed steel (cap 1)", lambda f: (_scaled(P, ("rec", "destroyed", "steel"), f, 1.0), 1.0)),
        ("Recovery: minor and major, all materials (cap 1)", lambda f: (rec_scaled(f, ["minor-damage", "major-damage"]), 1.0)),
        ("Recovery: all fractions (cap 1)", lambda f: (rec_scaled(f, CLASSES), 1.0)),
    ]
    rows = []
    for name, build in tests:
        lo = pct(point_estimate(B, *(lambda t: (t[0], mode, t[1]))(build(1 - variation))))
        hi = pct(point_estimate(B, *(lambda t: (t[0], mode, t[1]))(build(1 + variation))))
        rows.append({"scenario": name, "type": "+/-%d%%" % round(100 * variation),
                     "gen_minus_pct": lo[0], "gen_plus_pct": hi[0],
                     "rec_minus_pct": lo[1], "rec_plus_pct": hi[1],
                     "rec_range_pct": abs(hi[1] - lo[1])})

    P_fall = copy.deepcopy(P)
    for c in CLASSES:
        for m in MATERIALS:
            P_fall["rec"][c][m] = (REC_ORIGINAL_FALLING[c][m],) * 3
    alts = [
        ("ALT: recovery convention of the old pipeline (falls with severity)", P_fall, mode),
        ("ALT: hard argmax damage class instead of soft", P, "hard"),
        ("ALT: old 15%-damaged-pixels rule", P, "legacy15"),
    ]
    for name, P2, md in alts:
        g, r = pct(point_estimate(B, P2, md))
        rows.append({"scenario": name, "type": "alternative", "gen_minus_pct": np.nan,
                     "gen_plus_pct": g, "rec_minus_pct": np.nan, "rec_plus_pct": r,
                     "rec_range_pct": abs(r)})
    return pd.DataFrame(rows).sort_values("rec_range_pct", ascending=False)


def plot_sensitivity(sens, path, base_rec_t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = sens.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, r in s.iterrows():
        if r["type"] == "alternative":
            ax.barh(i, r["rec_plus_pct"], color="#8a8a8a", height=0.5)
        else:
            ax.barh(i, r["rec_minus_pct"], color="#4A90D9", height=0.5)
            ax.barh(i, r["rec_plus_pct"], color="#D85A30", height=0.5)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels(s["scenario"], fontsize=8)
    ax.set_xlabel("Change in recoverable mass (%%) from base %.0f t" % base_rec_t)
    ax.set_title("Sensitivity: blue = -20%, orange = +20%, grey = alternative")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


# =============================================================================
# GEOREFERENCE (optional)
# =============================================================================
def load_tiles_csv(path):
    if not path:
        return None
    t = pd.read_csv(path)
    need = {"image", "minlon", "minlat", "maxlon", "maxlat"}
    if not need.issubset(t.columns):
        sys.exit("--tiles-csv needs columns: " + ", ".join(sorted(need)))
    return t.set_index("image")


def tiles_overlap_warning(tiles):
    if tiles is None or len(tiles) < 2:
        return 0
    b = tiles[["minlon", "minlat", "maxlon", "maxlat"]].to_numpy()
    n = 0
    for i in range(len(b)):
        for j in range(i + 1, len(b)):
            if (min(b[i, 2], b[j, 2]) > max(b[i, 0], b[j, 0])
                    and min(b[i, 3], b[j, 3]) > max(b[i, 1], b[j, 1])):
                n += 1
    return n


# =============================================================================
# OUTPUTS
# =============================================================================
def write_outputs(B, P, args, est, mc, mc_rec, sens, run_info, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    K, M = len(CLASSES), len(MATERIALS)

    # buildings table
    df = pd.DataFrame({
        "tile": B["tile"], "id": np.arange(len(B["area_m2"])),
        "centroid_x_px": B["cx_orig"], "centroid_y_px": B["cy_orig"],
        "lon": B["lon"], "lat": B["lat"], "touches_border": B["touches_border"],
        "area_m2": B["area_m2"], "structure": [STRUCTS[i] for i in B["struct_idx"]],
        "P_no_damage": B["probs"][:, 0], "P_minor": B["probs"][:, 1],
        "P_major": B["probs"][:, 2], "P_destroyed": B["probs"][:, 3],
        "class_argmax": [CLASSES[i] for i in B["probs"].argmax(1)],
        "class_legacy15": [CLASSES[i] for i in B["legacy"]],
        "generated_kg": est["gen_b"], "recovered_kg": est["rec_bm"].sum(1),
    })
    df["landfill_kg"] = df["generated_kg"] - df["recovered_kg"]
    for j, m in enumerate(MATERIALS):
        df["recovered_%s_kg" % m] = est["rec_bm"][:, j]
    df.to_csv(os.path.join(out_dir, "detected_buildings.csv"), index=False, float_format="%.4f")

    # damage class summary (expected contribution of each class)
    hard = B["probs"].argmax(1)
    cls_rows = []
    for k, c in enumerate(CLASSES):
        g, r = est["G_km"][k].sum() / 1000, est["R_km"][k].sum() / 1000
        cls_rows.append({"Damage_Class": c, "Buildings_argmax": int((hard == k).sum()),
                         "Buildings_expected": float(B["probs"][:, k].sum()),
                         "Generated_t": g, "Recovered_t": r, "Landfill_t": g - r,
                         "Recovery_%": 100 * r / g if g > 0 else 0.0})
    pd.DataFrame(cls_rows).to_csv(os.path.join(out_dir, "damage_class_summary.csv"),
                                  index=False, float_format="%.3f")

    # material summary
    pd.DataFrame({"material": MATERIALS,
                  "generated_t": est["G_km"].sum(0) / 1000,
                  "recovered_t": est["R_km"].sum(0) / 1000,
                  "mc_recovered_median_t": np.median(mc_rec, 0) / 1000,
                  "mc_recovered_p05_t": np.percentile(mc_rec, 5, axis=0) / 1000,
                  "mc_recovered_p95_t": np.percentile(mc_rec, 95, axis=0) / 1000}
                 ).to_csv(os.path.join(out_dir, "material_summary.csv"), index=False,
                          float_format="%.3f")

    # headline summary
    g, r = est["gen_kg"] / 1000, est["rec_kg"] / 1000
    s = {"buildings": len(df), "buildings_touching_border": int(df["touches_border"].sum()),
         "total_footprint_m2": float(B["area_m2"].sum()),
         "generated_t_point": g, "recovered_t_point": r, "landfill_t_point": g - r,
         "unep_style_debris_t_point": est["unep_t"]}
    for k in ("generated", "recovered", "landfill", "unep"):
        for stat, v in mc[k].items():
            s["%s_t_mc_%s" % (k, stat)] = v / 1000 if k != "unep" else v
    pd.DataFrame([s]).to_csv(os.path.join(out_dir, "summary_results.csv"), index=False,
                             float_format="%.3f")

    sens.to_csv(os.path.join(out_dir, "sensitivity_analysis.csv"), index=False,
                float_format="%.2f")
    plot_sensitivity(sens, os.path.join(out_dir, "sensitivity_analysis.png"), r)

    parameter_table(P, args.gsd, args.target_gsd).to_csv(
        os.path.join(out_dir, "parameter_table.csv"), index=False)

    with open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2, default=str)

    write_assumptions(args, B, mc, os.path.join(out_dir, "assumptions.txt"))
    return s


def write_assumptions(args, B, mc, path):
    w = args.target_gsd if args.target_gsd else args.gsd
    txt = f"""ASSUMPTIONS (generated automatically by chain_core.py v{VERSION})
Statuses per coefficient are in parameter_table.csv.

A1 Scale. Screenshots are taken to be {args.gsd:g} m per pixel (measured, same
   altitude for all tiles). Images are processed at {w:g} m per pixel
   ({'resampled to match xBD' if args.target_gsd else 'native scale'}).
A2 Footprints come from the localisation model, not from annotation polygons
   (none exist for this region). Buildings smaller than {args.min_building_m2:g} m2
   and objects narrower than about {2 * args.split_peak_m:g} m are dropped.
   {int(B['touches_border'].sum())} buildings touch a tile edge and are partial.
A3 Floor area = footprint x storeys by damage class, from Gaza-wide census
   averages (Abdelnour & Roy 2025, Table 1), applied to this region.
A4 Structure type: {'light/masonry/RC by footprint area (UNSOURCED)' if args.structure_types else 'all buildings reinforced concrete (AbuHamed 2023: 78-88% of damaged Gaza buildings were concrete)'}.
A5 CDW rate: Malia 2010 Table 7 for residential demolition of concrete
   buildings, 805-1,371 kg/m2 floor area; mode = midpoint, not published. The
   source is European buildings; transfer to this region is the main limitation.
A6 Debris generated = building waste x generation factor (0 / 0.30 / 0.75 /
   1.00 for no damage / minor / major / destroyed). Mapping UNOSAT moderate and
   severe to xBD minor and major is an assumption.
A7 Recovery fractions: destroyed concrete 0.79-0.91 from Gaza data; every
   other fraction is a declared assumption with a +/-{REC_BAND:g} band.
A8 Damage: each building carries class probabilities (mean over its pixels),
   rescaled with temperature T = {args.temperature:g} (fitted on held-out xBD
   buildings, not on the study area; 1 = no scaling). Point estimate mode: {args.damage_mode}.
A9 Intervals: {args.n_mc} Monte Carlo runs (seed {args.seed}) sample one
   parameter set per run for all buildings, plus pixel size
   (+/-{100 * args.gsd_uncertainty:g}%, assumed), storeys (+/-20%, assumed)
   and each building's damage class. They do NOT include errors in the
   localisation mask, domain shift of the classifier on screenshots, or
   buildings missed by the model.
A10 Scale: screenshots measured at {args.gsd:g} m/px, resampled to {args.target_gsd if args.target_gsd else args.gsd:g} m/px. xBD native mean is 0.465 m/px; the damage models were trained on images squeezed 1024 -> 512, i.e. about 0.93 m/px. The localisation model at this scale is not validated.
A11 Imagery dates and source: record them in the manuscript (pre/post dates).
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)


# =============================================================================
# DRIVER
# =============================================================================
def build_building_set(parts, args, tiles):
    B = {k: np.concatenate([p[k] for p in parts]) for k in
         ("area_m2", "probs", "legacy", "cx_orig", "cy_orig", "touches_border")}
    B["tile"] = np.concatenate([p["tile"] for p in parts])
    n = len(B["area_m2"])
    if args.structure_types:       # UNSOURCED area rule, as in the old version
        B["struct_idx"] = np.where(B["area_m2"] < 70, 2,
                                   np.where(B["area_m2"] < 180, 1, 0))
    else:
        B["struct_idx"] = np.zeros(n, dtype=int)
    lon = np.full(n, np.nan)
    lat = np.full(n, np.nan)
    if tiles is not None:
        for t in np.unique(B["tile"]):
            if t in tiles.index:
                row = tiles.loc[t]
                sel = B["tile"] == t
                W, H = B_dims[t]
                lon[sel] = row.minlon + B["cx_orig"][sel] / W * (row.maxlon - row.minlon)
                lat[sel] = row.maxlat - B["cy_orig"][sel] / H * (row.maxlat - row.minlat)
    B["lon"], B["lat"] = lon, lat
    return B


B_dims = {}   # tile name -> (W, H) of the original screenshot


def get_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Phoenix: satellite damage -> recoverable material (v%s)" % VERSION)
    ap.add_argument("--gsd", type=float, required=True,
                    help="metres per pixel of the screenshots (measure it)")
    ap.add_argument("--target-gsd", type=float, default=None,
                    help="resample to this metres/pixel before the models. xBD native mean is 0.465 (xbd_gsd.py), but the damage models in train_fixed.py squeeze each 1024 image to 512, so they were trained at about 0.93. Use 0.93 for them. The localisation model at 0.93 is untested: check one tile with --save-debug.")
    ap.add_argument("--image-folder", default=DEFAULT_IMAGE_FOLDER)
    ap.add_argument("--out-dir", default="TASK1_run")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--loc-model", default=DEFAULT_LOC_MODEL)
    ap.add_argument("--project-root", default=DEFAULT_PROJECT_ROOT)
    ap.add_argument("--tile", type=int, default=512, help="model input size")
    ap.add_argument("--legacy-resize", action="store_true",
                    help="old behaviour: squeeze each image to tile x tile")
    ap.add_argument("--loc-threshold", type=float, default=0.5)
    ap.add_argument("--damage-mode", choices=["soft", "hard", "legacy15"], default="soft")
    ap.add_argument("--gf-mode", choices=["midpoint", "source"], default="midpoint",
                    help="Monte Carlo most-likely value of the debris generation factor: "
                         "midpoint of the UNOSAT range (default, as in the first runs) or the "
                         "sourced Abdelnour & Roy weight (0.30/0.75/1.00)")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="temperature T fitted by calibration.py on held-out xBD buildings; "
                         "damage probabilities are rescaled p ~ p**(1/T) before the estimate. "
                         "1.0 = no scaling. Record the value you used.")
    ap.add_argument("--structure-types", action="store_true",
                    help="light/masonry/RC by area (UNSOURCED); default all RC")
    ap.add_argument("--floors", type=float, default=None,
                    help="override storeys for every class")
    ap.add_argument("--n-mc", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gsd-uncertainty", type=float, default=0.033,
                    help="+/- fraction on GSD for Monte Carlo (use your measured spread)")
    ap.add_argument("--tiles-csv", default=None,
                    help="columns: image,minlon,minlat,maxlon,maxlat (image = pre file name)")
    ap.add_argument("--save-debug", action="store_true")
    # building-extraction parameters, in metres (old values: 20, 5, 20, 30000, 10 px at 0.29 m)
    ap.add_argument("--split-min-dist-m", type=float, default=5.8)
    ap.add_argument("--split-peak-m", type=float, default=1.45)
    ap.add_argument("--min-building-m2", type=float, default=1.7)
    ap.add_argument("--resplit-area-m2", type=float, default=2520.0)
    ap.add_argument("--resplit-dist-m", type=float, default=2.9)
    return ap.parse_args(argv)


def main(argv=None):
    args = get_args(argv)
    t_start = time.time()
    rng = np.random.default_rng(args.seed)
    P = apply_gf_mode(default_params(), args.gf_mode)
    P["gsd_unc"] = args.gsd_uncertainty
    if args.floors is not None:
        P["floors"] = {c: args.floors for c in CLASSES}

    scale = (args.gsd / args.target_gsd) if args.target_gsd else 1.0
    gsd_work = args.target_gsd if args.target_gsd else args.gsd
    if args.legacy_resize:
        log("WARNING: --legacy-resize squeezes each screenshot to %d x %d px; the "
            "model then sees a coarser scale than --gsd says." % (args.tile, args.tile))
        scale, gsd_work = 1.0, args.gsd

    pre_paths = sorted(glob.glob(os.path.join(args.image_folder, "*pre*.png")))
    if not pre_paths:
        sys.exit("No *pre*.png images in " + args.image_folder)
    tiles = load_tiles_csv(args.tiles_csv)
    n_over = tiles_overlap_warning(tiles)
    if tiles is None:
        log("NOTE: no --tiles-csv, so tiles are not georeferenced. Confirm that "
            "tiles do not overlap, otherwise buildings are counted twice.")
    elif n_over:
        log("WARNING: %d tile pairs overlap; buildings in the overlap are double counted." % n_over)

    log("Loading models...")
    models = load_models(args)
    log("Device: %s | gsd %.4g m/px | working %.4g m/px | scale x%.3f"
        % (models.device, args.gsd, gsd_work, scale))

    os.makedirs(args.out_dir, exist_ok=True)
    parts, t_inf = [], 0.0
    for pre_path in pre_paths:
        post_path = pre_path.replace("_pre_", "_post_")
        if not os.path.exists(post_path):
            log("Missing post image: " + post_path)
            continue
        pre = cv2.imread(pre_path)
        post = cv2.imread(post_path)
        if pre is None or post is None:
            log("Cannot read pair: " + pre_path)
            continue
        if pre.shape != post.shape:
            log("WARNING: pre/post sizes differ for %s; post resized to pre." % os.path.basename(pre_path))
            post = cv2.resize(post, (pre.shape[1], pre.shape[0]))
        name = os.path.basename(pre_path)
        B_dims[name] = (pre.shape[1], pre.shape[0])
        t0 = time.time()
        pre_s, post_s = resample(pre, scale), resample(post, scale)
        loc, cum = predict(models, pre_s, post_s, args.tile, args.legacy_resize)
        t_inf += time.time() - t0
        det, labels = extract_buildings(loc, cum, args, gsd_work)
        if det is None:
            log("%s: no buildings" % name)
            continue
        n = len(det["area_m2"])
        det["tile"] = np.array([name] * n)
        det["cx_orig"] = det["cx"] / scale
        det["cy_orig"] = det["cy"] / scale
        parts.append(det)
        log("%s: %d buildings" % (name, n))
        if args.save_debug:
            cols = np.random.default_rng(0).integers(40, 255, (int(labels.max()) + 1, 3)).astype(np.uint8)
            cols[0] = 0
            cv2.imwrite(os.path.join(args.out_dir, os.path.splitext(name)[0] + "_instances.png"),
                        cols[labels])
    if not parts:
        sys.exit("No buildings detected in any tile.")

    B = build_building_set(parts, args, tiles)
    if args.temperature != 1.0:
        B["probs"] = temperature_scale(B["probs"], args.temperature)
        log("Damage probabilities rescaled with temperature T = %.3f (fitted on xBD)" % args.temperature)
    log("Buildings: %d (%d touch a tile edge)" % (len(B["area_m2"]), int(B["touches_border"].sum())))

    t0 = time.time()
    est = point_estimate(B, P, args.damage_mode)
    mc_out, mc_rec = monte_carlo(B, P, args.n_mc, rng)
    mc = mc_summary(mc_out)
    sens = run_sensitivity(B, P, args.damage_mode)
    t_mc = time.time() - t0

    run_info = {"version": VERSION, "args": vars(args), "seed": args.seed,
                "device": str(models.device), "python": platform.python_version(),
                "numpy": np.__version__, "opencv": cv2.__version__,
                "runtime_s": {"inference": t_inf, "estimate_mc_sensitivity": t_mc,
                              "total": time.time() - t_start},
                "n_tiles": len(parts), "working_gsd_m": gsd_work, "scale_factor": scale}
    try:
        run_info["gpu"] = models.torch.cuda.get_device_name(0) if models.torch.cuda.is_available() else None
    except Exception:
        pass

    s = write_outputs(B, P, args, est, mc, mc_rec, sens, run_info, args.out_dir)
    report(s, mc, sens, args)


def report(s, mc, sens, args):
    log("\n" + "=" * 70)
    log("RESULT  (damage mode: %s)" % args.damage_mode)
    log("=" * 70)
    for k, lab in (("generated", "Generated debris"), ("recovered", "Recoverable material"),
                   ("landfill", "Landfill")):
        v = mc[k]
        log("%-22s point %10.0f t | MC median %10.0f t | 90%% interval %.0f - %.0f t"
            % (lab, s[k + "_t_point"], v["median"] / 1000, v["p05"] / 1000, v["p95"] / 1000))
    u = mc["unep"]
    log("UNEP-style (1 t/m2 of every damaged building): point %.0f t | MC median %.0f t"
        % (s["unep_style_debris_t_point"], u["median"]))
    log("Interval covers the sampled parameters only; see assumptions.txt (A9).")
    log("\nLargest sources of uncertainty (recoverable mass, +/-20%):")
    for _, r in sens.head(5).iterrows():
        log("  %-52s range %.1f%%" % (r["scenario"], r["rec_range_pct"]))
    log("\nOutputs in: " + args.out_dir)


if __name__ == "__main__":
    main()

