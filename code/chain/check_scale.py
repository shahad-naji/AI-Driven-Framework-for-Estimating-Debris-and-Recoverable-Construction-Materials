#!/usr/bin/env python3
"""
check_scale.py - measure and verify the metres-per-pixel (GSD) of your
Google Earth Pro screenshots, and compare it with xBD.

STEP 1  In Google Earth Pro pick a distance you can verify on the ground
        (a long straight road, a building side, a football pitch). Use
        Tools > Ruler > Line, click both ends, read the length in metres
        (set Tools > Options > Units to metres). Do it on SEVERAL tiles.
STEP 2  Open the saved screenshot of the same place and read the pixel
        coordinates of the same two ends (any image viewer / Paint shows x,y).
STEP 3  Run:
    python check_scale.py --folder <image folder> \
        --measure 152.4:512,40,610,331   # metres : x1,y1,x2,y2 (repeat flag)

It prints metres/pixel for each measurement, the mean and spread (use the
spread as --gsd-uncertainty), and confirms that all screenshots have the
same pixel dimensions. Eye altitude shown by Google Earth is only a rough
cross-check: it depends on the field of view and window size, so DO NOT
convert altitude to GSD by formula; always use the ruler.
"""
import argparse
import glob
import math
import os
import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--measure", action="append", default=[],
                    help="metres:x1,y1,x2,y2  (repeat for several measurements)")
    ap.add_argument("--target-gsd", type=float, default=0.5)
    a = ap.parse_args()

    sizes = {}
    for p in sorted(glob.glob(os.path.join(a.folder, "*.png"))):
        im = cv2.imread(p)
        if im is not None:
            sizes.setdefault((im.shape[1], im.shape[0]), []).append(os.path.basename(p))
    print("Image sizes (W x H): number of files")
    for k, v in sizes.items():
        print("  %d x %d : %d files" % (k[0], k[1], len(v)))
    if len(sizes) > 1:
        print("  WARNING: screenshots have different sizes, so scale is not "
              "the same for all. Re-capture, or measure each size separately.")

    vals = []
    for m in a.measure:
        metres, pts = m.split(":")
        x1, y1, x2, y2 = [float(t) for t in pts.split(",")]
        px = math.hypot(x2 - x1, y2 - y1)
        g = float(metres) / px
        vals.append(g)
        print("  %.1f m over %.1f px -> %.4f m/px" % (float(metres), px, g))
    if vals:
        v = np.array(vals)
        sd = v.std(ddof=1) if len(v) > 1 else float("nan")
        print("\nGSD mean %.4f m/px | sd %.4f | relative spread %.1f%%"
              % (v.mean(), sd, 100 * sd / v.mean() if len(v) > 1 else float("nan")))
        print("Use  --gsd %.4f  --gsd-uncertainty %.3f" % (v.mean(), max(0.02, 2 * sd / v.mean()) if len(v) > 1 else 0.05))
        r = v.mean() / a.target_gsd
        print("\nxBD comparison: xBD targets below 0.8 m GSD (about 0.5 m for "
              "DigitalGlobe). Your images are %.2fx the %.2f m target; to match, "
              "use --target-gsd %.2f (pipeline resamples by x%.3f)."
              % (r, a.target_gsd, a.target_gsd, r))
        print("Open a few xBD training images, check their pixel size (commonly "
              "1024x1024; verify yours) and compare a building's pixel width in "
              "xBD vs your tile.")


if __name__ == "__main__":
    main()

