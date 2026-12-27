
from ultralytics import YOLO
from pathlib import Path
import csv


# ============================================================
# CONFIGURATION
# ============================================================

DATA_YAML = "Datasets/CODD_YOLO_CLEAN/data.yaml"

SEEDS = [42, 123, 2026]

WEIGHTS_ROOT = Path("runs/seg_train_aug4")

OUTPUT_PROJECT = "runs/seg_validation_aug4"

IMG_SIZE = 640
BATCH_SIZE = 1
WORKERS = 2


# ============================================================
# VALIDATION
# ============================================================

def main():

    all_results = []

    for seed in SEEDS:

        print("\n" + "=" * 65)
        print(f"VALIDATING YOLOv8l-seg - SEED {seed}")
        print("=" * 65)

        weights_path = (
            WEIGHTS_ROOT
            / f"yolov8l_aug_seed{seed}"
            / "weights"
            / "best.pt"
        )

        if not weights_path.exists():
            print(f"ERROR: Checkpoint not found: {weights_path}")
            continue

        # Load the best checkpoint for this seed
        model = YOLO(str(weights_path))

        # Evaluate on validation split
        metrics = model.val(

            data=DATA_YAML,
            split="test",

            imgsz=IMG_SIZE,
            batch=BATCH_SIZE,
            workers=WORKERS,

            device=0,

            plots=True,
            verbose=True,

            project=OUTPUT_PROJECT,
            name=f"yolov8l_aug_seed{seed}",
            exist_ok=False,
        )

        # ----------------------------------------------------
        # SEGMENTATION METRICS (PRIMARY)
        # ----------------------------------------------------

        seg = metrics.seg

        seg_map50_95 = seg.map
        seg_map50 = seg.map50
        seg_map75 = seg.map75
        seg_precision = seg.mp
        seg_recall = seg.mr

        # ----------------------------------------------------
        # BOX METRICS (SECONDARY)
        # ----------------------------------------------------

        box = metrics.box

        box_map50_95 = box.map
        box_map50 = box.map50

        print("\nSEGMENTATION RESULTS")
        print(f"Mask Precision: {seg_precision:.4f}")
        print(f"Mask Recall:     {seg_recall:.4f}")
        print(f"Mask mAP50:      {seg_map50:.4f}")
        print(f"Mask mAP50-95:   {seg_map50_95:.4f}")
        print(f"Mask mAP75:      {seg_map75:.4f}")

        print("\nBOUNDING BOX RESULTS")
        print(f"Box mAP50:       {box_map50:.4f}")
        print(f"Box mAP50-95:    {box_map50_95:.4f}")

        all_results.append({
            "seed": seed,
            "mask_precision": seg_precision,
            "mask_recall": seg_recall,
            "mask_mAP50": seg_map50,
            "mask_mAP50_95": seg_map50_95,
            "mask_mAP75": seg_map75,
            "box_mAP50": box_map50,
            "box_mAP50_95": box_map50_95,
        })

    # ========================================================
    # SAVE COMBINED RESULTS
    # ========================================================

    if all_results:

        output_dir = Path(OUTPUT_PROJECT)
        output_dir.mkdir(parents=True, exist_ok=True)

        csv_path = output_dir / "validation_summary.csv"

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=all_results[0].keys()
            )

            writer.writeheader()
            writer.writerows(all_results)

        print("\n" + "=" * 65)
        print("ALL VALIDATION RUNS COMPLETED")
        print("=" * 65)

        print(f"Summary saved to: {csv_path.resolve()}")


if __name__ == "__main__":
    main()


