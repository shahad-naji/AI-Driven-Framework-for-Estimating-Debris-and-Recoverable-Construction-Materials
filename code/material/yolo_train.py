import gc
import torch
from ultralytics import YOLO


def main():

    # Three independent training runs
    seeds =  [2026]

    for seed in seeds:

        print("\n" + "=" * 60)
        print(f"STARTING TRAINING - SEED {seed}")
        print("=" * 60)

        # Load a fresh pretrained YOLOv11-seg model for each run
        model = YOLO("yolo11l-seg.pt")

        model.train(

            # Cleaned CODD dataset
            data="Datasets/CODD_YOLO_CLEAN/data.yaml",

            # Training configuration
            epochs=50,
            patience=10,
            batch=2,
            imgsz=640,

            lr0=0.001,
            optimizer="Adam",
            box=0.5,

            # Geometric augmentation
            degrees=10,
            translate=0.1,
            scale=0.5,
            shear=2.0,
            flipud=0.3,
            fliplr=0.5,
            perspective=0.0005,

            # Color augmentation
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,

            # Advanced augmentation
            mosaic=1.0,
            mixup=0.15,
            copy_paste=0.3,

            # Hardware configuration
            workers=2,
            cache=False,

            # Reproducibility
            seed=seed,
            deterministic=True,

            # Output configuration
            project="runs/seg_train_aug_11l",
            name=f"yolo11l_aug_seed{seed}",
            exist_ok=False,

            # Save results
            plots=True,
            save=True,
            save_period=10,
        )
        del model
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(f"\nTraining completed for seed {seed}")
        print(
            f"Checkpoint directory: "
            f"runs/seg_train_aug_11l/yolo11l_aug_seed{seed}/weights/"
        )

    print("\n" + "=" * 60)
    print("ALL THREE TRAINING RUNS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()


