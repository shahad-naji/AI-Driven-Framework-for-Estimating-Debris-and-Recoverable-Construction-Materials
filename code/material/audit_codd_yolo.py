
from pathlib import Path
from collections import Counter
import math

ROOT = Path("Datasets/CODD_YOLO_CLEAN")

SPLITS = ["train", "val", "test"]

CLASS_NAMES = [
    "brick",
    "concrete",
    "foam",
    "general_w",
    "gypsum_board",
    "pipes",
    "plastic",
    "stone",
    "tile",
    "wood",
]

class_counts = Counter()
total_instances = 0
total_images = 0
total_label_files = 0
errors = []

for split in SPLITS:
    image_dir = ROOT / "images" / split
    label_dir = ROOT / "labels" / split

    images = {
        p.stem for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in
        {".jpg", ".jpeg", ".png", ".bmp"}
    }

    labels = {
        p.stem for p in label_dir.glob("*.txt")
    }

    missing_labels = images - labels
    missing_images = labels - images

    split_instances = 0
    split_counts = Counter()

    for stem in sorted(labels):
        label_path = label_dir / f"{stem}.txt"

        try:
            lines = label_path.read_text(
                encoding="utf-8"
            ).splitlines()
        except Exception as exc:
            errors.append(f"{split}/{stem}: cannot read label: {exc}")
            continue

        if not lines:
            errors.append(f"{split}/{stem}: empty label file")
            continue

        for line_number, line in enumerate(lines, start=1):
            parts = line.split()

            if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                errors.append(
                    f"{split}/{stem}:{line_number}: invalid "
                    f"segmentation format"
                )
                continue

            try:
                class_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
            except ValueError:
                errors.append(
                    f"{split}/{stem}:{line_number}: non-numeric value"
                )
                continue

            if not 0 <= class_id < len(CLASS_NAMES):
                errors.append(
                    f"{split}/{stem}:{line_number}: invalid class ID"
                )
                continue

            if not all(math.isfinite(x) for x in coords):
                errors.append(
                    f"{split}/{stem}:{line_number}: non-finite coordinate"
                )
                continue

            if not all(0.0 <= x <= 1.0 for x in coords):
                errors.append(
                    f"{split}/{stem}:{line_number}: coordinate outside [0,1]"
                )
                continue

            class_name = CLASS_NAMES[class_id]
            split_counts[class_name] += 1
            class_counts[class_name] += 1

            split_instances += 1
            total_instances += 1

    total_images += len(images)
    total_label_files += len(labels)

    print(f"\n{split.upper()}")
    print(f"Images: {len(images)}")
    print(f"Label files: {len(labels)}")
    print(f"Instances: {split_instances}")
    print(f"Images without labels: {len(missing_labels)}")
    print(f"Labels without images: {len(missing_images)}")

    for class_name in CLASS_NAMES:
        print(f"  {class_name}: {split_counts[class_name]}")

    for stem in sorted(missing_labels):
        errors.append(f"{split}/{stem}: missing label file")

    for stem in sorted(missing_images):
        errors.append(f"{split}/{stem}: label has no matching image")

print("\n" + "=" * 50)
print("OVERALL DATASET AUDIT")
print("=" * 50)

print(f"Total images: {total_images}")
print(f"Total label files: {total_label_files}")
print(f"Total instances: {total_instances}")

print("\nCLASS COUNTS")
for class_name in CLASS_NAMES:
    print(f"{class_name}: {class_counts[class_name]}")

print(f"\nTotal errors: {len(errors)}")

for error in errors[:50]:
    print("ERROR:", error)

if len(errors) > 50:
    print(f"... and {len(errors) - 50} additional errors")

if not errors and total_instances == sum(class_counts.values()):
    print("\nAUDIT PASSED")
else:
    print("\nAUDIT NEEDS ATTENTION")


