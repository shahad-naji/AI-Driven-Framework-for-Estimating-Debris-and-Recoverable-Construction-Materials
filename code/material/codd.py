
from pathlib import Path
import xml.etree.ElementTree as ET
import shutil
import csv
import re
from collections import Counter
from PIL import Image


# ============================================================
# 1. CONFIGURATION
# ============================================================

SOURCE_DIR = Path("Datasets/CODD")
OUTPUT_DIR = Path("Datasets/CODD_YOLO")

SPLITS = {
    "training": "train",
    "validation": "val",
    "testing": "test",
}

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

CLASS_TO_ID = {
    name: index for index, name in enumerate(CLASS_NAMES)
}

# Maximum accepted distance outside image boundary.
# Points within this distance are clipped.
MAX_OUTSIDE_PX = 10

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]


# ============================================================
# 2. XML HELPERS
# ============================================================

def get_text(element, tag, default=None):

    if element is None:
        return default

    node = element.find(tag)

    if node is None or node.text is None:
        return default

    return node.text.strip()


def read_polygon(obj):

    polygon = obj.find("polygon")

    if polygon is None:
        return []

    coords = {}

    for node in polygon:

        match = re.fullmatch(
            r"([xy])(\d+)",
            node.tag.lower()
        )

        if match and node.text:

            axis = match.group(1)
            index = int(match.group(2))

            try:
                coords.setdefault(index, {})[axis] = float(
                    node.text
                )
            except ValueError:
                continue

    points = []

    for index in sorted(coords):

        point = coords[index]

        if "x" in point and "y" in point:
            points.append((point["x"], point["y"]))

    return points


def find_image(xml_path, filename):

    if filename:

        candidate = xml_path.parent / Path(filename).name

        if candidate.exists():
            return candidate

    for extension in IMAGE_EXTENSIONS:

        candidate = xml_path.with_suffix(extension)

        if candidate.exists():
            return candidate

    return None


# ============================================================
# 3. POLYGON VALIDATION AND NORMALIZATION
# ============================================================

def process_polygon(points, width, height):

    if len(points) < 3:
        return None, "too_few_points", 0

    outside_count = 0
    max_overrun = 0

    for x, y in points:

        overrun = max(
            0,
            -x,
            -y,
            x - (width - 1),
            y - (height - 1)
        )

        if overrun > 0:

            outside_count += 1
            max_overrun = max(max_overrun, overrun)

    # Reject polygons with coordinates too far outside.
    if max_overrun > MAX_OUTSIDE_PX:

        return None, "too_far_outside", outside_count

    # Clip small boundary violations.
    clipped = []

    for x, y in points:

        x = min(max(x, 0), width - 1)
        y = min(max(y, 0), height - 1)

        clipped.append((x, y))

    # Remove consecutive duplicate points.
    cleaned = []

    for point in clipped:

        if not cleaned or point != cleaned[-1]:
            cleaned.append(point)

    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()

    if len(set(cleaned)) < 3:
        return None, "invalid_after_clipping", outside_count

    # Check polygon area.
    area_twice = abs(sum(
        cleaned[i][0] * cleaned[(i + 1) % len(cleaned)][1]
        - cleaned[(i + 1) % len(cleaned)][0] * cleaned[i][1]
        for i in range(len(cleaned))
    ))

    if area_twice < 1:
        return None, "zero_area", outside_count

    # Normalize coordinates for YOLO.
    normalized = []

    for x, y in cleaned:

        normalized.extend([
            min(max(x / width, 0.0), 1.0),
            min(max(y / height, 0.0), 1.0)
        ])

    return normalized, "valid", outside_count


# ============================================================
# 4. MAIN CONVERSION
# ============================================================

def main():

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {SOURCE_DIR.resolve()}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_rows = []
    total_counts = Counter()
    split_counts = {}

    for original_split, yolo_split in SPLITS.items():

        source_split = SOURCE_DIR / original_split

        image_output = OUTPUT_DIR / "images" / yolo_split
        label_output = OUTPUT_DIR / "labels" / yolo_split

        image_output.mkdir(parents=True, exist_ok=True)
        label_output.mkdir(parents=True, exist_ok=True)

        if not source_split.exists():
            raise FileNotFoundError(
                f"Missing split folder: {source_split}"
            )

        split_counter = Counter()

        xml_files = sorted(source_split.rglob("*.xml"))

        print(
            f"\nProcessing {original_split}: "
            f"{len(xml_files)} XML files"
        )

        for xml_path in xml_files:

            image = None
            image_name = ""

            try:

                root = ET.parse(xml_path).getroot()

                filename = get_text(root, "filename")

                image = find_image(xml_path, filename)

                if image is None:

                    report_rows.append([
                        original_split,
                        xml_path.name,
                        "",
                        "",
                        "missing_image",
                        ""
                    ])

                    continue

                image_name = image.name

                with Image.open(image) as im:
                    width, height = im.size

                size_element = root.find("size")

                xml_width = int(
                    get_text(size_element, "width", width)
                )

                xml_height = int(
                    get_text(size_element, "height", height)
                )

                if (xml_width, xml_height) != (width, height):

                    report_rows.append([
                        original_split,
                        xml_path.name,
                        image_name,
                        "",
                        "image_xml_dimension_mismatch",
                        f"XML={xml_width}x{xml_height}; "
                        f"image={width}x{height}"
                    ])

                    continue

                label_lines = []
                object_count = 0
                valid_count = 0

                for obj_index, obj in enumerate(
                    root.findall("object"), start=1
                ):

                    object_count += 1

                    class_name = get_text(
                        obj, "name", ""
                    ).lower()

                    if class_name not in CLASS_TO_ID:

                        report_rows.append([
                            original_split,
                            xml_path.name,
                            image_name,
                            obj_index,
                            "unknown_class",
                            class_name
                        ])

                        continue

                    points = read_polygon(obj)

                    if not points:

                        report_rows.append([
                            original_split,
                            xml_path.name,
                            image_name,
                            obj_index,
                            "missing_polygon",
                            class_name
                        ])

                        continue

                    normalized, status, outside_count = (
                        process_polygon(
                            points, width, height
                        )
                    )

                    if status != "valid":

                        report_rows.append([
                            original_split,
                            xml_path.name,
                            image_name,
                            obj_index,
                            status,
                            f"class={class_name}; "
                            f"outside_points={outside_count}"
                        ])

                        continue

                    if outside_count > 0:

                        report_rows.append([
                            original_split,
                            xml_path.name,
                            image_name,
                            obj_index,
                            "clipped_coordinates",
                            f"class={class_name}; "
                            f"clipped_points={outside_count}"
                        ])

                    class_id = CLASS_TO_ID[class_name]

                    line = (
                        str(class_id) + " " +
                        " ".join(
                            f"{v:.6f}" for v in normalized
                        )
                    )

                    label_lines.append(line)

                    valid_count += 1
                    split_counter[class_name] += 1
                    total_counts[class_name] += 1

                # Skip images without any valid segmentation object.
                if valid_count == 0:

                    report_rows.append([
                        original_split,
                        xml_path.name,
                        image_name,
                        "",
                        "image_excluded_no_valid_polygons",
                        f"objects={object_count}"
                    ])

                    continue

                # Copy image without modifying original.
                shutil.copy2(
                    image,
                    image_output / image.name
                )

                # Write YOLO segmentation labels.
                label_path = (
                    label_output / f"{image.stem}.txt"
                )

                label_path.write_text(
                    "\n".join(label_lines) + "\n",
                    encoding="utf-8"
                )

            except Exception as error:

                report_rows.append([
                    original_split,
                    xml_path.name,
                    image_name,
                    "",
                    "processing_error",
                    str(error)
                ])

        split_counts[yolo_split] = split_counter

        print(
            f"Valid objects in {original_split}: "
            f"{sum(split_counter.values())}"
        )

    # ========================================================
    # 5. SAVE CONVERSION REPORT
    # ========================================================

    report_path = OUTPUT_DIR / "conversion_report.csv"

    with open(
        report_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "split",
            "xml_file",
            "image_file",
            "object_index",
            "issue",
            "details"
        ])

        writer.writerows(report_rows)

    # ========================================================
    # 6. CREATE DATA YAML
    # ========================================================

    yaml_path = OUTPUT_DIR / "data.yaml"

    yaml_lines = [
        f"path: {OUTPUT_DIR.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:"
    ]

    for class_id, class_name in enumerate(CLASS_NAMES):

        yaml_lines.append(
            f"  {class_id}: {class_name}"
        )

    yaml_path.write_text(
        "\n".join(yaml_lines) + "\n",
        encoding="utf-8"
    )

    # ========================================================
    # 7. PRINT SUMMARY
    # ========================================================

    print("\n========== CONVERSION SUMMARY ==========")

    for split, counts in split_counts.items():

        print(f"\n{split.upper()}")

        for class_name in CLASS_NAMES:

            print(
                f"{class_name}: {counts[class_name]}"
            )

        print(
            "Total:",
            sum(counts.values())
        )

    print(
        "\nTOTAL VALID OBJECTS:",
        sum(total_counts.values())
    )

    print(
        "ISSUE RECORDS:",
        len(report_rows)
    )

    print("REPORT:", report_path.resolve())
    print("YAML:", yaml_path.resolve())
    print("OUTPUT:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()


