
from pathlib import Path
from collections import Counter
import csv
import re
import shutil
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw
from shapely.geometry import Polygon, box, MultiPolygon, GeometryCollection


# ============================================================
# CONFIGURATION
# ============================================================

SOURCE_DIR = Path("Datasets/CODD")
OUTPUT_DIR = Path("Datasets/CODD_YOLO_CLEAN")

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

CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

# Exclude an entire image if any object in it has no polygon.
# This avoids treating an unannotated visible object as background.
EXCLUDE_IMAGE_IF_ANY_POLYGON_MISSING = True

# Generate visual previews for images containing clipped polygons.
GENERATE_PREVIEWS = True

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]


# ============================================================
# XML HELPERS
# ============================================================

def find_image(xml_root, xml_path):
    """Find the corresponding image using XML filename or XML stem."""

    filename_element = xml_root.find("filename")

    if filename_element is not None and filename_element.text:
        filename = Path(filename_element.text.strip()).name
        candidate = xml_path.parent / filename

        if candidate.exists():
            return candidate

    for extension in IMAGE_EXTENSIONS:
        candidate = xml_path.with_suffix(extension)
        if candidate.exists():
            return candidate

    # Case-insensitive fallback
    matches = [
        p for p in xml_path.parent.iterdir()
        if p.is_file()
        and p.stem.lower() == xml_path.stem.lower()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if len(matches) == 1:
        return matches[0]

    return None


def read_polygon(object_element):
    """
    Read x1,y1,x2,y2,... coordinates from a CODD polygon element.
    Returns a list of (x, y) points, or None if unavailable/invalid.
    """

    polygon_element = object_element.find("polygon")

    if polygon_element is None:
        return None

    x_values = {}
    y_values = {}

    for child in polygon_element:
        tag = child.tag.lower().strip()
        value = child.text

        if value is None:
            continue

        match_x = re.fullmatch(r"x(\d+)", tag)
        match_y = re.fullmatch(r"y(\d+)", tag)

        try:
            if match_x:
                x_values[int(match_x.group(1))] = float(value)
            elif match_y:
                y_values[int(match_y.group(1))] = float(value)
        except ValueError:
            return None

    common_indices = sorted(set(x_values) & set(y_values))

    if len(common_indices) < 3:
        return None

    points = [
        (x_values[i], y_values[i])
        for i in common_indices
    ]

    # Remove consecutive duplicate points
    cleaned = []
    for point in points:
        if not cleaned or point != cleaned[-1]:
            cleaned.append(point)

    if len(set(cleaned)) < 3:
        return None

    return cleaned


def get_polygon_parts(geometry):
    """Extract all Polygon components from a Shapely geometry."""

    if geometry.is_empty:
        return []

    if isinstance(geometry, Polygon):
        return [geometry]

    if isinstance(geometry, (MultiPolygon, GeometryCollection)):
        parts = []
        for item in geometry.geoms:
            parts.extend(get_polygon_parts(item))
        return parts

    return []


# ============================================================
# POLYGON CLEANING
# ============================================================

def clean_polygon(points, width, height):
    """
    Geometrically intersect the source polygon with the image rectangle.

    Returns:
        polygon_parts: valid visible polygon components
        outside_count: number of original vertices outside the image
        was_repaired: whether an invalid source polygon was repaired
        was_clipped: whether the polygon extended outside the image
    """

    outside_count = sum(
        1 for x, y in points
        if x < 0 or y < 0 or x > width - 1 or y > height - 1
    )

    was_clipped = outside_count > 0
    was_repaired = False

    try:
        geometry = Polygon(points)

        if not geometry.is_valid:
            geometry = geometry.buffer(0)
            was_repaired = True

        if geometry.is_empty:
            return [], outside_count, was_repaired, was_clipped

        image_rectangle = box(0, 0, width - 1, height - 1)
        clipped_geometry = geometry.intersection(image_rectangle)

        parts = get_polygon_parts(clipped_geometry)

        # Remove degenerate or extremely small components.
        valid_parts = []

        for part in parts:
            if part.is_empty or part.area <= 0.5:
                continue

            coords = list(part.exterior.coords)[:-1]

            if len(coords) < 3:
                continue

            if len(set(coords)) < 3:
                continue

            valid_parts.append(part)

        return valid_parts, outside_count, was_repaired, was_clipped

    except Exception:
        return [], outside_count, was_repaired, was_clipped


def polygon_to_yolo(part, width, height):
    """Convert a Shapely polygon exterior to normalized YOLO coordinates."""

    coordinates = list(part.exterior.coords)[:-1]

    values = []

    for x, y in coordinates:
        x_norm = min(max(x / width, 0.0), 1.0)
        y_norm = min(max(y / height, 0.0), 1.0)

        values.extend([x_norm, y_norm])

    return " ".join(f"{value:.6f}" for value in values)


# ============================================================
# MAIN CONVERSION
# ============================================================

def main():

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Original dataset folder not found: {SOURCE_DIR.resolve()}"
        )

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"\nOutput folder already exists:\n{OUTPUT_DIR.resolve()}\n"
            "Rename or remove this output folder before running again. "
            "The script will not overwrite an existing cleaned dataset."
        )

    OUTPUT_DIR.mkdir(parents=True)

    report_rows = []
    split_counts = {}
    class_counts = Counter()

    for original_split, yolo_split in SPLITS.items():

        source_split_dir = SOURCE_DIR / original_split

        if not source_split_dir.exists():
            raise FileNotFoundError(
                f"Missing split directory: {source_split_dir}"
            )

        image_output_dir = OUTPUT_DIR / "images" / yolo_split
        label_output_dir = OUTPUT_DIR / "labels" / yolo_split

        image_output_dir.mkdir(parents=True)
        label_output_dir.mkdir(parents=True)

        xml_files = sorted(source_split_dir.glob("*.xml"))

        if not xml_files:
            raise RuntimeError(
                f"No XML files found in {source_split_dir}"
            )

        print(f"\nProcessing {original_split}: {len(xml_files)} XML files")

        processed_images = 0
        excluded_images = 0
        clipped_objects = 0
        missing_polygon_images = 0
        output_instances = 0

        used_output_names = set()

        for xml_path in xml_files:

            try:
                tree = ET.parse(xml_path)
                root = tree.getroot()
            except Exception as error:
                report_rows.append({
                    "split": original_split,
                    "xml_file": xml_path.name,
                    "image_file": "",
                    "object_index": "",
                    "issue": "xml_parse_error",
                    "details": str(error),
                })
                excluded_images += 1
                continue

            image_path = find_image(root, xml_path)

            if image_path is None:
                report_rows.append({
                    "split": original_split,
                    "xml_file": xml_path.name,
                    "image_file": "",
                    "object_index": "",
                    "issue": "missing_image",
                    "details": "Could not find corresponding image",
                })
                excluded_images += 1
                continue

            output_name = image_path.name

            if output_name.lower() in used_output_names:
                raise RuntimeError(
                    f"Duplicate image filename in {original_split}: "
                    f"{output_name}"
                )

            used_output_names.add(output_name.lower())

            try:
                with Image.open(image_path) as image:
                    width, height = image.size
            except Exception as error:
                report_rows.append({
                    "split": original_split,
                    "xml_file": xml_path.name,
                    "image_file": image_path.name,
                    "object_index": "",
                    "issue": "image_read_error",
                    "details": str(error),
                })
                excluded_images += 1
                continue

            # Check XML dimensions, if provided.
            size_element = root.find("size")

            if size_element is not None:
                xml_width = size_element.findtext("width")
                xml_height = size_element.findtext("height")

                try:
                    if (
                        xml_width is not None
                        and xml_height is not None
                        and (
                            int(float(xml_width)) != width
                            or int(float(xml_height)) != height
                        )
                    ):
                        report_rows.append({
                            "split": original_split,
                            "xml_file": xml_path.name,
                            "image_file": image_path.name,
                            "object_index": "",
                            "issue": "dimension_mismatch",
                            "details": (
                                f"XML={xml_width}x{xml_height}; "
                                f"image={width}x{height}"
                            ),
                        })
                        excluded_images += 1
                        continue
                except ValueError:
                    report_rows.append({
                        "split": original_split,
                        "xml_file": xml_path.name,
                        "image_file": image_path.name,
                        "object_index": "",
                        "issue": "invalid_xml_dimensions",
                        "details": "Could not parse XML width/height",
                    })
                    excluded_images += 1
                    continue

            objects = root.findall("object")

            # First pass: detect missing polygons.
            missing_objects = []

            for object_index, obj in enumerate(objects, start=1):
                class_name = (obj.findtext("name") or "").strip()

                if class_name not in CLASS_TO_ID:
                    continue

                points = read_polygon(obj)

                if points is None:
                    missing_objects.append((object_index, class_name))

            if (
                missing_objects
                and EXCLUDE_IMAGE_IF_ANY_POLYGON_MISSING
            ):
                for object_index, class_name in missing_objects:
                    report_rows.append({
                        "split": original_split,
                        "xml_file": xml_path.name,
                        "image_file": image_path.name,
                        "object_index": object_index,
                        "issue": "missing_polygon_image_excluded",
                        "details": class_name,
                    })

                missing_polygon_images += 1
                excluded_images += 1
                continue

            label_lines = []
            preview_polygons = []
            image_has_clipping = False

            for object_index, obj in enumerate(objects, start=1):

                class_name = (obj.findtext("name") or "").strip()

                if class_name not in CLASS_TO_ID:
                    report_rows.append({
                        "split": original_split,
                        "xml_file": xml_path.name,
                        "image_file": image_path.name,
                        "object_index": object_index,
                        "issue": "unknown_class",
                        "details": class_name,
                    })
                    continue

                points = read_polygon(obj)

                if points is None:
                    # This branch applies only if whole-image exclusion
                    # has been disabled.
                    report_rows.append({
                        "split": original_split,
                        "xml_file": xml_path.name,
                        "image_file": image_path.name,
                        "object_index": object_index,
                        "issue": "missing_polygon_object_skipped",
                        "details": class_name,
                    })
                    continue

                parts, outside_count, repaired, clipped = clean_polygon(
                    points, width, height
                )

                if outside_count > 0:
                    clipped_objects += 1
                    image_has_clipping = True

                    report_rows.append({
                        "split": original_split,
                        "xml_file": xml_path.name,
                        "image_file": image_path.name,
                        "object_index": object_index,
                        "issue": "polygon_geometrically_clipped",
                        "details": (
                            f"class={class_name}; "
                            f"outside_vertices={outside_count}; "
                            f"visible_components={len(parts)}"
                        ),
                    })

                if repaired:
                    report_rows.append({
                        "split": original_split,
                        "xml_file": xml_path.name,
                        "image_file": image_path.name,
                        "object_index": object_index,
                        "issue": "invalid_polygon_repaired",
                        "details": class_name,
                    })

                if not parts:
                    report_rows.append({
                        "split": original_split,
                        "xml_file": xml_path.name,
                        "image_file": image_path.name,
                        "object_index": object_index,
                        "issue": "empty_or_invalid_after_clipping",
                        "details": class_name,
                    })
                    continue

                class_id = CLASS_TO_ID[class_name]

                for part in parts:
                    polygon_text = polygon_to_yolo(
                        part, width, height
                    )

                    label_lines.append(
                        f"{class_id} {polygon_text}"
                    )

                    preview_polygons.append(
                        (class_name, list(part.exterior.coords)[:-1])
                    )

                    class_counts[class_name] += 1
                    output_instances += 1

            # Do not keep an image with no valid segmentation annotations.
            if not label_lines:
                report_rows.append({
                    "split": original_split,
                    "xml_file": xml_path.name,
                    "image_file": image_path.name,
                    "object_index": "",
                    "issue": "image_has_no_valid_polygons",
                    "details": "Image excluded",
                })
                excluded_images += 1
                continue

            destination_image = image_output_dir / output_name
            destination_label = (
                label_output_dir / f"{image_path.stem}.txt"
            )

            shutil.copy2(image_path, destination_image)

            destination_label.write_text(
                "\n".join(label_lines) + "\n",
                encoding="utf-8"
            )

            processed_images += 1

            # Save visual inspection images for clipped polygons.
            if GENERATE_PREVIEWS and image_has_clipping:

                preview_dir = OUTPUT_DIR / "inspection" / yolo_split
                preview_dir.mkdir(parents=True, exist_ok=True)

                with Image.open(image_path) as source_image:
                    preview = source_image.convert("RGB")

                draw = ImageDraw.Draw(preview)

                for class_name, coordinates in preview_polygons:
                    pixel_points = [
                        (int(round(x)), int(round(y)))
                        for x, y in coordinates
                    ]

                    if len(pixel_points) >= 3:
                        draw.line(
                            pixel_points + [pixel_points[0]],
                            fill=(255, 0, 0),
                            width=3
                        )

                        draw.text(
                            pixel_points[0],
                            class_name,
                            fill=(255, 255, 0)
                        )

                preview.save(
                    preview_dir / f"{image_path.stem}_clipped_preview.jpg",
                    quality=90
                )

        split_counts[yolo_split] = {
            "xml_files": len(xml_files),
            "converted_images": processed_images,
            "excluded_images": excluded_images,
            "clipped_objects": clipped_objects,
            "missing_polygon_images": missing_polygon_images,
        }

        print(f"Converted images: {processed_images}")
        print(f"Excluded images: {excluded_images}")
        print(f"Objects geometrically clipped: {clipped_objects}")
        print(f"Images excluded for missing polygons: {missing_polygon_images}")

    # ========================================================
    # SAVE REPORT
    # ========================================================

    report_path = OUTPUT_DIR / "cleaning_report.csv"

    fieldnames = [
        "split",
        "xml_file",
        "image_file",
        "object_index",
        "issue",
        "details",
    ]

    with report_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(report_rows)

    # ========================================================
    # SAVE YOLO DATA YAML
    # ========================================================

    yaml_path = OUTPUT_DIR / "data.yaml"

    yaml_lines = [
        f"path: {OUTPUT_DIR.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
    ]

    for class_id, class_name in enumerate(CLASS_NAMES):
        yaml_lines.append(f"  {class_id}: {class_name}")

    yaml_path.write_text(
        "\n".join(yaml_lines) + "\n",
        encoding="utf-8"
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 55)
    print("CODD CLEANING AND YOLO CONVERSION COMPLETED")
    print("=" * 55)

    for split_name, counts in split_counts.items():
        print(f"\n{split_name.upper()}")
        for key, value in counts.items():
            print(f"  {key}: {value}")

    print("\nCONVERTED INSTANCE COUNTS")
    for class_name in CLASS_NAMES:
        print(f"  {class_name}: {class_counts[class_name]}")

    print(f"\nTotal converted instances: {output_instances}")
    print(f"Total report entries: {len(report_rows)}")
    print(f"\nDataset location: {OUTPUT_DIR.resolve()}")
    print(f"YOLO YAML: {yaml_path.resolve()}")
    print(f"Cleaning report: {report_path.resolve()}")

    if GENERATE_PREVIEWS:
        print(
            f"Inspection previews: "
            f"{(OUTPUT_DIR / 'inspection').resolve()}"
        )


if __name__ == "__main__":
    main()


