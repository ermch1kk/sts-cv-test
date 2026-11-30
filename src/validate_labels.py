import argparse
import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EPSILON = 1e-6


@dataclass(frozen=True)
class Box:
    class_id: int
    x: float
    y: float
    width: float
    height: float

    @property
    def edges(self):
        return (self.x - self.width / 2, self.y - self.height / 2,
                self.x + self.width / 2, self.y + self.height / 2)

    def to_yolo(self):
        values = (self.x, self.y, self.width, self.height)
        return f"{self.class_id} " + " ".join(f"{value:.8f}" for value in values)


def parse_box(row: str, num_classes: int) -> Box:
    values = row.split()
    if len(values) != 5:
        raise ValueError("expected class_id x_center y_center width height")
    try:
        class_id = int(values[0])
        x, y, width, height = map(float, values[1:])
    except ValueError as error:
        raise ValueError("invalid number") from error
    if not 0 <= class_id < num_classes:
        raise ValueError(f"unknown class {class_id}")
    if not all(math.isfinite(value) for value in (x, y, width, height)):
        raise ValueError("non-finite coordinate")
    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
        raise ValueError("coordinate outside normalized range")
    box = Box(class_id, x, y, width, height)
    left, top, right, bottom = box.edges
    if min(left, top) < -EPSILON or max(right, bottom) > 1 + EPSILON:
        raise ValueError("box crosses image boundary")
    return box


def parse_labels(text: str, num_classes: int):
    boxes, errors = [], []
    seen = set()
    for number, row in enumerate(text.splitlines(), 1):
        if not row.strip():
            continue
        try:
            box = parse_box(row, num_classes)
            if box in seen:
                raise ValueError("duplicate box")
            seen.add(box)
            boxes.append(box)
        except ValueError as error:
            errors.append(f"line {number}: {error}")
    return boxes, errors


def read_classes(path: Path):
    names = path.read_text(encoding="utf-8-sig").splitlines()
    names = [name.strip() for name in names]
    if not names or "" in names or len(set(names)) != len(names):
        raise ValueError(f"{path}: names must be nonempty and unique")
    return names


def index_files(directory, suffixes):
    indexed = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in suffixes:
            if path.stem.casefold() in indexed:
                raise ValueError(f"duplicate stem: {path}")
            indexed[path.stem.casefold()] = path
    return indexed


def check_image(path):
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        return f"unreadable image: {error}"
    return None


def main():
    parser = argparse.ArgumentParser(description="Validate paired YOLO images and labels.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    args = parser.parse_args()
    names = read_classes(args.classes)
    images = index_files(args.images, IMAGE_TYPES)
    labels = index_files(args.labels, {".txt"})
    issues = []
    if not images:
        issues.append("no supported images found")
    for stem, path in images.items():
        error = check_image(path)
        if error:
            issues.append(f"{path.name}: {error}")
        if stem not in labels:
            issues.append(f"{path.name}: missing label")
            continue
        _, errors = parse_labels(labels[stem].read_text(encoding="utf-8-sig"), len(names))
        issues.extend(f"{labels[stem].name}: {error}" for error in errors)
    issues.extend(f"{labels[stem].name}: orphan label" for stem in sorted(labels.keys() - images.keys()))
    for issue in issues:
        print(issue)
    print(f"{len(images)} images, {len(labels)} labels, {len(issues)} issues")
    return bool(issues)


if __name__ == "__main__":
    raise SystemExit(main())
