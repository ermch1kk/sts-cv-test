import argparse
import json
import random
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont

from .utils import digest, manifest
from .validate_labels import IMAGE_TYPES, check_image, index_files, parse_labels, read_classes

SPLITS = ("train", "val", "test")
RATIOS = (0.70, 0.15, 0.15)
PALETTE = ("#ffe500", "#59ff60", "#ffae18", "#18eaff", "#ff504a", "#ff88a0",
           "#ff65e5", "#8da9ff", "#ffffff", "#d489ff", "#25dfc4")


@dataclass(frozen=True)
class Sample:
    image: Path
    scene: str
    boxes: tuple


def split_samples(samples, seed):
    samples = sorted(samples, key=lambda item: item.image.name)
    groups = {}
    for sample in samples:
        groups.setdefault(sample.scene, []).append(sample)
    if len(groups) < len(SPLITS):
        raise ValueError("at least three independent scenes are required")
    presence = {scene: set(box.class_id for sample in group for box in sample.boxes)
                for scene, group in groups.items()}
    classes = set().union(*presence.values())
    portable_classes = {class_id for class_id in classes
                        if sum(class_id in values for values in presence.values()) >= 3}
    rng = random.Random(seed)
    order = sorted(groups)
    best = None
    target = [ratio * len(samples) for ratio in RATIOS]
    for _ in range(1024):
        rng.shuffle(order)
        split = [[], [], []]
        split_classes = [set(), set(), set()]
        for scene in order:
            slot = max(range(len(SPLITS)), key=lambda i: (target[i] - len(split[i])) / target[i])
            split[slot].extend(groups[scene])
            split_classes[slot].update(presence[scene])
        if any(not items for items in split) or split_classes[0] != classes:
            continue
        size_error = sum(abs(len(items) - wanted) for items, wanted in zip(split, target))
        coverage_error = sum(len(portable_classes - present) for present in split_classes[1:])
        score = size_error + 0.65 * coverage_error
        if best is None or score < best[0]:
            best = score, split
    if best is None:
        raise ValueError("could not split scenes while covering all classes in train")
    return dict(zip(SPLITS, best[1]))


def review_input(root, review_path, names):
    review = json.loads(review_path.read_text(encoding="utf-8"))
    images = index_files(root / "images", IMAGE_TYPES)
    raw = index_files(root / "labels", {".txt"})
    overrides = index_files(review_path.parent / "labels", {".txt"})
    if set(review) != {path.name for path in images.values()}:
        raise ValueError("review index must cover all input images exactly")
    if overrides.keys() - images.keys():
        raise ValueError("corrected labels include an unknown image")

    samples, issues = [], []
    missing = 0
    for stem, path in images.items():
        error = check_image(path)
        if error:
            issues.append((path.name, error))
            continue
        before = raw.get(stem)
        if before is None:
            missing += 1
            issues.append((path.name, "missing original annotation"))
        else:
            _, errors = parse_labels(before.read_text(encoding="utf-8-sig"), len(names))
            issues.extend((before.name, error) for error in errors)
        selected = overrides.get(stem, before)
        scene = review[path.name]["scene"]
        if selected is None or not isinstance(scene, str) or not scene:
            raise ValueError(f"{path.name}: no reviewed label or scene")
        boxes, errors = parse_labels(selected.read_text(encoding="utf-8-sig"), len(names))
        if errors:
            raise ValueError(f"{selected}: {'; '.join(errors)}")
        samples.append(Sample(path, scene, tuple(boxes)))
    issues.extend((raw[stem].name, "orphan label") for stem in sorted(raw.keys() - images.keys()))
    if len(samples) != len(images):
        failed = [name for name, issue in issues if issue.startswith("unreadable image")]
        raise ValueError(f"replace or explicitly review unreadable images: {failed}")
    if len({digest(sample.image) for sample in samples}) != len(samples):
        raise ValueError("exact duplicate images must be resolved before splitting")
    return samples, issues, missing, len(overrides)


def draw_sample(sample, names, target):
    with Image.open(sample.image) as source:
        image = source.convert("RGB")
    image.thumbnail((1440, 900))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for box in sample.boxes:
        x1, y1, x2, y2 = box.edges
        left, top = max(0, x1 * image.width), max(0, y1 * image.height)
        right, bottom = min(image.width - 1, x2 * image.width), min(image.height - 1, y2 * image.height)
        color = PALETTE[box.class_id % len(PALETTE)]
        draw.rectangle((left, top, right, bottom), outline=color, width=2)
        text = names[box.class_id]
        if right - left < 10 or bottom - top < 10:
            continue
        text_top = max(0, top - 12)
        draw.rectangle((left, text_top, left + draw.textlength(text, font=font) + 4, text_top + 11),
                       fill=color)
        draw.text((left + 2, text_top - 1), text, fill="black", font=font)
    image.save(target, quality=90)


def write_dataset(output, visuals, splits, names):
    mapping = {}
    for split, samples in splits.items():
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)
        (visuals / split).mkdir(parents=True)
        for sample in sorted(samples, key=lambda item: item.image.name):
            # ASCII names keep Ultralytics and OpenCV file handling portable.
            stem = digest(sample.image)[:16]
            name = stem + sample.image.suffix.lower()
            target = output / "images" / split / name
            if target.exists():
                raise ValueError(f"output filename collision: {name}")
            shutil.copyfile(sample.image, target)
            label = output / "labels" / split / (stem + ".txt")
            label.write_text("".join(box.to_yolo() + "\n" for box in sample.boxes),
                             encoding="utf-8", newline="\n")
            _, errors = parse_labels(label.read_text(encoding="utf-8"), len(names))
            if errors:
                raise ValueError(f"{label}: {'; '.join(errors)}")
            mapping[f"images/{split}/{name}"] = {"source": sample.image.name, "scene": sample.scene}
            draw_sample(sample, names, visuals / split / (stem + ".jpg"))
    data = {**{split: f"images/{split}" for split in SPLITS}, "names": names}
    (output / "dataset.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8", newline="\n")
    (output / "split.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8", newline="\n")


def write_report(path, names, splits, issues, missing, overrides, seed):
    counts = {split: Counter(box.class_id for sample in samples for box in sample.boxes)
              for split, samples in splits.items()}
    total_images = sum(map(len, splits.values()))
    rows = [
        "# Отчёт по мини-выборке", "",
        f"Проверено {total_images} изображений. Битых файлов и побайтовых дублей нет.",
        f"Исходных файлов разметки без пары: {sum(issue == 'orphan label' for _, issue in issues)}.",
        f"Файлов разметки не было у {missing} кадров. В проверенной копии заменено или добавлено "
        f"{overrides} файлов. Пустых кадров после ревизии: "
        f"{sum(not sample.boxes for samples in splits.values() for sample in samples)}.", "",
        f"Разбиение по сценам с seed {seed}, целевые доли 70/15/15.",
        "Кадры одного ракурса хранятся в одном сплите. Train покрывает все наблюдаемые классы.",
        "Редкие классы могут отсутствовать в val или test. При таком объёме метрики нестабильны.", "",
        "| Сплит | Изображения | Сцены | Боксы |", "|---|---:|---:|---:|",
    ]
    for split, samples in splits.items():
        rows.append(f"| {split} | {len(samples)} | {len({sample.scene for sample in samples})} "
                    f"| {sum(counts[split].values())} |")
    rows += ["", "| ID | Класс | Train | Val | Test | Всего |", "|---:|---|---:|---:|---:|---:|"]
    for class_id, name in enumerate(names):
        values = [counts[split][class_id] for split in SPLITS]
        rows.append(f"| {class_id} | {name} | " + " | ".join(map(str, [*values, sum(values)])) + " |")
    rows += ["", "## Находки автоматической проверки исходников", ""]
    rows.extend(f"- `{name}` — {issue}." for name, issue in issues)
    rows += ["", "Решения по кадрам и правила классов описаны в [журнале ревизии](../annotations/README.md).",
             "Соответствие выходных имён исходникам находится в `data/processed/split.json`.",
             "Визуализации всех кадров находятся в `reports/samples/`.",
             "В `manifest.sha256` перечислены изображения, разметка, конфиг и карта разбиения относительно корня набора."]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description="Build the reviewed YOLO dataset and QA artifacts.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review", type=Path, default=Path("annotations/review.json"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    source, output, reports = (path.resolve() for path in (args.input, args.output, args.reports))
    if output.is_relative_to(source) or source.is_relative_to(output) or reports.is_relative_to(source):
        parser.error("output and reports must be separate from the input")
    if reports == output or reports.is_relative_to(output):
        parser.error("reports must be outside the dataset output")
    names = read_classes(source / "classes.txt")
    samples, issues, missing, overrides = review_input(source, args.review, names)
    splits = split_samples(samples, args.seed)
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output.parent) as temporary:
        stage = Path(temporary)
        dataset, visuals = stage / "dataset", stage / "samples"
        write_dataset(dataset, visuals, splits, names)
        write_report(stage / "dataset_report.md", names, splits, issues, missing, overrides, args.seed)
        (stage / "manifest.sha256").write_text(manifest(dataset), encoding="utf-8", newline="\n")
        (reports / "samples").mkdir(exist_ok=True)
        for split in SPLITS:
            shutil.rmtree(reports / "samples" / split, ignore_errors=True)
        for directory in ("images", "labels"):
            shutil.rmtree(output / directory, ignore_errors=True)
            shutil.move(dataset / directory, output / directory)
        for name in ("dataset.yaml", "split.json"):
            (dataset / name).replace(output / name)
        for split in SPLITS:
            shutil.move(visuals / split, reports / "samples" / split)
        for name in ("dataset_report.md", "manifest.sha256"):
            (stage / name).replace(reports / name)
    print(f"Prepared {len(samples)} images: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))


if __name__ == "__main__":
    main()
