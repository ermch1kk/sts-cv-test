import argparse
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import yaml
from PIL import Image

from .prepare_dataset import SPLITS
from .utils import digest, load_yaml, manifest
from .validate_labels import IMAGE_TYPES, index_files, parse_labels

REPO = Path(__file__).resolve().parents[1]


def code_version():
    try:
        command = ["git", "-C", str(REPO)]
        revision = subprocess.check_output([*command, "rev-parse", "HEAD"],
                                           stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output([*command, "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    code_hash = sha256()
    for path in sorted((REPO / "src").glob("*.py")):
        code_hash.update(path.name.encode() + b"\0" + bytes.fromhex(digest(path)))
    return {"git_commit": revision, "git_dirty": dirty, "src_sha256": code_hash.hexdigest()}


def load_config(path, device):
    config = load_yaml(path)
    model = config.get("model")
    train = config.get("train")
    predictions = config.get("predictions")
    if not isinstance(model, str) or not model or not isinstance(train, dict):
        raise ValueError("config requires a model and a train mapping")
    if not isinstance(predictions, dict):
        raise ValueError("config requires a predictions mapping")
    if device is not None:
        train["device"] = device
    for key in ("epochs", "imgsz", "batch"):
        if type(train.get(key)) is not int or train[key] < 1:
            raise ValueError(f"train.{key} must be a positive integer")
    if "device" not in train or type(train.get("seed")) is not int:
        raise ValueError("config requires train.device and an integer train.seed")
    if type(predictions.get("count")) is not int or predictions["count"] < 1:
        raise ValueError("predictions.count must be a positive integer")
    if type(predictions.get("max_detections")) is not int or predictions["max_detections"] < 1:
        raise ValueError("predictions.max_detections must be a positive integer")
    confidence = predictions.get("confidence")
    if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
        raise ValueError("predictions.confidence must be between 0 and 1")
    reserved = {"data", "project", "name", "exist_ok", "save", "val"}
    if collision := sorted(reserved & train.keys()):
        raise ValueError(f"run-managed train keys: {', '.join(collision)}")
    return config


def load_dataset(path):
    data = load_yaml(path)
    names = data.get("names")
    if (not isinstance(names, list) or not names or any(not isinstance(name, str) or not name for name in names)
            or len(names) != len(set(names))):
        raise ValueError("dataset.yaml needs a list of unique class names")
    mapping = json.loads((path.parent / "split.json").read_text(encoding="utf-8"))
    scenes = {}
    paths = {}
    for split in SPLITS:
        if data.get(split) != f"images/{split}":
            raise ValueError(f"expected {split}: images/{split} in the prepared dataset")
        images = index_files(path.parent / data[split], IMAGE_TYPES)
        labels = index_files(path.parent / "labels" / split, {".txt"})
        if not images or images.keys() != labels.keys():
            raise ValueError(f"{split}: missing images or mismatched label pairs")
        paths[split] = list(images.values())
        for stem, image in images.items():
            rel = image.relative_to(path.parent).as_posix()
            scene = mapping.pop(rel)["scene"]
            if scenes.setdefault(scene, split) != split:
                raise ValueError(f"scene crosses splits: {scene}")
            _, errors = parse_labels(labels[stem].read_text(encoding="utf-8"), len(names))
            if errors:
                raise ValueError(f"{labels[stem]}: {'; '.join(errors)}")
    if mapping:
        raise ValueError("split.json contains unexpected entries")
    return data, paths


def save_json(path, document):
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8", newline="\n")


def train_and_evaluate(config, data, paths, dataset_root, run, writer, metadata):
    from ultralytics import YOLO, settings

    from .tensorboard_logger import BOX_METRICS, epoch_logger, log_image, log_metrics

    settings.update(dict.fromkeys([
        "sync", "clearml", "comet", "dvc", "hub", "mlflow", "neptune",
        "raytune", "tensorboard", "wandb", "vscode_msg",
    ], False))
    runtime_yaml = run / "runtime_dataset.yaml"
    runtime_data = {**data, "path": str(dataset_root)}
    runtime_yaml.write_text(yaml.safe_dump(runtime_data, sort_keys=False), encoding="utf-8")
    training = config["train"]
    model = YOLO(config["model"], task="detect")
    weight = Path(model.ckpt_path) if model.ckpt_path else None
    if weight and weight.is_file():
        metadata["initial_weights_sha256"] = digest(weight)
        save_json(run / "metadata.json", metadata)
        writer.add_text("provenance/initial_weights_sha256", metadata["initial_weights_sha256"])
    model.add_callback("on_fit_epoch_end", epoch_logger(writer))
    model.train(data=str(runtime_yaml), project=str(run), name="train",
                exist_ok=True, save=True, val=True, **training)
    checkpoint = run / "train" / "weights" / "best.pt"
    if not checkpoint.is_file():
        raise RuntimeError("training did not save best.pt")
    step = training["epochs"]
    model = YOLO(str(checkpoint), task="detect")
    test_metrics = model.val(data=str(runtime_yaml), split="test", device=training["device"],
                             imgsz=training["imgsz"], batch=training["batch"], workers=0,
                             plots=True, project=str(run), name="test", exist_ok=True)
    results = {tag: float(test_metrics.results_dict[key]) for key, tag in BOX_METRICS.items()}
    save_json(run / "test_metrics.json", results)
    log_metrics(writer, test_metrics.results_dict, "test", step)
    for split, artifact in (("val", "train"), ("test", "test")):
        for plot in ("confusion_matrix", "confusion_matrix_normalized"):
            path = run / artifact / (plot + ".png")
            if path.is_file():
                log_image(writer, f"{split}/{plot}", path, step)

    prediction = config["predictions"]
    examples = run / "predictions"
    examples.mkdir()
    preview_counts = {}
    for path in paths["test"][:prediction["count"]]:
        with Image.open(path) as image:
            result = model.predict(image.convert("RGB"), imgsz=training["imgsz"],
                                   conf=prediction["confidence"], max_det=prediction["max_detections"],
                                   device=training["device"],
                                   verbose=False)[0]
        preview_counts[path.stem] = len(result.boxes)
        target = examples / (path.stem + ".jpg")
        result.plot(pil=True).save(target, quality=90)
        log_image(writer, f"test/predictions/{path.stem}", target, step)
    save_json(examples / "counts.json", preview_counts)


def main():
    parser = argparse.ArgumentParser(description="Run a local Ultralytics detection experiment.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--device", help="Override train.device, for example cpu or 0.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config, args.device)
    dataset_yaml = args.data.resolve()
    data, paths = load_dataset(dataset_yaml)
    dataset_manifest = manifest(dataset_yaml.parent)
    stamp = datetime.now(timezone.utc)
    mode = "dry-run" if args.dry_run else "train"
    run = args.runs.resolve() / f"{stamp:%Y%m%dT%H%M%SZ}_{mode}_{uuid4().hex[:6]}"
    run.mkdir(parents=True)
    settings_dir = run / ".ultralytics"
    settings_dir.mkdir()
    os.environ["YOLO_CONFIG_DIR"] = str(settings_dir)
    os.environ.setdefault("MPLBACKEND", "Agg")

    from torch.utils.tensorboard import SummaryWriter

    metadata = {
        "status": "started",
        "mode": mode,
        "started_utc": stamp.isoformat(),
        "code": code_version(),
        "dataset_sha256": sha256(dataset_manifest.encode()).hexdigest(),
        "images": {split: len(items) for split, items in paths.items()},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: version(name) for name in (
            "torch", "torchvision", "ultralytics", "tensorboard", "Pillow", "numpy",
        )},
    }
    config_text = yaml.safe_dump(config, sort_keys=False)
    (run / "config.yaml").write_text(config_text, encoding="utf-8", newline="\n")
    (run / "manifest.sha256").write_text(dataset_manifest, encoding="utf-8", newline="\n")
    save_json(run / "metadata.json", metadata)
    try:
        with SummaryWriter(log_dir=str(run)) as writer:
            writer.add_text("provenance/config", f"```yaml\n{config_text}```")
            writer.add_text("provenance/metadata", f"```json\n{json.dumps(metadata, indent=2)}\n```")
            for split, images in paths.items():
                writer.add_scalar(f"dataset/{split}_images", len(images), 0)
            if not args.dry_run:
                train_and_evaluate(config, data, paths, dataset_yaml.parent, run, writer, metadata)
            metadata["status"] = "completed"
            writer.add_text("provenance/status", metadata["status"])
    except Exception as error:
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        save_json(run / "metadata.json", metadata)
    print(f"{mode} completed: {os.path.relpath(run)}")


if __name__ == "__main__":
    main()
