from hashlib import sha256
from pathlib import Path

import yaml


def digest(path: Path) -> str:
    hasher = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def manifest(root: Path) -> str:
    files = [root / "dataset.yaml", root / "split.json"]
    for directory in ("images", "labels"):
        files.extend(path for path in (root / directory).rglob("*")
                     if path.is_file() and path.suffix != ".cache")
    return "".join(f"{digest(path)}  {path.relative_to(root).as_posix()}\n"
                   for path in sorted(files))


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return data
