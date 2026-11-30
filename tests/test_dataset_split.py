from pathlib import Path

from src.prepare_dataset import SPLITS, review_input, split_samples, write_dataset
from src.utils import manifest
from src.validate_labels import read_classes

REPO = Path(__file__).resolve().parents[1]


def test_review_split_and_manifest_are_reproducible(tmp_path):
    source = REPO / "test_data" / "traffic_v5_mini"
    names = read_classes(source / "classes.txt")
    reviewed, issues, missing, overrides = review_input(
        source, REPO / "annotations" / "review.json", names,
    )
    assert len(reviewed) == 40
    assert missing == 10
    assert overrides == 19
    assert len(issues) == 16

    first = split_samples(reviewed, seed=42)
    second = split_samples(reversed(reviewed), seed=42)
    assert first == second
    assert [len(first[split]) for split in SPLITS] == [28, 6, 6]
    assert {item.image for items in first.values() for item in items} == {item.image for item in reviewed}
    scene_sets = [{item.scene for item in first[split]} for split in SPLITS]
    assert sum(map(len, scene_sets)) == len(set.union(*scene_sets))
    assert "coco_named_examples" in scene_sets[0]
    assert {box.class_id for item in first["train"] for box in item.boxes} == set(range(len(names)))

    output = tmp_path / "processed"
    write_dataset(output, tmp_path / "visuals", first, names)
    expected = (REPO / "reports" / "manifest.sha256").read_text(encoding="utf-8")
    assert manifest(output) == expected
