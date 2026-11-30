import pytest
from PIL import Image

from src.validate_labels import check_image, parse_box, parse_labels


@pytest.mark.parametrize("row, reason", [
    ("11 .5 .5 .2 .2", "unknown class"),
    ("1 .5 .5 nan .2", "non-finite"),
    ("1 .5 .5 0 .2", "outside normalized range"),
    ("1 .04 .5 .2 .2", "crosses image boundary"),
    ("1 .5 .5 .2", "expected"),
])
def test_rejects_invalid_box(row, reason):
    with pytest.raises(ValueError, match=reason):
        parse_box(row, 11)


def test_accepts_boundary_and_reports_duplicate_line():
    boxes, errors = parse_labels("0 .5 .5 1 1\n\n0 .5 .5 1 1\n", 11)
    assert boxes[0].edges == (0, 0, 1, 1)
    assert errors == ["line 3: duplicate box"]
    assert parse_labels("", 11) == ([], [])


def test_decodes_image_and_detects_broken_file(tmp_path):
    valid = tmp_path / "valid.png"
    Image.new("RGB", (16, 16)).save(valid)
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"invalid image")
    assert check_image(valid) is None
    assert check_image(broken).startswith("unreadable image")
