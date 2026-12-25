import pytest

from src.data.annotation_parser import parse_annotations
from src.data.preprocessing import yolo_line
from src.data.validation import check_leakage


def test_parser_orders_frames_and_keeps_ids(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("2,7,1,1,5,5,1,4,0,0\n1,7,0,0,5,5,1,4,0,0\n")
    df = parse_annotations(f)
    assert df.frame.tolist() == [1, 2]
    assert df.track_id.tolist() == [7, 7]


def test_yolo_line_clips_and_rejects():
    assert yolo_line(0, -10, 0, 20, 10, 100, 100) == "0 0.050000 0.050000 0.100000 0.100000"
    assert yolo_line(0, 200, 0, 5, 5, 100, 100) is None


def test_leakage_detected():
    with pytest.raises(ValueError):
        check_leakage({"train": ["a"], "val": ["a"]})
