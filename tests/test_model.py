"""Checks on the trained network and the data split that are stored in git."""
import csv
from collections import defaultdict

import numpy as np

from mosquito import export
from mosquito.quantize import float_forward, score


def test_header_contains_the_saved_network(root, tmp_path):
    import json
    limit = json.loads((root / "models" / "thresholds.json").read_text())["network_int8"]["threshold"]
    export.write_header(export.load_int8(), limit, tmp_path / "model_data.h")
    assert (tmp_path / "model_data.h").read_text() == (root / "cpp" / "model_data.h").read_text()


def test_8_bit_agrees_with_normal_numbers():
    x = np.random.default_rng(0).normal(0, 1.5, (50, 32, 40)).astype(np.float32)
    exact, small = float_forward(export.load_float(), x)[0], score(export.load_int8(), x)
    assert np.corrcoef(exact, small)[0, 1] > 0.99


def test_no_session_or_recording_is_in_two_splits(root):
    rows = list(csv.DictReader(open(root / "data" / "manifest.csv")))
    for key in ("session", "recording"):
        splits = defaultdict(set)
        for row in rows:
            splits[row[key]].add(row["split"])
        assert max(len(s) for s in splits.values()) == 1
    assert {r["split"] for r in rows if r["site"].startswith("oxford")} == {"test_new_site"}
