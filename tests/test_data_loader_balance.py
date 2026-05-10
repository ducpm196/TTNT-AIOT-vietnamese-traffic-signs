"""Tests for train balancing and get_datasets meta consistency."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data_loader import (  # noqa: E402
    _balance_train_data,
    ensure_validation_nonempty,
    get_datasets,
    read_saved_backbone,
)


class TestBalanceTrainData(unittest.TestCase):
    def test_deterministic_oversample_minority(self) -> None:
        paths = ["a.jpg", "b.jpg", "c.jpg", "d.jpg"]
        labels = [0, 0, 0, 1]
        p2, y2 = _balance_train_data(paths, labels, max_ratio=3.0)
        self.assertEqual(len(p2), len(y2))
        # majority count=3 -> both classes capped at 3
        self.assertEqual(y2.count(0), 3)
        self.assertEqual(y2.count(1), 3)

    def test_max_ratio_caps_at_majority(self) -> None:
        paths = [f"p{i}.jpg" for i in range(10)]
        labels = [0] * 9 + [1]
        p2, y2 = _balance_train_data(paths, labels, max_ratio=10.0)
        self.assertEqual(y2.count(0), 9)
        self.assertEqual(y2.count(1), 9)


class TestReadSavedBackbone(unittest.TestCase):
    def test_default_when_missing_manifest(self) -> None:
        self.assertEqual(read_saved_backbone("/nonexistent/none.h5"), "mobilenet_v1")


class TestEnsureValidationNonempty(unittest.TestCase):
    def test_raises_when_val_empty(self) -> None:
        with self.assertRaises(ValueError):
            ensure_validation_nonempty({"val": ([], [])})


class TestGetDatasetsIncludeTrainFalse(unittest.TestCase):
    def test_skips_balance_and_meta_counts_match_raw(self) -> None:
        """include_train=False must not oversample; effective == raw in meta."""
        try:
            _, _, _, meta = get_datasets(
                data_root=str(ROOT / "data"),
                batch_size=1,
                include_train=False,
                balance_train=True,
                balance_max_ratio=3.0,
            )
        except (FileNotFoundError, OSError):
            self.skipTest("No data/ fixture in repo")
        raw = meta.get("train_num_samples_raw")
        eff = meta.get("train_num_samples_effective")
        self.assertIsInstance(raw, int)
        self.assertIsInstance(eff, int)
        self.assertEqual(raw, eff)
        tr_paths, _ = meta["train"]
        self.assertEqual(len(tr_paths), raw)


if __name__ == "__main__":
    unittest.main()
