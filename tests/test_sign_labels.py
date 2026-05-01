"""Tests for src/sign_labels.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import sign_labels  # noqa: E402


class TestLoadTrilingualSignMap(unittest.TestCase):
    def test_maps_by_line_and_format(self) -> None:
        tmp = Path(__file__).parent / "_tmp_sign"
        tmp.mkdir(exist_ok=True)
        try:
            (tmp / "c.txt").write_text("A.1\nB.2\n", encoding="utf-8")
            (tmp / "v.txt").write_text("một\nhai\n", encoding="utf-8")
            (tmp / "e.txt").write_text("one\ntwo\n", encoding="utf-8")
            m = sign_labels.load_trilingual_sign_map(tmp / "c.txt", tmp / "v.txt", tmp / "e.txt")
            self.assertEqual(len(m), 2)
            self.assertEqual(m["A.1"], ("một", "one"))
            self.assertEqual(
                sign_labels.format_prediction_label("A.1", "một", "one"),
                "A.1 — một (one)",
            )
        finally:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)

    def test_mismatched_lengths_raise(self) -> None:
        tmp = Path(__file__).parent / "_tmp_sign2"
        tmp.mkdir(exist_ok=True)
        try:
            (tmp / "c.txt").write_text("A\nB\n", encoding="utf-8")
            (tmp / "v.txt").write_text("a\n", encoding="utf-8")
            (tmp / "e.txt").write_text("x\ny\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                sign_labels.load_trilingual_sign_map(tmp / "c.txt", tmp / "v.txt", tmp / "e.txt")
            self.assertIn("mismatch", str(ctx.exception).lower())
        finally:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)

    def test_duplicate_codes_raise(self) -> None:
        tmp = Path(__file__).parent / "_tmp_sign3"
        tmp.mkdir(exist_ok=True)
        try:
            (tmp / "c.txt").write_text("A\nA\n", encoding="utf-8")
            (tmp / "v.txt").write_text("a\nb\n", encoding="utf-8")
            (tmp / "e.txt").write_text("x\ny\n", encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                sign_labels.load_trilingual_sign_map(tmp / "c.txt", tmp / "v.txt", tmp / "e.txt")
            self.assertIn("duplicate", str(ctx.exception).lower())
        finally:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)


class TestResolveNames(unittest.TestCase):
    def test_missing_code(self) -> None:
        m = {"X": ("vx", "ex")}
        vie, en, ok = sign_labels.resolve_names(m, "Y")
        self.assertFalse(ok)
        self.assertEqual(vie, "Y")
        self.assertEqual(en, "—")


if __name__ == "__main__":
    unittest.main()
