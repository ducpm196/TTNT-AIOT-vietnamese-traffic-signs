"""Regression tests for app_demo helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import app_demo  # noqa: E402


@pytest.mark.parametrize(
    "shape,expected",
    [
        (None, 0),
        ([1, 39], 39),
        ((1, 39), 39),
        (np.array([1, 39], dtype=np.int32), 39),
        (np.array([39], dtype=np.int64), 39),
    ],
)
def test_tflite_output_classes_shape_types(shape, expected: int) -> None:
    out_details = [{"shape": shape, "dtype": np.float32}]
    assert app_demo._tflite_output_classes(out_details) == expected
