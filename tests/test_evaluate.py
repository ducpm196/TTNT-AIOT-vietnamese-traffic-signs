"""Unit tests for src/evaluate.py (Phase 5 benchmark helpers)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import evaluate  # noqa: E402


class TestBenchmarkModel(unittest.TestCase):
    def test_accuracy_all_images_includes_warmup(self):
        calls = {"i": 0}

        def predict_fn(_img: np.ndarray) -> np.ndarray:
            i = calls["i"]
            calls["i"] = i + 1
            if i < 2:
                return np.array([[0.9, 0.1]], dtype=np.float32)
            return np.array([[0.1, 0.9]], dtype=np.float32)

        z = np.zeros((1, 224, 224, 3), dtype=np.float32)
        batches = [(z, 0), (z, 0)] + [(z, 1), (z, 1), (z, 1)]
        r = evaluate.benchmark_model("M", predict_fn, batches, warmup=3)
        self.assertEqual(r["Model"], "M")
        self.assertAlmostEqual(r["Accuracy"], 1.0)
        self.assertAlmostEqual(r["F1_macro"], 1.0)
        self.assertAlmostEqual(r["F1_weighted"], 1.0)
        self.assertFalse(np.isnan(r["Latency_ms"]))
        self.assertFalse(np.isnan(r["RAM_MB"]))

    def test_all_warmup_yields_nan_latency(self):
        def predict_fn(_img: np.ndarray) -> np.ndarray:
            return np.array([[0.5, 0.5]], dtype=np.float32)

        batches = [(np.zeros((1, 224, 224, 3), dtype=np.float32), 0)] * 3
        r = evaluate.benchmark_model("M", predict_fn, batches, warmup=10)
        self.assertTrue(np.isnan(r["Latency_ms"]))
        self.assertTrue(np.isnan(r["RAM_MB"]))
        self.assertIn("F1_macro", r)
        self.assertTrue(np.isnan(r["F1_macro"]))


class TestPredictKeras(unittest.TestCase):
    def test_output_shape_and_softmax(self):
        from tensorflow import keras

        keras.backend.clear_session()
        inp = keras.Input(shape=(224, 224, 3))
        x = keras.layers.GlobalAveragePooling2D()(inp)
        out = keras.layers.Dense(2, activation="softmax")(x)
        model = keras.Model(inp, out)
        image = np.random.default_rng(0).random((1, 224, 224, 3)).astype(np.float32)
        p = evaluate.predict_keras(model, image)
        self.assertEqual(p.shape, (1, 2))
        self.assertTrue(np.allclose(p.sum(axis=-1), 1.0, atol=1e-5))


class TestLoadTestBatches(unittest.TestCase):
    @patch("evaluate.get_datasets")
    def test_materializes_from_test_ds(self, mock_gd):
        import tensorflow as tf

        x = tf.constant(np.zeros((1, 224, 224, 3), dtype=np.float32))
        y = tf.constant([7], dtype=tf.int32)
        ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(1)
        mock_gd.return_value = (None, None, ds, {"class_names": ["a", "b"]})
        batches, meta = evaluate.load_test_batches("dummy", batch_size=1)
        self.assertEqual(len(batches), 1)
        self.assertEqual(batches[0][1], 7)
        self.assertEqual(meta["class_names"], ["a", "b"])
        mock_gd.assert_called_once()
        _, kwargs = mock_gd.call_args
        self.assertFalse(kwargs.get("include_train", True))
        self.assertEqual(kwargs.get("backbone"), "mobilenet_v1")


if __name__ == "__main__":
    unittest.main()
