"""MobileNet classifier — Functional API only (tfmot-friendly)."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras


def build_model(
    num_classes: int,
    backbone_trainable: bool = False,
    backbone: str = "mobilenet_v1",
) -> keras.Model:
    inputs = keras.Input(shape=(224, 224, 3), name="image")
    if backbone == "mobilenet_v1":
        base = keras.applications.MobileNet(
            include_top=False,
            input_shape=(224, 224, 3),
            weights="imagenet",
        )
    elif backbone == "mobilenet_v2":
        base = keras.applications.MobileNetV2(
            include_top=False,
            input_shape=(224, 224, 3),
            weights="imagenet",
        )
    else:
        raise ValueError(
            f"Unknown backbone {backbone!r}; use 'mobilenet_v1' or 'mobilenet_v2'."
        )
    base.trainable = backbone_trainable
    x = base(inputs)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="mobilenet_traffic_signs")


def flatten_trained_classifier_for_qat(loaded: keras.Model) -> keras.Model:
    """
    Rebuild a classifier saved as Input -> MobileNet (nested Model) -> GAP -> Dense
    into a single Functional model with only primitive layers.

    ``tfmot.quantization.keras.quantize_model`` cannot wrap a nested ``keras.Model``;
    this helper inlines the MobileNet sublayers with the same weights.
    """
    backbone = None
    for layer in loaded.layers:
        if isinstance(layer, keras.Model):
            backbone = layer
            break
    if backbone is None:
        return loaded

    in_shape = tuple(int(s) for s in loaded.input.shape[1:] if s is not None)
    input_name = loaded.layers[0].name if loaded.layers else "image"
    inputs = keras.Input(shape=in_shape, name=input_name)
    x = inputs
    for layer in backbone.layers[1:]:
        nl = layer.__class__.from_config(layer.get_config())
        x = nl(x)
        nl.set_weights(layer.get_weights())

    gap_ref = loaded.get_layer("gap")
    pred_ref = loaded.get_layer("predictions")
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dense(pred_ref.units, activation="softmax", name="predictions")(x)
    flat = keras.Model(inputs, x, name=getattr(loaded, "name", None) or "mobilenet_traffic_signs")
    # Build gap/dense then copy weights from original head
    _ = flat(tf.zeros((1,) + in_shape, dtype=tf.float32))
    flat.get_layer("gap").set_weights(gap_ref.get_weights())
    flat.get_layer("predictions").set_weights(pred_ref.get_weights())
    return flat
