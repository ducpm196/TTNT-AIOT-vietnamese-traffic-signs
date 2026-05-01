"""tf.data pipeline: load from data/, MobileNet preprocess_input, Albumentations (train)."""

from __future__ import annotations

import json
import os
import warnings
from collections import deque
from pathlib import Path
from typing import Any, Iterator, List, Optional, Tuple

import albumentations as A
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications.mobilenet import preprocess_input

IMG_SIZE = (224, 224)


def _write_classes_json(class_names: List[str], out_path: str | Path) -> None:
    """Persist index -> class name mapping for evaluation logs."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"class_indices": class_names}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _discover_split_root(data_root: Path, split: str) -> Optional[Path]:
    """Find folder for split name with common Kaggle naming variants."""
    candidates = [
        data_root / split,
        data_root / split.capitalize(),
        data_root / split.upper(),
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return None


_IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _subdir_contains_image(class_dir: Path) -> bool:
    """True if directory has at least one image file (one level deep)."""
    try:
        for p in class_dir.iterdir():
            if p.is_file() and p.suffix.lower() in _IMG_EXTS:
                return True
    except OSError:
        return False
    return False


def _find_imagefolder_class_root(data_root: Path, max_depth: int = 8) -> Optional[Path]:
    """
    When data/train does not exist, locate an ImageFolder-style root: directory whose
    immediate subdirectories each hold images (e.g. Kaggle Vietnamese Traffic Signs
    under data/dataset_cropped_for_lenet/dataset_cropped_for_lenet/<class>/).
    Picks the directory with the most such class subdirs (>= 2).
    """
    root = data_root.resolve()
    best: Optional[Path] = None
    best_score = 0
    q: deque[tuple[Path, int]] = deque([(root, 0)])
    seen: set[Path] = set()
    while q:
        d, depth = q.popleft()
        try:
            d = d.resolve()
        except OSError:
            continue
        if d in seen or depth > max_depth:
            continue
        seen.add(d)
        try:
            children = [p for p in d.iterdir() if p.is_dir() and not p.name.startswith(".")]
        except OSError:
            continue
        score = sum(1 for c in children if _subdir_contains_image(c))
        if score >= 2 and score > best_score:
            best, best_score = d, score
        for c in children:
            q.append((c, depth + 1))
    return best


def _collect_paths_labels(class_root: Path) -> Tuple[List[str], List[int], List[str]]:
    """Return paths, integer labels, sorted class names."""
    subdirs = sorted([p for p in class_root.iterdir() if p.is_dir()])
    if not subdirs:
        raise FileNotFoundError(
            f"No class subdirectories under {class_root}. "
            "Expected e.g. data/train/<class_name>/*.jpg"
        )
    class_names = [p.name for p in subdirs]
    class_to_idx = {n: i for i, n in enumerate(class_names)}
    paths: List[str] = []
    labels: List[int] = []
    exts = _IMG_EXTS
    for cname in class_names:
        cdir = class_root / cname
        for p in sorted(cdir.iterdir()):
            if p.is_file() and p.suffix.lower() in exts:
                paths.append(str(p.resolve()))
                labels.append(class_to_idx[cname])
    if not paths:
        raise FileNotFoundError(f"No images found under {class_root}")
    return paths, labels, class_names


def _can_stratify(labels: List[int] | np.ndarray) -> bool:
    """Stratified split requires at least 2 samples per class."""
    y = np.asarray(labels)
    _, counts = np.unique(y, return_counts=True)
    return bool(len(counts) and int(counts.min()) >= 2)


def _split_train_val_test_stratified(
    paths: List[str],
    labels: List[int],
    random_state: int = 42,
) -> tuple[list[str], list[int], list[str], list[int], list[str], list[int]]:
    """
    Stratified 70% / 15% / 15% split when val and test folders are absent.
    Falls back to stratify=None if any class has fewer than 2 samples.
    """
    y = np.asarray(labels, dtype=np.int64)
    strat = y if _can_stratify(y) else None
    if strat is None:
        warnings.warn(
            "Stratified 70/15/15 split skipped (some classes have <2 samples); using random split.",
            UserWarning,
            stacklevel=2,
        )
    p_tr, p_temp, y_tr, y_temp = train_test_split(
        paths,
        labels,
        test_size=0.3,
        random_state=random_state,
        stratify=strat,
    )
    y_temp_arr = np.asarray(y_temp, dtype=np.int64)
    strat2 = y_temp_arr if _can_stratify(y_temp_arr) else None
    if strat2 is None and strat is not None:
        warnings.warn(
            "Second split (val/test) not stratified due to small per-class counts in the 30% hold-out.",
            UserWarning,
            stacklevel=2,
        )
    p_val, p_te, y_val, y_te = train_test_split(
        p_temp,
        y_temp,
        test_size=0.5,
        random_state=random_state,
        stratify=strat2,
    )
    return p_tr, list(map(int, y_tr)), p_val, list(map(int, y_val)), p_te, list(map(int, y_te))


def discover_dataset(data_root: str | Path) -> dict[str, Any]:
    """
    Resolve train / val / test roots under data_root.

    Supports:
      data/train, data/val, data/test (preferred)
      or only data/train: stratified 70/15/15 via sklearn
      or data/train + data/test without val: per-class hold-out from train for val (legacy)
      or a nested ImageFolder tree under data/ (e.g. dataset_cropped_for_lenet/.../<class>/).
    """
    root = Path(data_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"data_root not found: {root}")

    train_r = _discover_split_root(root, "train")
    if train_r is None:
        train_r = _find_imagefolder_class_root(root)
        if train_r is not None:
            warnings.warn(
                f"No data/train/ found; using inferred ImageFolder root: {train_r}",
                UserWarning,
                stacklevel=2,
            )
    if train_r is None:
        raise FileNotFoundError(
            f"No train split under {root} and no ImageFolder-style class tree found. "
            f"Create {root}/train/<class_name>/images or place a folder whose subfolders are "
            "per-class images (e.g. Kaggle dataset_cropped_for_lenet)."
        )

    val_r = _discover_split_root(root, "val")
    test_r = _discover_split_root(root, "test")

    train_paths, train_labels, class_names = _collect_paths_labels(train_r)

    val_paths: List[str] = []
    val_labels: List[int] = []
    test_paths: List[str] = []
    test_labels: List[int] = []

    if val_r is not None:
        val_paths, val_labels, val_classes = _collect_paths_labels(val_r)
        if val_classes != class_names:
            raise ValueError("Validation class folders must match training class names/order.")
    elif test_r is None:
        # No val/ and no test/: re-split full pool under train/ into 70/15/15
        train_paths, train_labels, val_paths, val_labels, test_paths, test_labels = (
            _split_train_val_test_stratified(train_paths, train_labels, random_state=42)
        )
    else:
        # val/ missing but test/ exists: hold-out ~10% per class from train for val
        rng = np.random.RandomState(42)
        by_class: dict[int, list[tuple[str, int]]] = {}
        for p, y in zip(train_paths, train_labels):
            by_class.setdefault(y, []).append((p, y))
        new_train: list[tuple[str, int]] = []
        for y, items in by_class.items():
            rng.shuffle(items)
            n = len(items)
            if n <= 1:
                n_val = 0
            else:
                n_val = min(max(1, int(0.1 * n)), n - 1)
            val_items = items[:n_val]
            tr_items = items[n_val:]
            for p, lab in val_items:
                val_paths.append(p)
                val_labels.append(lab)
            new_train.extend(tr_items)
        rng.shuffle(new_train)
        train_paths = [t[0] for t in new_train]
        train_labels = [t[1] for t in new_train]

    if test_r is not None:
        test_paths, test_labels, test_classes = _collect_paths_labels(test_r)
        if test_classes != class_names:
            raise ValueError("Test class folders must match training class names.")

    num_classes = len(class_names)
    return {
        "num_classes": num_classes,
        "class_names": class_names,
        "train": (train_paths, train_labels),
        "val": (val_paths, val_labels),
        "test": (test_paths, test_labels),
    }


def _train_augmentation() -> A.Compose:
    # Affine replaces deprecated ShiftScaleRotate (Albumentations 2.x warns on ShiftScaleRotate).
    return A.Compose(
        [
            A.RandomResizedCrop(size=IMG_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
            A.HorizontalFlip(p=0.5),
            A.Affine(
                translate_percent={"x": (-0.0625, 0.0625), "y": (-0.0625, 0.0625)},
                scale=(0.9, 1.1),
                rotate=(-15, 15),
                border_mode=0,
                p=0.5,
            ),
        ]
    )


_TRAIN_AUG: Optional[A.Compose] = None


def _get_train_augment() -> A.Compose:
    """Lazy so inference-only imports (e.g. benchmark) never build the train aug pipeline."""
    global _TRAIN_AUG
    if _TRAIN_AUG is None:
        _TRAIN_AUG = _train_augmentation()
    return _TRAIN_AUG


def _numpy_augment_train(image_chw: np.ndarray) -> np.ndarray:
    """image_chw: uint8 HWC from TF."""
    aug = _get_train_augment()(image=image_chw)["image"]
    return aug.astype(np.float32)


def _numpy_preprocess_only(image_chw: np.ndarray) -> np.ndarray:
    x = image_chw.astype(np.float32)
    return preprocess_input(x)


def _tf_augment_train(image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    def _fn(img: np.ndarray) -> np.ndarray:
        a = _numpy_augment_train(img)
        return preprocess_input(a)

    out = tf.numpy_function(_fn, [image], tf.float32)
    out.set_shape([IMG_SIZE[0], IMG_SIZE[1], 3])
    label = tf.reshape(label, [])
    return out, label


def _tf_preprocess_eval(image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    def _fn(img: np.ndarray) -> np.ndarray:
        return _numpy_preprocess_only(img)

    out = tf.numpy_function(_fn, [image], tf.float32)
    out.set_shape([IMG_SIZE[0], IMG_SIZE[1], 3])
    label = tf.reshape(label, [])
    return out, label


def _make_dataset_from_paths(
    paths: List[str],
    labels: List[int],
    batch_size: int,
    training: bool,
    shuffle: bool,
) -> tf.data.Dataset:
    path_ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def _load(path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        p = path
        data = tf.io.read_file(p)
        image = tf.image.decode_image(data, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMG_SIZE)
        image = tf.cast(tf.clip_by_value(image, 0.0, 255.0), tf.uint8)
        label = tf.reshape(label, [])
        return image, label

    ds = path_ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(min(len(paths), 4096), seed=42, reshuffle_each_iteration=True)

    if training:
        ds = ds.map(
            _tf_augment_train,
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        ds = ds.map(
            _tf_preprocess_eval,
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def get_datasets(
    data_root: str | Path | None = None,
    batch_size: int = 32,
    *,
    include_train: bool = True,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, dict[str, Any]]:
    """
    Returns train_ds, val_ds, test_ds (may be empty), meta dict with num_classes and names.
    Labels in datasets are sparse integers; use tf.one_hot in train.py if needed.

    Set include_train=False for inference-only paths (e.g. evaluate, PTQ rep dataset) to skip
    building the augmented training pipeline.
    """
    root = Path(data_root or os.environ.get("DATA_ROOT", "data")).resolve()
    meta = discover_dataset(root)
    _write_classes_json(
        list(meta["class_names"]),
        Path(os.environ.get("ARTIFACTS_DIR", "artifacts")) / "classes.json",
    )
    tr_paths, tr_y = meta["train"]
    va_paths, va_y = meta["val"]
    te_paths, te_y = meta["test"]

    if include_train:
        train_ds = _make_dataset_from_paths(tr_paths, tr_y, batch_size, training=True, shuffle=True)
    else:
        train_ds = tf.data.Dataset.from_tensor_slices(
            (
                np.zeros((0, IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.float32),
                np.zeros((0,), dtype=np.int32),
            )
        ).batch(batch_size, drop_remainder=False)
    val_ds = _make_dataset_from_paths(va_paths, va_y, batch_size, training=False, shuffle=False)

    if te_paths:
        test_ds = _make_dataset_from_paths(te_paths, te_y, batch_size, training=False, shuffle=False)
    else:
        # reuse validation as test for smoke runs
        test_ds = _make_dataset_from_paths(va_paths, va_y, batch_size, training=False, shuffle=False)

    return train_ds, val_ds, test_ds, meta


def representative_dataset_from_val(
    data_root: str | Path | None = None,
    max_samples: int = 150,
    batch_size: int = 1,
) -> Iterator[list[np.ndarray]]:
    """
    Representative inputs for TFLite int8 calibration from the validation split.

    Uses val_ds from get_datasets (no train augment); each image has passed
    MobileNet preprocess_input as float32 in approximately [-1, 1].

    Yields list of one ndarray per step: shape [batch_size, 224, 224, 3] float32.
    Stops after at least max_samples images have been covered (counting batch rows).
    """
    _, val_ds, _, _ = get_datasets(
        data_root=data_root, batch_size=batch_size, include_train=False
    )
    seen = 0
    for xb, _ in val_ds:
        if seen >= max_samples:
            break
        x = xb.numpy().astype(np.float32)
        yield [x]
        seen += int(xb.shape[0])


def load_image_file_preprocess(path: str | Path) -> np.ndarray:
    """Load image from disk; return shape (1, 224, 224, 3) float32 after preprocess_input."""
    data = tf.io.read_file(str(path))
    image = tf.image.decode_image(data, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32)
    arr = image.numpy()
    out = preprocess_input(arr.astype(np.float32))
    return np.expand_dims(out.astype(np.float32), 0)
