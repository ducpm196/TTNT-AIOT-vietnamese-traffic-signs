"""
Write stratified train/val/test folders on disk (70/15/15, seed 42), matching discover_dataset.

Use when you have either:
  - nested ImageFolder under DATA_ROOT (no data/train/), or
  - data/train/<class>/ only (no val/) — same split logic as data_loader.discover_dataset.

Skip if data/val/ already exists and has images (unless --force).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from data_loader import (
    _collect_paths_labels,
    _discover_split_root,
    _find_imagefolder_class_root,
    _split_train_val_test_stratified,
)


def _val_split_has_images(root: Path) -> bool:
    val_r = _discover_split_root(root, "val")
    if val_r is None:
        return False
    try:
        paths, _, _ = _collect_paths_labels(val_r)
    except FileNotFoundError:
        return False
    return len(paths) > 0


def _safe_link_or_copy(src: Path, dst: Path, *, use_copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if use_copy:
        shutil.copy2(src, dst)
    else:
        try:
            rel = os.path.relpath(src, start=dst.parent)
            os.symlink(rel, dst)
        except OSError:
            shutil.copy2(src, dst)


def _unique_dst(dst: Path) -> Path:
    if not dst.exists():
        return dst
    stem, suf = dst.stem, dst.suffix
    for i in range(2, 10_000):
        cand = dst.with_name(f"{stem}_{i}{suf}")
        if not cand.exists():
            return cand
    raise RuntimeError(f"Could not find unique name for {dst}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "data"))
    p.add_argument("--force", action="store_true", help="Remove existing train/val/test under data-root, then rebuild.")
    p.add_argument("--copy", action="store_true", help="Copy files instead of symlinks (uses more disk).")
    args = p.parse_args()

    root = Path(args.data_root).resolve()
    if not root.is_dir():
        print(f"ERROR: data-root not a directory: {root}", file=sys.stderr)
        sys.exit(1)

    if _val_split_has_images(root) and not args.force:
        print(
            f"Skip materialize: {root}/val/ already has images "
            f"(use --force to remove train/val/test and rebuild)."
        )
        return

    test_r = _discover_split_root(root, "test")
    val_r_before = _discover_split_root(root, "val")
    if test_r is not None and val_r_before is None and not args.force:
        print(
            "ERROR: test/ exists without val/ — unsupported for materialize. "
            "Use --force after backup, or fix layout.",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.force:
        for name in ("train", "val", "test"):
            d = root / name
            if d.is_dir():
                shutil.rmtree(d)

    train_r = _discover_split_root(root, "train")
    inferred = False
    if train_r is None:
        train_r = _find_imagefolder_class_root(root)
        inferred = train_r is not None
    if train_r is None:
        print(
            "ERROR: No data/train/ and no ImageFolder tree found under data-root.",
            file=sys.stderr,
        )
        sys.exit(1)

    train_paths, train_labels, class_names = _collect_paths_labels(train_r)
    val_r = _discover_split_root(root, "val")
    test_r2 = _discover_split_root(root, "test")

    if val_r is not None or test_r2 is not None:
        print(
            "ERROR: After --force, val/ or test/ still present; remove manually.",
            file=sys.stderr,
        )
        sys.exit(1)

    tr_p, tr_y, va_p, va_y, te_p, te_y = _split_train_val_test_stratified(
        train_paths, train_labels, random_state=42
    )

    use_copy = bool(args.copy)
    n_written = 0
    for split, paths, labels in (
        ("train", tr_p, tr_y),
        ("val", va_p, va_y),
        ("test", te_p, te_y),
    ):
        for src_s, y in zip(paths, labels):
            src = Path(src_s)
            cname = class_names[y]
            dst = _unique_dst(root / split / cname / src.name)
            _safe_link_or_copy(src, dst, use_copy=use_copy)
            n_written += 1

    print(
        f"Materialized {n_written} files -> {root}/train, {root}/val, {root}/test "
        f"({'copy' if use_copy else 'symlink'}, {len(class_names)} classes, "
        f"source={'nested ImageFolder' if inferred else 'data/train'})."
    )


if __name__ == "__main__":
    main()
