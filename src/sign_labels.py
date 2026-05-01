"""Map traffic-sign class codes (folder names) to Vietnamese / English names from parallel text files."""

from __future__ import annotations

from pathlib import Path


def _read_nonempty_lines(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in raw if ln.strip()]


def load_trilingual_sign_map(
    codes_path: str | Path,
    vie_path: str | Path,
    en_path: str | Path,
) -> dict[str, tuple[str, str]]:
    """
    Build ``code -> (vietnamese, english)`` from three files with the same line count
    (line N in codes matches line N in vie and en).
    """
    c_path, v_path, e_path = Path(codes_path), Path(vie_path), Path(en_path)
    codes = _read_nonempty_lines(c_path)
    vies = _read_nonempty_lines(v_path)
    ens = _read_nonempty_lines(e_path)
    n_c, n_v, n_e = len(codes), len(vies), len(ens)
    if n_c != n_v or n_c != n_e:
        raise ValueError(
            f"Line count mismatch after stripping empties: "
            f"{c_path.name}={n_c}, {v_path.name}={n_v}, {e_path.name}={n_e}"
        )
    pairs = list(zip(codes, zip(vies, ens), strict=True))
    out = dict(pairs)
    if len(out) != len(codes):
        raise ValueError(f"Duplicate class codes in {c_path}; each line in codes must be unique.")
    return out


def format_prediction_label(code: str, vie: str, en: str) -> str:
    """Single-line label for UI (Gradio dict keys, tables)."""
    return f"{code} — {vie} ({en})"


def resolve_names(sign_map: dict[str, tuple[str, str]], code: str) -> tuple[str, str, bool]:
    """
    Returns ``(vie, en, mapped)``.
    If ``code`` is missing from ``sign_map``, returns ``(code, "—", False)``.
    """
    t = sign_map.get(code)
    if t is None:
        return code, "—", False
    vie, en = t
    return vie, en, True
