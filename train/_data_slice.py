"""JobSpec.data_slice: fixed vocabulary shared by proposer and trainers."""
from __future__ import annotations

ALLOWED_DATA_SLICES: frozenset[str] = frozenset(
    {"all", "", "half", "quarter", "0.5", "0.25"}
)


def normalize_data_slice(data_slice: str) -> str:
    s = data_slice.strip().lower()
    if s in ("all", ""):
        return "all"
    if s == "half":
        return "0.5"
    if s == "quarter":
        return "0.25"
    if s in ALLOWED_DATA_SLICES:
        return s
    raise ValueError(
        f"data_slice {data_slice!r} not allowed; use one of "
        f"{sorted(x for x in ALLOWED_DATA_SLICES if x)}"
    )


def apply_data_slice(items: list, data_slice: str) -> list:
    """Subset ``items`` per normalized slice ('all', fraction in (0,1), or int count)."""
    norm = normalize_data_slice(data_slice)
    if norm == "all":
        return items
    v = float(norm)
    n = int(len(items) * v) if 0 < v < 1 else int(v)
    return items[: max(1, min(len(items), n))]