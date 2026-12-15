"""Reusable dataset inspection and profiling utilities for CIC-IDS2017."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd


def discover_csv_files(dataset_dir: str | Path) -> list[Path]:
    """Recursively discover all CSV files inside ``dataset_dir``.

    Args:
        dataset_dir: Root directory containing dataset files.

    Returns:
        Sorted list of ``Path`` objects for discovered ``.csv`` files.

    Raises:
        FileNotFoundError: If ``dataset_dir`` does not exist or is not a directory.
    """
    root = Path(dataset_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    return sorted(p for p in root.rglob("*.csv") if p.is_file())


def read_csv_safe(
    file_path: str | Path,
    chunksize: int | None = None,
    nrows: int | None = None,
    strip_columns: bool = True,
    encoding: str = "utf-8",
    **kwargs: Any,
) -> pd.DataFrame | Iterator[pd.DataFrame]:
    """Read a CSV file safely with encoding fallback and optional column stripping.

    Args:
        file_path: Path to the CSV file.
        chunksize: Optional chunk size for iterative reading.
        nrows: Optional maximum number of rows to read.
        strip_columns: Whether to strip leading/trailing whitespace from column names.
        encoding: Primary text encoding to attempt.
        **kwargs: Additional keyword arguments forwarded to ``pandas.read_csv``.

    Returns:
        A ``DataFrame`` or an iterator of ``DataFrame`` chunks if ``chunksize`` is set.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    read_kwargs = {"low_memory": False, **kwargs}
    if chunksize is not None:
        read_kwargs["chunksize"] = chunksize
    if nrows is not None:
        read_kwargs["nrows"] = nrows

    try:
        result = pd.read_csv(path, encoding=encoding, **read_kwargs)
    except UnicodeDecodeError:
        result = pd.read_csv(path, encoding="latin-1", **read_kwargs)

    if chunksize is not None:
        return _strip_chunk_columns(result) if strip_columns else result

    if strip_columns:
        result.columns = [str(col).strip() for col in result.columns]
    return result


def _strip_chunk_columns(
    chunks: Iterator[pd.DataFrame],
) -> Iterator[pd.DataFrame]:
    """Strip whitespace from column names for each chunk in an iterator."""
    for chunk in chunks:
        chunk.columns = [str(col).strip() for col in chunk.columns]
        yield chunk


def inspect_columns(
    file_path: str | Path,
    sample_rows: int = 100,
    strip_columns: bool = True,
) -> dict[str, Any]:
    """Inspect column names and inferred data types from a CSV sample.

    Args:
        file_path: Path to the CSV file.
        sample_rows: Number of rows to sample for dtype inference.
        strip_columns: Whether to strip whitespace from column names.

    Returns:
        Dictionary with ``raw_columns``, ``columns``, ``num_columns``, and ``dtypes``.
    """
    raw_df = read_csv_safe(
        file_path, nrows=sample_rows, strip_columns=False
    )
    assert isinstance(raw_df, pd.DataFrame)
    raw_columns = [str(c) for c in raw_df.columns]
    columns = [c.strip() for c in raw_columns] if strip_columns else raw_columns

    dtypes = {
        (col.strip() if strip_columns else col): str(dtype)
        for col, dtype in zip(raw_columns, raw_df.dtypes)
    }
    return {
        "raw_columns": raw_columns,
        "columns": columns,
        "num_columns": len(columns),
        "dtypes": dtypes,
    }


def count_rows_and_columns(
    file_path: str | Path,
    chunksize: int = 50_000,
) -> tuple[int, int]:
    """Count total rows and columns in a CSV file using chunked reading."""
    total_rows = 0
    num_cols = 0
    chunks = read_csv_safe(file_path, chunksize=chunksize, strip_columns=True)
    for chunk in chunks:
        if num_cols == 0:
            num_cols = chunk.shape[1]
        total_rows += len(chunk)
    return total_rows, num_cols


def identify_label_column(columns: list[str]) -> str | None:
    """Identify the target label column from a list of column names."""
    for col in columns:
        if str(col).strip().lower() == "label":
            return str(col).strip()
    return None


def analyze_missing_values(
    file_path: str | Path,
    chunksize: int = 50_000,
    strip_columns: bool = True,
) -> dict[str, Any]:
    """Count missing (NaN/null) and infinite values per column across chunks."""
    total_rows = 0
    missing_counts: Counter[str] = Counter()
    inf_counts: Counter[str] = Counter()

    chunks = read_csv_safe(
        file_path, chunksize=chunksize, strip_columns=strip_columns
    )
    for chunk in chunks:
        total_rows += len(chunk)
        na_series = chunk.isna().sum()
        for col, count in na_series.items():
            if count > 0:
                missing_counts[str(col)] += int(count)

        num_chunk = chunk.select_dtypes(include=[np.number])
        if not num_chunk.empty:
            is_inf = np.isinf(num_chunk.to_numpy(dtype=np.float64, copy=False))
            inf_sums = is_inf.sum(axis=0)
            for col, count in zip(num_chunk.columns, inf_sums):
                if count > 0:
                    inf_counts[str(col)] += int(count)

    return {
        "total_rows": total_rows,
        "total_missing": int(sum(missing_counts.values())),
        "missing_by_column": dict(missing_counts),
        "total_infinite": int(sum(inf_counts.values())),
        "infinite_by_column": dict(inf_counts),
    }


def analyze_duplicates(
    file_path: str | Path,
    sample_size: int | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Analyze duplicate rows in a CSV file.

    Distinguishes exact per-file duplicate counting (when ``sample_size`` is None)
    from deterministic sampled duplicate analysis (when ``sample_size`` is set).
    """
    df = read_csv_safe(file_path, strip_columns=True)
    assert isinstance(df, pd.DataFrame)

    if sample_size is not None and len(df) > sample_size:
        eval_df = df.sample(n=sample_size, random_state=random_state)
        mode = "sampled"
    else:
        eval_df = df
        mode = "exact_per_file"

    rows_evaluated = len(eval_df)
    dup_count = int(eval_df.duplicated().sum())
    dup_pct = (dup_count / rows_evaluated * 100.0) if rows_evaluated > 0 else 0.0

    return {
        "mode": mode,
        "rows_evaluated": rows_evaluated,
        "duplicate_rows": dup_count,
        "duplicate_pct": round(dup_pct, 4),
    }


def summarize_class_distribution(
    file_path: str | Path,
    label_col: str | None = None,
    chunksize: int = 50_000,
    strip_values: bool = True,
) -> dict[str, Any]:
    """Summarize target class distribution across a CSV file using chunks."""
    counts: Counter[str] = Counter()
    resolved_label_col: str | None = label_col
    total_rows = 0

    chunks = read_csv_safe(file_path, chunksize=chunksize, strip_columns=True)
    for chunk in chunks:
        if resolved_label_col is None:
            resolved_label_col = identify_label_column(list(chunk.columns))
            if resolved_label_col is None:
                raise ValueError(
                    f"Could not identify a label column in {file_path}"
                )

        series = chunk[resolved_label_col].astype(str)
        if strip_values:
            series = series.str.strip()

        total_rows += len(series)
        counts.update(series.value_counts(dropna=False).to_dict())

    distribution = {
        label: {
            "count": int(cnt),
            "percentage": round((cnt / total_rows * 100.0), 4)
            if total_rows > 0
            else 0.0,
        }
        for label, cnt in counts.most_common()
    }
    return {
        "label_column": resolved_label_col,
        "total_rows": total_rows,
        "num_classes": len(counts),
        "distribution": distribution,
    }


def profile_dataset(
    dataset_dir: str | Path,
    chunksize: int = 50_000,
    duplicate_sample_size: int | None = None,
) -> dict[str, Any]:
    """Profile all CSV files in ``dataset_dir`` and report schema consistency."""
    csv_files = discover_csv_files(dataset_dir)
    file_profiles: list[dict[str, Any]] = []
    schema_sets: dict[tuple[str, ...], list[str]] = {}
    errors: list[dict[str, str]] = []

    for path in csv_files:
        try:
            col_info = inspect_columns(path)
            rows, cols = count_rows_and_columns(path, chunksize=chunksize)
            missing_info = analyze_missing_values(path, chunksize=chunksize)
            dup_info = analyze_duplicates(
                path, sample_size=duplicate_sample_size
            )
            class_info = summarize_class_distribution(path, chunksize=chunksize)

            schema_key = tuple(col_info["columns"])
            schema_sets.setdefault(schema_key, []).append(path.name)

            file_profiles.append(
                {
                    "filename": path.name,
                    "size_bytes": path.stat().st_size,
                    "rows": rows,
                    "columns": cols,
                    "column_names": col_info["columns"],
                    "missing": missing_info,
                    "duplicates": dup_info,
                    "classes": class_info,
                }
            )
        except Exception as exc:  # noqa: BLE001
            errors.append({"filename": path.name, "error": str(exc)})

    return {
        "dataset_dir": str(Path(dataset_dir)),
        "total_files": len(csv_files),
        "schema_consistent": len(schema_sets) <= 1,
        "distinct_schemas": len(schema_sets),
        "files": file_profiles,
        "errors": errors,
    }
