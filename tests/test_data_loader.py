"""Unit tests for src/data_loader.py using synthetic temporary CSV files."""

from pathlib import Path

import pytest

from src.data_loader import (
    analyze_duplicates,
    analyze_missing_values,
    count_rows_and_columns,
    discover_csv_files,
    identify_label_column,
    inspect_columns,
    profile_dataset,
    read_csv_safe,
    summarize_class_distribution,
)


def _write_csv(path: Path, content: str, encoding: str = "utf-8") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding=encoding)
    return path


def test_discover_csv_files_recursive(tmp_path: Path) -> None:
    _write_csv(tmp_path / "a.csv", "col1,Label\n1,BENIGN\n")
    _write_csv(tmp_path / "nested" / "b.csv", "col1,Label\n2,ATTACK\n")
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")

    found = discover_csv_files(tmp_path)
    assert [p.name for p in found] == ["a.csv", "b.csv"]


def test_discover_csv_files_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_csv_files(tmp_path / "nonexistent")


def test_read_csv_safe_strips_columns_and_handles_latin1(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "latin1.csv",
        " Flow Duration , Label \n100,BENIGN\n200,DDoS\n",
        encoding="latin-1",
    )
    df = read_csv_safe(csv_path, strip_columns=True)
    assert list(df.columns) == ["Flow Duration", "Label"]
    assert len(df) == 2


def test_inspect_columns_and_counts(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "sample.csv",
        " A , B , Label \n1,2.5,BENIGN\n3,4.5,PortScan\n",
    )
    info = inspect_columns(csv_path)
    assert info["raw_columns"] == [" A ", " B ", " Label "]
    assert info["columns"] == ["A", "B", "Label"]
    assert info["num_columns"] == 3

    rows, cols = count_rows_and_columns(csv_path, chunksize=1)
    assert (rows, cols) == (2, 3)


def test_analyze_missing_values(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "missing.csv",
        "A,B,Label\n1,,BENIGN\n,2.0,BENIGN\n3,4.0,DDoS\n",
    )
    result = analyze_missing_values(csv_path, chunksize=2)
    assert result["total_rows"] == 3
    assert result["total_missing"] == 2
    assert result["missing_by_column"] == {"A": 1, "B": 1}


def test_analyze_duplicates_exact_and_sampled(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "dups.csv",
        "A,B,Label\n1,2,BENIGN\n1,2,BENIGN\n3,4,DDoS\n",
    )
    exact = analyze_duplicates(csv_path, sample_size=None)
    assert exact["mode"] == "exact_per_file"
    assert exact["rows_evaluated"] == 3
    assert exact["duplicate_rows"] == 1

    sampled = analyze_duplicates(csv_path, sample_size=2, random_state=42)
    assert sampled["mode"] == "sampled"
    assert sampled["rows_evaluated"] == 2


def test_identify_label_column_and_class_distribution(tmp_path: Path) -> None:
    assert identify_label_column(["Flow", " Label "]) == "Label"
    assert identify_label_column(["Flow", "Target"]) is None

    csv_path = _write_csv(
        tmp_path / "labels.csv",
        "A, Label \n1, BENIGN \n2,BENIGN\n3, DDoS \n",
    )
    dist = summarize_class_distribution(csv_path, chunksize=2)
    assert dist["label_column"] == "Label"
    assert dist["total_rows"] == 3
    assert dist["num_classes"] == 2
    assert dist["distribution"]["BENIGN"]["count"] == 2
    assert dist["distribution"]["DDoS"]["count"] == 1


def test_profile_dataset_reports_inconsistent_schemas(tmp_path: Path) -> None:
    _write_csv(tmp_path / "f1.csv", "A,B,Label\n1,2,BENIGN\n")
    _write_csv(tmp_path / "f2.csv", "A,C,Label\n1,2,DDoS\n")

    profile = profile_dataset(tmp_path)
    assert profile["total_files"] == 2
    assert profile["schema_consistent"] is False
    assert profile["distinct_schemas"] == 2
    assert profile["errors"] == []


def test_missing_label_column_raises(tmp_path: Path) -> None:
    csv_path = _write_csv(tmp_path / "nolabel.csv", "A,B\n1,2\n")
    with pytest.raises(ValueError, match="label column"):
        summarize_class_distribution(csv_path)
