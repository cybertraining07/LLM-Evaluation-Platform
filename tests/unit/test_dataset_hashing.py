import hashlib

import pytest

from evalforge.datasets.hashing import calculate_sha256


def test_calculate_sha256(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("EvalForge dataset", encoding="utf-8")

    expected = hashlib.sha256(b"EvalForge dataset").hexdigest()

    assert calculate_sha256(file_path) == expected


def test_calculate_sha256_missing_file(tmp_path):
    file_path = tmp_path / "missing.txt"

    with pytest.raises(FileNotFoundError):
        calculate_sha256(file_path)


def test_calculate_sha256_changes_when_file_changes(tmp_path):
    file_path = tmp_path / "sample.txt"

    file_path.write_text("First version", encoding="utf-8")
    first_hash = calculate_sha256(file_path)

    file_path.write_text("Second version", encoding="utf-8")
    second_hash = calculate_sha256(file_path)

    assert first_hash != second_hash
