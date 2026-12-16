import json

import pytest

from evalforge.datasets.loader import load_jsonl


def test_load_jsonl_dataset(tmp_path):
    dataset = tmp_path / "sample.jsonl"

    records = [
        {
            "id": "qa-001",
            "prompt": "What is the capital of Canada?",
            "expected_answer": "Ottawa",
            "expected_facts": ["Ottawa is Canada's capital."],
            "metadata": {"category": "geography"},
        },
        {
            "id": "qa-002",
            "prompt": "What is 2 + 2?",
            "expected_answer": "4",
        },
    ]

    dataset.write_text(
        "\n".join(json.dumps(record) for record in records),
        encoding="utf-8",
    )

    examples = load_jsonl(dataset)

    assert len(examples) == 2
    assert examples[0].id == "qa-001"
    assert examples[0].expected_answer == "Ottawa"
    assert examples[0].expected_facts == ("Ottawa is Canada's capital.",)
    assert examples[1].expected_facts == ()


def test_load_jsonl_skips_blank_lines(tmp_path):
    dataset = tmp_path / "sample.jsonl"
    dataset.write_text(
        '{"id": "qa-001", "prompt": "Test"}\n\n',
        encoding="utf-8",
    )

    assert len(load_jsonl(dataset)) == 1


def test_load_jsonl_rejects_invalid_json(tmp_path):
    dataset = tmp_path / "invalid.jsonl"
    dataset.write_text("{invalid json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_jsonl(dataset)


def test_load_jsonl_rejects_duplicate_ids(tmp_path):
    dataset = tmp_path / "duplicates.jsonl"
    dataset.write_text(
        '{"id": "same", "prompt": "First"}\n{"id": "same", "prompt": "Second"}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate example id"):
        load_jsonl(dataset)


def test_load_jsonl_rejects_missing_prompt(tmp_path):
    dataset = tmp_path / "missing.jsonl"
    dataset.write_text('{"id": "qa-001"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="prompt"):
        load_jsonl(dataset)


def test_load_jsonl_rejects_empty_dataset(tmp_path):
    dataset = tmp_path / "empty.jsonl"
    dataset.write_text("\n  \n", encoding="utf-8")

    with pytest.raises(ValueError, match="no examples"):
        load_jsonl(dataset)
