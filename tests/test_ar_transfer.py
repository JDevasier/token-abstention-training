"""Cross-task AR metrics preserve raw structure and task-specific answer scoring."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_ar_transfer import batches, format_prompt, score_records
from eval_null_transfer import Example


def test_recovered_answer_does_not_repair_structure():
    records = [{
        "gold": {"answer": ["The red car", "red car"]},
        "raw": '{"answer":"red car",}', "pred": {"answer": "red car"},
    }]
    metrics = score_records(records, "squad")
    assert metrics["structure_validity"] == 0
    assert metrics["field_completeness"] == 0
    assert metrics["schema_compliance"] == 0
    assert metrics["positive_exact"] == 100
    assert metrics["positive_f1"] == 100


def test_empty_qa_and_missing_key_have_different_structure():
    records = [
        {"gold": {"answer": []}, "raw": '{"answer":""}', "pred": {}},
        {"gold": {"answer": []}, "raw": '{}', "pred": {}},
    ]
    metrics = score_records(records, "squad")
    assert metrics["false_fill"] == 0
    assert metrics["exact"] == 100
    assert metrics["schema_compliance"] == 50


def test_event_extraction_scores_only_single_fillers():
    records = [{
        "gold": {"Agent": ["Alice", "Bob"], "Place": ["home"], "Time": []},
        "raw": '{"Agent":"Alice","Place":"home","Time":"today"}',
        "pred": {"Agent": "Alice", "Place": "home", "Time": "today"},
    }]
    metrics = score_records(records, "wikievents")
    assert metrics["positive_exact"] == 100
    assert metrics["false_fill"] == 100
    assert metrics["schema_compliance"] == 100
    assert metrics["present_slots"] == 2


def test_prompt_uses_schema_without_gold_values():
    row = Example("id", "group", "source", "Task instructions", {"Place": ["SECRET"], "Agent": []})
    prompt = format_prompt(row)
    assert '"Agent": "", "Place": ""' in prompt
    assert "SECRET" not in prompt


def test_token_budget_keeps_long_examples():
    inputs = [(str(n), list(range(n))) for n in (5, 2, 3, 9)]
    grouped = list(batches(inputs, size=3, token_budget=8))
    assert [[row for row, _ in batch] for batch in grouped] == [["2", "3"], ["5"], ["9"]]
