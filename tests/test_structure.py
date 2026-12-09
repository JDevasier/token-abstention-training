"""Structural metrics must score raw generation before extraction or repair."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_structure_adherence import response_json, score_response, score_run


@pytest.mark.parametrize("text, expected", [
    ('{"Cause":"rain","Time":""}', (True, 2, True)),
    ('{"Cause":"rain"}', (True, 1, False)),
    ('{"Cause":"rain","Time":"","Extra":"x"}', (True, 2, False)),
    ('{"Cause":"rain","Cause":"snow","Time":""}', (True, 1, False)),
    ('{"Cause":null,"Time":""}', (True, 1, False)),
    ('{"Cause":"heavy "rain"","Time":""}', (False, 0, False)),
    ('{"Cause":NaN,"Time":""}', (False, 0, False)),
    ('[]', (True, 0, False)),
])
def test_strict_structure(text, expected):
    assert score_response(text, {"Cause", "Time"}) == expected


def test_ar_scoring_preserves_missing_fields(tmp_path):
    class Provider:
        def fe_names(self, frame):
            return ["Cause", "Time"]

    path = tmp_path / "ar.jsonl"
    summary = {"__summary__": {"format": "json_complete", "n": 1}}
    row = {
        "idx": 1, "frame": "Test", "gold": {"Cause": "rain"},
        "pred": {"Cause": "rain", "Time": ""},
        "raw": '```json\n{"Cause":"rain"}\n```',
    }
    path.write_text(json.dumps(summary) + "\n" + json.dumps(row) + "\n")
    _, metrics = score_run(path, Provider(), "raw")
    assert metrics["structure_validity"] == 100
    assert metrics["field_completeness"] == 50
    assert metrics["schema_compliance"] == 0


def test_fence_extraction_keeps_invalid_json():
    assert response_json('```json\n{"Cause":"rain",}\n```') == '{"Cause":"rain",}'
