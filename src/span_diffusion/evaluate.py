"""Frame-element identification metrics.

An FE prediction is (fe_name, span_text). We score against gold (fe_name, span_text) with
two matching criteria:
  exact   : predicted span string == gold span string (after whitespace normalization)
  partial : proportional token-overlap F1 (SQuAD-style multiset token F1 per matched FE,
            aggregated as soft micro-averaged F1 across all predicted and gold FEs)

Reported micro-averaged over all examples: precision, recall, F1. Also structural
diagnostics: valid-JSON rate and out-of-inventory ("hallucinated") FE-key rate.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def _toks(s: str) -> set[str]:
    return set(_norm(s).split())


def _token_f1(pred_s: str, gold_s: str) -> float:
    pt = _norm(pred_s).split()
    gt = _norm(gold_s).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    common = sum((Counter(pt) & Counter(gt)).values())
    return 2.0 * common / (len(pt) + len(gt))


@dataclass
class Counts:
    tp: float = 0.0
    fp: float = 0.0
    fn: float = 0.0

    def prf(self) -> dict[str, float]:
        p = self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0
        r = self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        return {"precision": p, "recall": r, "f1": f, **self.__dict__}


@dataclass
class EvalResult:
    exact: dict = field(default_factory=dict)
    partial: dict = field(default_factory=dict)
    n_examples: int = 0
    valid_json_rate: float = 0.0
    hallucinated_fe_rate: float = 0.0  # predicted keys not in the frame's FE inventory


def score(
    predictions: list[dict[str, str]],
    gold: list[dict[str, str]],
    inventories: list[set[str]] | None = None,
) -> EvalResult:
    """predictions/gold: parallel lists of {fe_name: span}. inventories: optional per-example
    set of valid FE names for the frame (to compute the hallucination rate)."""
    exact = Counts()
    partial = Counts()
    n_valid = 0
    n_pred_keys = 0
    n_halluc = 0

    for i, (pred, g) in enumerate(zip(predictions, gold)):
        n_valid += 1 if pred is not None else 0
        pred = pred or {}

        inv = inventories[i] if inventories else None
        for k in pred:
            n_pred_keys += 1
            if inv is not None and k not in inv:
                n_halluc += 1

        # Exact: match on (key, normalized span)
        gold_pairs = {(k, _norm(v)) for k, v in g.items()}
        pred_pairs = {(k, _norm(v)) for k, v in pred.items()}
        exact.tp += len(gold_pairs & pred_pairs)
        exact.fp += len(pred_pairs - gold_pairs)
        exact.fn += len(gold_pairs - pred_pairs)

        # Partial: soft micro-averaged proportional token-overlap F1 per matched FE
        for k, v in pred.items():
            if k in g:
                c = _token_f1(v, g[k])
                partial.tp += c
                partial.fp += 1.0 - c
                partial.fn += 1.0 - c
            else:
                partial.fp += 1.0
        for k in g:
            if k not in pred:
                partial.fn += 1.0

    n = len(gold)
    return EvalResult(
        exact=exact.prf(),
        partial=partial.prf(),
        n_examples=n,
        valid_json_rate=n_valid / n if n else 0.0,
        hallucinated_fe_rate=n_halluc / n_pred_keys if n_pred_keys else 0.0,
    )
