"""Load frame-semantic parsing data (Devasier et al. `os_*.pkl` splits).

The pickles are pandas DataFrames with columns
    ['target', 'text', 'tokens', 'lu', 'frame', 'fe']
where
    target : [start_char, end_char] of the frame-evoking target span
    text   : the raw sentence string
    frame  : the gold frame name
    fe     : list of [fe_name, start_char, end_char] gold frame-element spans

See the Devasier et al. (2025) release (create-prompts-from-descriptions.ipynb).
"""

from __future__ import annotations

import pickle
import random
from dataclasses import dataclass


@dataclass
class FEAnnotation:
    name: str
    start: int
    end: int
    text: str


@dataclass
class Example:
    text: str
    target: tuple[int, int]
    frame: str
    fes: list[FEAnnotation]
    idx: int

    def highlighted(self, marker: str = "**") -> str:
        """Sentence with the target span wrapped in `marker` (matches Devasier prompts)."""
        t0, t1 = self.target
        return f"{self.text[:t0]}{marker}{self.text[t0:t1]}{marker}{self.text[t1:]}"


def subsample(examples: list, limit: int | None, seed: int = 0) -> list:
    """Return a random `limit`-sized subset of `examples`, reproducible for a given `seed`.

    Selection is random (not the first N) so a `--limit` run is representative of the split;
    the chosen items are returned in their original order for readable, stable output. Returns
    the list unchanged when `limit` is None or >= len(examples).
    """
    if limit is None or limit >= len(examples):
        return examples
    idx = sorted(random.Random(seed).sample(range(len(examples)), limit))
    return [examples[i] for i in idx]


def load_examples(pkl_path: str, drop_empty: bool = True) -> list[Example]:
    """Load a split into `Example`s. If `drop_empty`, skip sentences with no gold FEs
    (matching the Devasier setup, which requires len(frame_elements) > 0)."""
    with open(pkl_path, "rb") as f:
        df = pickle.load(f)

    examples: list[Example] = []
    for idx, row in df.iterrows():
        text = row["text"]
        fes = [
            FEAnnotation(name=fe[0], start=fe[1], end=fe[2], text=text[fe[1] : fe[2]])
            for fe in row["fe"]
        ]
        if drop_empty and not fes:
            continue
        examples.append(
            Example(
                text=text,
                target=(int(row["target"][0]), int(row["target"][1])),
                frame=row["frame"],
                fes=fes,
                idx=int(idx) if not isinstance(idx, tuple) else len(examples),
            )
        )
    return examples
