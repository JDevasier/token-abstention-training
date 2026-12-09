"""Build the JSON infilling template and parse filled outputs.

The task (frame-element identification) is posed as *infilling*: the assistant turn is a
JSON object whose KEYS (frame-element names) and structural tokens are given, and whose
VALUES are runs of the diffusion model's mask token. The MDLM fills only the masked value
positions with full bidirectional context.

Design knobs:
  key_set : which FE names become keys
      "gold" - only the gold FEs present (oracle keys; isolates span-filling)
      "core" / "all" - the frame's core / full FE inventory (model must also decide
                        which FEs are absent -> exercises the null problem)
  budget  : mask tokens allocated per value
      "oracle" - exactly the gold span's token length (upper bound; no null problem)
      <int>    - fixed budget B per value (over-allocation; needs a null fix)
"""

from __future__ import annotations

import json
import random
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass

# Devasier et al. (2025) json-existing prompt (from their release:
# zeroshot-fewshot-notebooks/json-existing/create-prompts-from-descriptions.ipynb).
PROMPT_TEMPLATE = """### Task:
You are given a sentence and a frame with its associated frame elements and sometimes examples. Your task is to label the frame elements in the sentence using JSON. Keys should only be one of the defined frame elements. Do not make up your own frame elements, and do not remove or change the input in any way. Identify the frame elements based on the highlighted target word.

### Frame Information:
{frame_info}

### Notes:
- Return the tagged sentence in a ```json ``` block.
- The keys in the JSON object should be the frame elements, and the values should be the exact text spans from the sentence that correspond to those frame elements.
- Texts must not overlap.
- Do not add any other frame elements (json keys) to the output.

### Input:
{input_sentence}
"""


@dataclass
class MaskPlan:
    """A concrete infilling template for one example."""

    keys: list[str]  # ordered FE names used as JSON keys
    budgets: list[int]  # mask tokens allocated to each key's value
    skeleton: str  # assistant-turn string with mask_token runs in the values
    gold: dict[str, str]  # gold FE name -> span text (for evaluation)

    @property
    def total_masks(self) -> int:
        return sum(self.budgets)


def _n_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def select_keys(
    key_set: str,
    gold: dict[str, str],
    inventory_names: list[str] | None = None,
) -> list[str]:
    """Return deterministically sorted FE keys for a template, with no gold-presence leakage.

    Always sorts alphabetically by key name so present FEs are never grouped before absent FEs.
    Under 'core'/'all', keys come strictly from `inventory_names` (never peeking at `gold`).
    """
    if key_set == "gold":
        return sorted(gold)
    if key_set in ("core", "all"):
        if inventory_names is None:
            raise ValueError(f"inventory_names is required for key_set={key_set!r}")
        return sorted(set(inventory_names))
    raise ValueError(f"unknown key_set {key_set!r}")


def build_mask_plan(
    tokenizer,
    gold_fes: dict[str, str],
    keys: list[str],
    budget,
    text: str,
    min_budget: int = 1,
    fence: bool = True,
    mode: str = "quote",
) -> MaskPlan:
    """Construct the masked JSON skeleton for one example.

    gold_fes : gold {fe_name: span_text} (span text may be "" for keys known-absent)
    keys     : ordered FE names to include as JSON keys
    budget   : "oracle" or an int; oracle uses the gold span's token length
    mode     : "quote"      -> masks live INSIDE the value quotes: `"k": "<M>xN"`
                              (Methods 1/8; recover via reconstruct_from_masks)
               "whitespace" -> masks are UNQUOTED after the colon: `"k": <M>xN`
                              (whitespace mode; the model emits its own `"value"` then pads with
                               spaces, so the closing quote position IS the length decision
                               and the result stays valid JSON; recover via parse_json_block)
    """
    mask = tokenizer.mask_token
    budgets: list[int] = []
    for k in keys:
        if budget == "oracle":
            span = gold_fes.get(k, "")
            n = max(min_budget, _n_tokens(tokenizer, span)) if span else min_budget
            if mode == "whitespace" and span:
                # Whitespace-mode masks are unquoted: the model must emit its own opening/closing
                # `"` around real content (each tokenizes standalone, e.g. "card" -> `"`,
                # `card`, `"`), so oracle needs +2 beyond the bare content length. An absent
                # FE (span == "") doesn't need this: `""` and bare `null` are each 1 token.
                n += 2
        elif isinstance(budget, dict):
            n = max(min_budget, int(budget[k]))
        else:
            n = int(budget)
        budgets.append(n)

    if mode == "quote":
        parts = [f'{json.dumps(k)}: "{mask * n}"' for k, n in zip(keys, budgets)]
    elif mode == "whitespace":
        parts = [f"{json.dumps(k)}: {mask * n}" for k, n in zip(keys, budgets)]
    else:
        raise ValueError(f"unknown mode {mode!r}")
    body = "{" + ", ".join(parts) + "}"
    skeleton = f"```json\n{body}\n```" if fence else body

    return MaskPlan(keys=keys, budgets=budgets, skeleton=skeleton, gold=dict(gold_fes))


def reconstruct_from_masks(
    tokenizer,
    input_ids: list[int],
    out_ids: list[int],
    keys: list[str],
    budgets: list[int],
    extra_stop_ids: tuple[int, ...] = (),
    skip_ids: tuple[int, ...] = (),
) -> dict[str, str]:
    """Recover {fe_name: span} by reading the filled tokens at each key's mask positions.

    This is exact and robust: the JSON keys/structure are fixed context, and the mask
    positions appear in key order, so we slice the output at those positions per key.
    Tokens in `skip_ids` (e.g. a learned `<null>` token) are dropped anywhere in the slot
    (equivalent to replacing them with ""), supporting both trailing and interior `<null>`s.
    Tokens in `stop` (eos/pad/mask plus any `extra_stop_ids`) truncate the rest of the slot.
    Empty values are dropped (null-by-emptiness). Preferred over regex parsing because the
    prompt text itself contains a literal ```json fence.
    """
    mask_id = tokenizer.mask_token_id
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    skip = {t for t in skip_ids if t is not None}
    stop = {t for t in (eos_id, pad_id, mask_id, *extra_stop_ids) if t is not None} - skip

    positions = [i for i, t in enumerate(input_ids) if t == mask_id]
    if len(positions) != sum(budgets):
        return {}  # tokenization didn't line up; caller falls back to parse_filled

    out: dict[str, str] = {}
    cursor = 0
    for key, b in zip(keys, budgets):
        group = positions[cursor : cursor + b]
        cursor += b
        toks = []
        for p in group:
            tid = out_ids[p]
            if tid in skip:
                continue
            if tid in stop:
                break
            toks.append(tid)
        val = tokenizer.decode(toks, skip_special_tokens=True).strip()
        if val:
            out[key] = val
    return out


def reconstruct_freeform(
    tokenizer,
    input_ids: list[int],
    out_ids: list[int],
    keys: list[str],
    budgets: list[int],
) -> dict[str, str]:
    """Recover {fe_name: span} for whitespace mode (`--null-fix whitespace`) by decoding each key's own
    mask-run window independently, the same positional slicing as `reconstruct_from_masks`.

    Unlike `parse_filled` (which runs `json.loads` on the *whole* rendered object), this can't let
    one key's malformed quote placement destroy every other key's read-out — each slot is decoded
    and trimmed on its own. The model owns its own quoting in this mode (masks are unquoted), so
    per slot we: decode the raw tokens, strip a matching (or truncated) pair of surrounding `"`,
    and treat a bare `null` or empty result as absent (dropped, same null-by-emptiness convention
    as `reconstruct_from_masks`/`parse_filled`).
    """
    mask_id = tokenizer.mask_token_id
    positions = [i for i, t in enumerate(input_ids) if t == mask_id]
    if len(positions) != sum(budgets):
        return {}  # tokenization didn't line up; caller falls back to parse_filled

    out: dict[str, str] = {}
    cursor = 0
    for key, b in zip(keys, budgets):
        group = positions[cursor : cursor + b]
        cursor += b
        toks = [out_ids[p] for p in group]
        text = tokenizer.decode(toks, skip_special_tokens=True).strip()
        if text.startswith('"'):
            end_q = text.find('"', 1)
            text = text[1:end_q].strip() if end_q != -1 else text[1:].strip()
        if text and text.lower() != "null":
            out[key] = text
    return out


def padding_diagnostics(
    tokenizer,
    input_ids: list[int],
    out_ids: list[int],
    keys: list[str],
    budgets: list[int],
    extra_stop_ids: tuple[int, ...] = (),
    skip_ids: tuple[int, ...] = (),
) -> list[dict]:
    """Per-slot diagnostics for the fixed-budget (over-allocate + pad) setting.

    For each key's mask run, reports:
      budget           : masks allocated
      used             : kept content tokens (when `skip_ids` is set, all non-pad tokens in
                         the slot; otherwise tokens before the first pad/stop token)
      content_after_pad: True if a non-pad token appears AFTER the first pad within the
                         run (truncation failure for the pad baseline; interior-`<null>` usage rate
                         for TAT when `<null>` is skipped instead of truncating)
      saturated        : True if no pad appeared in the whole run -> the budget likely
                         clipped a longer intended span (under-allocation)
    Meaningless for `budget == "oracle"` (there is nothing to pad); call only for fixed N.
    """
    mask_id = tokenizer.mask_token_id
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    skip = {t for t in skip_ids if t is not None}
    pads = {t for t in (eos_id, pad_id, mask_id, *extra_stop_ids, *skip) if t is not None}

    positions = [i for i, t in enumerate(input_ids) if t == mask_id]
    diags: list[dict] = []
    if len(positions) != sum(budgets):
        return diags

    cursor = 0
    for key, b in zip(keys, budgets):
        group = [out_ids[p] for p in positions[cursor : cursor + b]]
        cursor += b
        first_pad = next((i for i, t in enumerate(group) if t in pads), None)
        if first_pad is None:
            used, saturated, gap = b, True, False
        else:
            saturated = False
            gap = any(t not in pads for t in group[first_pad + 1 :])
            if skip:
                used = sum(t not in pads for t in group)
            else:
                used = first_pad
        diags.append(
            {
                "key": key,
                "budget": b,
                "used": used,
                "content_after_pad": gap,
                "saturated": saturated,
            }
        )
    return diags


_JSON_BLOCK = re.compile(r"```json\s*(.*?)\s*```", re.DOTALL)


def parse_filled(
    text: str,
    tokenizer=None,
    pad_tokens: tuple[str, ...] = (),
) -> dict[str, str]:
    """Extract {fe_name: span} from a filled assistant turn.

    Strips any leftover mask/pad tokens (used by fixed-budget variants where a value
    is over-allocated and padded). A value that is empty after stripping is treated as
    absent and dropped, which realizes null-by-emptiness.
    """
    strip = list(pad_tokens)
    if tokenizer is not None:
        for tok in (
            getattr(tokenizer, "mask_token", None),
            getattr(tokenizer, "eos_token", None),
            getattr(tokenizer, "pad_token", None),
        ):
            if tok:
                strip.append(tok)

    blocks = _JSON_BLOCK.findall(text)
    raw = blocks[-1] if blocks else text  # last block = the assistant turn (prompt has an empty one)

    def _clean_val(v):
        if not isinstance(v, str):
            return "" if v is None else str(v)
        for tok in strip:
            v = v.replace(tok, "")
        return v.strip()

    out: dict[str, str] = {}
    try:
        obj = json.loads(raw)
    except Exception:
        obj = _loads_lenient(raw, strip)
    if isinstance(obj, dict):
        for k, v in obj.items():
            cv = _clean_val(v)
            if cv:
                out[k] = cv
    return out


def _loads_lenient(raw: str, strip: list[str]) -> dict:
    """Best-effort recovery when the filled JSON is malformed (common with padding).

    Pulls "key": "value" pairs by regex after removing pad/mask tokens.
    """
    for tok in strip:
        raw = raw.replace(tok, "")
    pairs = re.findall(r'"([^"]+)"\s*:\s*"([^"]*)"', raw)
    return {k: v for k, v in pairs}


def _place_slot_nulls(
    span_ids: list[int],
    budget: int,
    null_token_id: int,
    interior_null_prob: float = 0.0,
    contiguous_prob: float = 0.5,
    rng: random.Random | None = None,
) -> list[int]:
    """Pad `span_ids` to `budget` with `null_token_id`.

    Default (probability 1 - interior_null_prob): all surplus `<null>`s trail at the end.
    With probability `interior_null_prob` (for multi-token spans with surplus): keep trailing
    `<null>`s when surplus >= 2 and place the remaining interior `<null>`s between span tokens
    (anchored so span_ids[0] stays at index 0), split between a single contiguous interior block
    (`contiguous_prob`) and randomly scattered interior positions (`1 - contiguous_prob`).
    """
    span_ids = span_ids[:budget]
    L = len(span_ids)
    m = budget - L
    if L < 2 or m <= 0 or interior_null_prob <= 0.0:
        return span_ids + [null_token_id] * m

    r = rng if rng is not None else random
    if r.random() >= interior_null_prob:
        return span_ids + [null_token_id] * m

    # Keep at least one trailing <null> whenever surplus >= 2; if m == 1, put it inside.
    m_in = r.randint(1, m - 1) if m >= 2 else 1
    m_trail = m - m_in

    if r.random() < contiguous_prob:
        split = r.randint(1, L - 1)
        return (
            span_ids[:split]
            + [null_token_id] * m_in
            + span_ids[split:]
            + [null_token_id] * m_trail
        )

    # Scattered interior: keep span_ids[0] at pos 0 and span_ids[-1] right before trailing nulls.
    inner_len = L + m_in
    null_pos = set(r.sample(range(1, inner_len - 1), m_in))
    inner: list[int] = []
    it = iter(span_ids)
    for idx in range(inner_len):
        inner.append(null_token_id if idx in null_pos else next(it))
    return inner + [null_token_id] * m_trail


def build_training_target(
    tokenizer,
    plan: MaskPlan,
    input_ids: list[int],
    null_token_id: int,
    interior_null_prob: float = 0.0,
    contiguous_prob: float = 0.5,
    rng: random.Random | None = None,
) -> list[int]:
    """TAT SFT label: the fully-filled sequence for a fixed-N skeleton.

    Copies `input_ids` and, at each key's mask run, writes the gold span's tokens padded with
    `null_token_id` (mostly trailing, plus optional interior `<null>` augmentation via
    `interior_null_prob` / `contiguous_prob` to support outside-in decoding). Absent-FE slots
    (gold value "") become all-`<null>`. Non-mask positions are unchanged (given context).
    """
    mask_id = tokenizer.mask_token_id
    positions = [i for i, t in enumerate(input_ids) if t == mask_id]
    assert len(positions) == plan.total_masks, "mask count != planned budget"

    labels = list(input_ids)
    cursor = 0
    for key, b in zip(plan.keys, plan.budgets):
        group = positions[cursor : cursor + b]
        cursor += b
        span = plan.gold.get(key, "")
        span_ids = (
            tokenizer.encode(span, add_special_tokens=False) if span else []
        )
        slot_ids = _place_slot_nulls(
            span_ids,
            b,
            null_token_id,
            interior_null_prob=interior_null_prob,
            contiguous_prob=contiguous_prob,
            rng=rng,
        )
        for pos, tok_id in zip(group, slot_ids):
            labels[pos] = tok_id
    return labels


def build_whitespace_training_target(
    tokenizer,
    plan: MaskPlan,
    input_ids: list[int],
) -> list[int]:
    """Unquoted JSON SFT label (Baseline B): no special `<|null|>` token added.

    Inside each unquoted value slot (`"k": <M>xN`), present spans are encoded as
    `"span"` padded on the right with single-space tokens (`" "`), and absent slots
    are encoded as bare `null` padded on the right with single-space tokens. Because
    JSON ignores trailing whitespace before `,`/`}`, every filled target is valid JSON
    and round-trips through `reconstruct_freeform`.
    """
    mask_id = tokenizer.mask_token_id
    positions = [i for i, t in enumerate(input_ids) if t == mask_id]
    assert len(positions) == plan.total_masks, "mask count != planned budget"

    space_ids = tokenizer.encode(" ", add_special_tokens=False)
    quote_ids = tokenizer.encode('"', add_special_tokens=False)
    null_lit_ids = tokenizer.encode("null", add_special_tokens=False)
    assert len(quote_ids) >= 1 and len(null_lit_ids) >= 1
    space_id = space_ids[0] if space_ids else tokenizer.pad_token_id
    q_id = quote_ids[0]

    labels = list(input_ids)
    cursor = 0
    for key, b in zip(plan.keys, plan.budgets):
        group = positions[cursor : cursor + b]
        cursor += b
        span = plan.gold.get(key, "")
        if span:
            span_ids = tokenizer.encode(span, add_special_tokens=False)
            if b >= 2:
                inner = span_ids[: b - 2]
                content = [q_id] + inner + [q_id]
            else:
                content = span_ids[:b]
        else:
            content = null_lit_ids[:b]
        slot_ids = content + [space_id] * max(0, b - len(content))
        for pos, tok_id in zip(group, slot_ids[:b]):
            labels[pos] = tok_id
    return labels


@dataclass
class FEPriors:
    """Empirical per-(frame, FE) token-length medians and presence rates from training data."""

    len_by_frame_fe: dict[tuple[str, str], int]
    len_by_fe: dict[str, int]
    global_len: int
    presence_rate: dict[tuple[str, str], float]

    def budget_for(self, frame: str, fe_name: str) -> int:
        if (frame, fe_name) in self.len_by_frame_fe:
            return self.len_by_frame_fe[(frame, fe_name)]
        if fe_name in self.len_by_fe:
            return self.len_by_fe[fe_name]
        return self.global_len

    def freq_for(self, frame: str, fe_name: str) -> float:
        return self.presence_rate.get((frame, fe_name), 0.0)


def compute_fe_priors(examples, tokenizer) -> FEPriors:
    """Estimate median span token length and presence probability per (frame, FE)."""
    frame_counts: dict[str, int] = defaultdict(int)
    fe_counts: dict[tuple[str, str], int] = defaultdict(int)
    lens_ff: dict[tuple[str, str], list[int]] = defaultdict(list)
    lens_f: dict[str, list[int]] = defaultdict(list)
    all_lens: list[int] = []

    for ex in examples:
        frame_counts[ex.frame] += 1
        seen_in_ex: set[str] = set()
        for fe in ex.fes:
            if fe.name in seen_in_ex:
                continue
            seen_in_ex.add(fe.name)
            fe_counts[(ex.frame, fe.name)] += 1
            n_tok = max(1, _n_tokens(tokenizer, fe.text))
            lens_ff[(ex.frame, fe.name)].append(n_tok)
            lens_f[fe.name].append(n_tok)
            all_lens.append(n_tok)

    def _med(vals: list[int]) -> int:
        return max(1, int(round(statistics.median(vals))))

    len_by_frame_fe = {k: _med(v) for k, v in lens_ff.items()}
    len_by_fe = {k: _med(v) for k, v in lens_f.items()}
    global_len = _med(all_lens) if all_lens else 2
    presence_rate = {
        (fr, fe): cnt / frame_counts[fr]
        for (fr, fe), cnt in fe_counts.items()
        if frame_counts[fr] > 0
    }
    return FEPriors(
        len_by_frame_fe=len_by_frame_fe,
        len_by_fe=len_by_fe,
        global_len=global_len,
        presence_rate=presence_rate,
    )
