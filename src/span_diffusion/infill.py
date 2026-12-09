"""Constrained masked-diffusion infilling (copy-constrained decoding).

A single-block adaptation of dllm's `MDLMSampler.infill` (references/dllm/dllm/core/samplers/
mdlm.py) that adds a **per-example allowed-token mask** over the vocabulary, applied to logits
before argmax at every masked position. For frame-element span slots the allowed set is
`{token ids appearing in the input sentence} ∪ {terminators}` — the copy constraint — so the
model can only emit sentence tokens or a terminator, never an invented word.

Single-block only (block_size >= sequence length), which is how the experiments use infilling so
that `steps` is a clean global knob (1 = all-at-once, = #masks = one-token-per-step). For the
unconstrained case use dllm's stock `MDLMSampler.infill` instead.

GPU/model code — not exercised by the CPU test suite; kept faithful to the dllm reference.
"""

from __future__ import annotations


def build_allowed_ids(
    tokenizer,
    sentence: str,
    extra_ids: tuple[int, ...] = (),
    extra_literals: tuple[str, ...] = (),
) -> set[int]:
    """Copy-constraint allowed set: every token id that appears when the sentence is tokenized,
    plus terminators (eos/pad and any `extra_ids`, e.g. a `<null>` token). We add tokenizations
    of the sentence both bare and space-prefixed so BPE word-boundary variants are covered.

    `extra_literals` (e.g. `('"', ',', 'null')` for whitespace mode): unlike quote mode,
    where `"` is fixed skeleton context the model never has to generate, whitespace-mode masks
    are unquoted, so the model must be able to emit its own opening/closing `"`, any in-span `,`,
    and the bare `null` literal itself under the copy constraint — none of which are guaranteed to
    appear in the sentence. Each literal is added both bare and space-prefixed, same as the
    sentence, since the token right after the fixed `": "` context is effectively space-prefixed.
    """
    ids: set[int] = set()
    for variant in (sentence, " " + sentence):
        ids.update(tokenizer(variant, add_special_tokens=False)["input_ids"])
    # Mid-sentence words only appear space-prefixed in whole-sentence BPE, but inside
    # `"Key": "<mask>..."` the first token right after `"` must be bare (no leading space).
    for word in sentence.split():
        ids.update(tokenizer(word, add_special_tokens=False)["input_ids"])
        ids.update(tokenizer(" " + word, add_special_tokens=False)["input_ids"])
    for lit in extra_literals:
        for variant in (lit, " " + lit):
            ids.update(tokenizer(variant, add_special_tokens=False)["input_ids"])
    for t in (getattr(tokenizer, "eos_token_id", None), getattr(tokenizer, "pad_token_id", None)):
        if t is not None:
            ids.add(t)
    ids.update(extra_ids)
    return ids


def constrained_infill(
    model,
    tokenizer,
    input_ids_list,
    steps: int,
    allowed_ids=None,
    forbidden_ids: tuple[int, ...] = (),
    temperature: float = 0.0,
    remasking: str = "low_confidence",
):
    """Fill the `<mask>` positions in each `input_ids_list[b]`, restricting masked-position logits
    to `allowed_ids[b]` (a set/iterable of token ids) when provided.

    Returns the filled id sequences as a list[list[int]] (same lengths as inputs).
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    from dllm.core.samplers.utils import add_gumbel_noise, get_num_transfer_tokens
    from dllm.core.schedulers import LinearAlphaScheduler

    device = model.device
    mask_id = tokenizer.mask_token_id
    eos_id = tokenizer.eos_token_id

    seqs = [torch.as_tensor(x, dtype=torch.long) for x in input_ids_list]
    B = len(seqs)
    lens = [s.numel() for s in seqs]
    T = max(lens)

    x = torch.full((B, T), eos_id, dtype=torch.long, device=device)
    attn = torch.zeros((B, T), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        x[i, : lens[i]] = s.to(device)
        attn[i, : lens[i]] = 1

    # Per-example vocab allow-mask (B, V): True = permitted. None => no constraint for that example.
    V = model.config.vocab_size if hasattr(model.config, "vocab_size") else int(x.max()) + 1
    allow = None
    if allowed_ids is not None:
        allow = torch.zeros((B, V), dtype=torch.bool, device=device)
        for b, ids in enumerate(allowed_ids):
            if ids is None:
                allow[b, :] = True
            else:
                idx = torch.as_tensor(sorted(int(t) for t in ids), device=device)
                allow[b, idx] = True
                allow[b, mask_id] = True  # mask id must stay legal internally

    block_mask = (x == mask_id)
    num_transfer = get_num_transfer_tokens(
        mask_index=block_mask, steps=steps, scheduler=LinearAlphaScheduler(), stochastic=False
    )
    eff_steps = num_transfer.size(1)

    # dllm's own MDLMSampler.infill is @torch.no_grad(); without it every forward call here
    # builds a full autograd graph that's never backward()'d, so activations across all
    # eff_steps pile up (and autograd's reference cycles dodge simple refcounting GC) until
    # the process OOMs on long-mask-count examples.
    with torch.no_grad():
        for s in range(eff_steps):
            mask_index = x == mask_id
            logits = model(x, attention_mask=attn).logits

            # Compute masking/argmax/softmax ONLY on currently masked positions in float32
            # (avoiding [B, T, V] float64 allocations that OOM on 155k-vocab models like iLLaDA).
            x0 = x.clone()
            conf = torch.full((B, T), -np.inf, dtype=torch.float32, device=device)
            b_idx, t_idx = mask_index.nonzero(as_tuple=True)
            if b_idx.numel() > 0:
                m_logits = logits[b_idx, t_idx].to(torch.float32)
                if allow is not None:
                    m_logits = m_logits.masked_fill(~allow[b_idx], float("-inf"))
                if forbidden_ids:
                    for fid in forbidden_ids:
                        m_logits[:, int(fid)] = float("-inf")
                m_x0 = torch.argmax(add_gumbel_noise(m_logits, temperature=temperature), dim=-1)
                if remasking == "low_confidence":
                    m_p = F.softmax(m_logits, dim=-1)
                    m_conf = torch.gather(m_p, -1, m_x0.unsqueeze(-1)).squeeze(-1)
                else:
                    m_conf = torch.rand((b_idx.numel(),), dtype=torch.float32, device=device)
                x0[b_idx, t_idx] = m_x0
                conf[b_idx, t_idx] = m_conf

            del logits
            transfer = torch.zeros_like(x, dtype=torch.bool)
            for b in range(B):
                k = int(num_transfer[b, s].item())
                if k > 0:
                    _, sel = torch.topk(conf[b], k=k)
                    transfer[b, sel] = True
            x[transfer] = x0[transfer]

    return [x[i, : lens[i]].tolist() for i in range(B)]


def build_candidate_spans(
    tokenizer,
    sentence: str,
    max_len: int,
) -> list[tuple[int, ...]]:
    """Enumerate all unique contiguous word substrings of `sentence` whose bare
    tokenization (matching JSON value slots right after `"`) fits within `max_len` tokens.

    Returns a sorted list of unique token-id tuples (each with 1 <= len <= max_len).
    """
    words = sentence.split()
    seen: set[tuple[int, ...]] = set()
    for i in range(len(words)):
        for j in range(i + 1, len(words) + 1):
            span = " ".join(words[i:j])
            toks = tokenizer.encode(span, add_special_tokens=False)
            if not toks:
                continue
            if len(toks) <= max_len:
                seen.add(tuple(toks))
            elif len(toks) > max_len + 2:
                # Adding more words only grows token length further.
                break
    return sorted(seen, key=lambda t: (len(t), t))


def build_span_candidate_matrix(
    cands: list[tuple[int, ...]],
    budget: int,
    pad_fill_id: int,
    allow_empty: bool = True,
):
    """Pack candidate contiguous spans into a strict-trailing `(C_tot, budget)` int64 tensor
    plus a `(C_tot,)` length tensor.

    Row 0 is the all-pad empty hypothesis `[pad_fill_id] * budget` when `allow_empty=True`.
    Each non-empty candidate `(t_0, ..., t_{L-1})` with `L <= budget` is placed left-aligned
    as `[t_0, ..., t_{L-1}, pad_fill_id, ..., pad_fill_id]`.
    """
    import torch

    rows: list[list[int]] = []
    lengths: list[int] = []
    if allow_empty:
        rows.append([pad_fill_id] * budget)
        lengths.append(0)
    for c in cands:
        if 1 <= len(c) <= budget:
            rows.append(list(c) + [pad_fill_id] * (budget - len(c)))
            lengths.append(len(c))
    if not rows:
        rows.append([pad_fill_id] * budget)
        lengths.append(0)
    return (
        torch.tensor(rows, dtype=torch.long),
        torch.tensor(lengths, dtype=torch.long),
    )


def select_span_step_proposals(
    slot_logp,
    cand_mat,
    cand_lens,
    current_tokens,
    mask_id: int,
    pad_ids: tuple[int, ...],
    score_mode: str = "joint",
):
    """Exact MAP selection over valid contiguous-span hypotheses consistent with already-unmasked
    positions in a single slot.

    Args:
      slot_logp: `(N, V)` float32 log-probabilities at the slot's `N` positions.
      cand_mat:  `(C, N)` long tensor of strict-trailing candidate token sequences
                 (trailing positions filled with `pad_ids[0]`).
      cand_lens: `(C,)` long tensor of span lengths (`0` for empty).
      current_tokens: `(N,)` long tensor of current slot token ids (`mask_id` where still masked).
      mask_id:   tokenizer mask token id.
      pad_ids:   tuple of pad/abstention token ids (`pad_ids[0]` is used in `cand_mat`).
      score_mode: `"joint"` (exact joint log-prob over span + trailing pad) or
                  `"mean_tok"` (length-normalized mean token log-prob over `0..L-1`,
                  for zero-shot gold-FE evaluation where pad tokens are uncalibrated).

    Returns:
      `(best_row, conf)` where `best_row` is `(N,)` long and `conf` is `(N,)` float32 token
      probabilities for the proposed tokens.
    """
    import torch

    N = slot_logp.size(0)
    device = slot_logp.device
    pad_fill = pad_ids[0]

    # Combine multiple pad IDs (e.g. EOS + PAD zero-shot) into pad_fill's column for scoring.
    if len(pad_ids) > 1:
        score_logp = slot_logp.clone()
        pad_idx = torch.tensor(list(pad_ids), dtype=torch.long, device=device)
        score_logp[:, pad_fill] = torch.logsumexp(slot_logp[:, pad_idx], dim=-1)
    else:
        score_logp = slot_logp

    # Filter to candidates matching all already-committed (unmasked) positions in this slot.
    committed = current_tokens != mask_id
    if committed.any():
        valid = (cand_mat[:, committed] == current_tokens[committed].unsqueeze(0)).all(dim=-1)
        if not valid.any():
            valid = torch.ones(cand_mat.size(0), dtype=torch.bool, device=device)
    else:
        valid = torch.ones(cand_mat.size(0), dtype=torch.bool, device=device)

    pos_idx = torch.arange(N, device=device).unsqueeze(0)  # (1, N)
    tok_lp = score_logp[pos_idx, cand_mat]  # (C, N)

    if score_mode == "mean_tok":
        # Score only content positions 0..L-1 normalized by L (ignore trailing pad).
        content_mask = pos_idx < cand_lens.unsqueeze(1)  # (C, N)
        denom = cand_lens.clamp(min=1).to(torch.float32)
        scores = (tok_lp * content_mask).sum(dim=-1) / denom
        scores = scores.masked_fill(cand_lens == 0, float("-inf"))
    else:
        # Exact joint log-probability across all N positions (span + trailing abstention).
        scores = tok_lp.sum(dim=-1)

    scores = scores.masked_fill(~valid, float("-inf"))
    best_i = int(torch.argmax(scores).item())
    best_row = cand_mat[best_i]
    conf = torch.exp(tok_lp[best_i])
    return best_row, conf


def span_constrained_infill(
    model,
    tokenizer,
    input_ids_list,
    slot_budgets_list: list[list[int]],
    sentences: list[str],
    steps: int,
    pad_ids: tuple[int, ...],
    allow_empty: bool = True,
    score_mode: str = "joint",
    remasking: str = "low_confidence",
):
    """Contiguous input-substring constrained masked-diffusion infilling.

    For every value slot, restricts predictions to strict-trailing sequences of exact contiguous
    word substrings of `sentences[b]` (plus all-pad empty when `allow_empty=True`).

    - At `steps == 1`: exact global MAP decoding over all valid contiguous spans + empty from a
      single forward pass (zero extra model evaluations).
    - At `steps > 1`: step-wise consistent contiguous-span unmasking — at every step `s`, each
      slot selects the highest-scoring candidate consistent with its already-unmasked positions,
      guaranteeing the valid candidate set stays non-empty and terminates on an exact contiguous
      input substring (or empty).
    """
    import numpy as np
    import torch
    import torch.nn.functional as F

    from dllm.core.samplers.utils import get_num_transfer_tokens
    from dllm.core.schedulers import LinearAlphaScheduler

    device = model.device
    mask_id = tokenizer.mask_token_id
    eos_id = tokenizer.eos_token_id
    pad_fill = pad_ids[0]

    seqs = [torch.as_tensor(x, dtype=torch.long) for x in input_ids_list]
    B = len(seqs)
    lens = [s.numel() for s in seqs]
    T = max(lens)

    x = torch.full((B, T), eos_id, dtype=torch.long, device=device)
    attn = torch.zeros((B, T), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        x[i, : lens[i]] = s.to(device)
        attn[i, : lens[i]] = 1

    # Precompute per-example slot slices and candidate span matrices on GPU (cached per budget).
    ex_slots: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
    for b in range(B):
        budgets = slot_budgets_list[b]
        max_b = max(budgets) if budgets else 0
        cands = build_candidate_spans(tokenizer, sentences[b], max_b) if max_b > 0 else []
        mat_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        mask_pos = [i for i, t in enumerate(input_ids_list[b]) if t == mask_id]
        assert len(mask_pos) == sum(budgets), "mask count != sum(slot_budgets)"
        slots_b = []
        cursor = 0
        for bud in budgets:
            if bud not in mat_cache:
                cm, cl = build_span_candidate_matrix(
                    cands, bud, pad_fill, allow_empty=allow_empty
                )
                mat_cache[bud] = (cm.to(device), cl.to(device))
            cm, cl = mat_cache[bud]
            pos_t = torch.tensor(mask_pos[cursor : cursor + bud], dtype=torch.long, device=device)
            cursor += bud
            slots_b.append((pos_t, cm, cl))
        ex_slots.append(slots_b)

    block_mask = (x == mask_id)
    num_transfer = get_num_transfer_tokens(
        mask_index=block_mask, steps=steps, scheduler=LinearAlphaScheduler(), stochastic=False
    )
    eff_steps = num_transfer.size(1)

    with torch.no_grad():
        for s in range(eff_steps):
            logits = model(x, attention_mask=attn).logits
            x0 = x.clone()
            conf = torch.full((B, T), -np.inf, dtype=torch.float32, device=device)

            for b in range(B):
                for pos_t, cm, cl in ex_slots[b]:
                    cur = x[b, pos_t]
                    slot_masked = cur == mask_id
                    if not slot_masked.any():
                        continue
                    slot_lp = F.log_softmax(logits[b, pos_t].to(torch.float32), dim=-1)
                    best_row, slot_conf = select_span_step_proposals(
                        slot_lp, cm, cl, cur, mask_id, pad_ids, score_mode=score_mode
                    )
                    x0[b, pos_t] = torch.where(slot_masked, best_row, cur)
                    if remasking == "low_confidence":
                        c_vals = slot_conf
                    else:
                        c_vals = torch.rand_like(slot_conf)
                    conf[b, pos_t] = torch.where(slot_masked, c_vals, torch.full_like(c_vals, -np.inf))

            del logits
            transfer = torch.zeros_like(x, dtype=torch.bool)
            for b in range(B):
                k = int(num_transfer[b, s].item())
                if k > 0:
                    _, sel = torch.topk(conf[b], k=k)
                    transfer[b, sel] = True
            x[transfer] = x0[transfer]

    return [x[i, : lens[i]].tolist() for i in range(B)]
