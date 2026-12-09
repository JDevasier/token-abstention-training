"""Pure-logic tests (no torch/nltk/GPU) for templates + evaluation.

Uses a tiny whitespace/punctuation tokenizer that treats the mask token as a single id,
mirroring how LLaDA registers <|mdm_mask|> as one special token. Run:  python -m pytest -q
"""

import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from span_diffusion import evaluate as ev
from span_diffusion.data import Example, FEAnnotation, subsample
from span_diffusion.templates import (
    build_mask_plan,
    build_training_target,
    build_whitespace_training_target,
    compute_fe_priors,
    reconstruct_freeform,
    reconstruct_from_masks,
    padding_diagnostics,
    parse_filled,
    select_keys,
)


class ToyTokenizer:
    """Word/punct-level tokenizer; each token string maps to a stable id."""

    mask_token = "<M>"

    def __init__(self):
        self.vocab: dict[str, int] = {}
        self.inv: dict[int, str] = {}
        for t in [self.mask_token, "<eos>", "<pad>"]:
            self._id(t)
        self.mask_token_id = self.vocab[self.mask_token]
        self.eos_token = "<eos>"
        self.eos_token_id = self.vocab["<eos>"]
        self.pad_token = "<pad>"
        self.pad_token_id = self.vocab["<pad>"]

    def _id(self, t):
        if t not in self.vocab:
            i = len(self.vocab)
            self.vocab[t] = i
            self.inv[i] = t
        return self.vocab[t]

    def _split(self, text):
        # keep the mask token intact; otherwise split on word chars / punctuation
        parts = []
        for chunk in text.split(self.mask_token):
            parts.append(("__SPLIT__", chunk))
        toks = []
        for i, (_, chunk) in enumerate(parts):
            toks += re.findall(r"\w+|[^\w\s]", chunk)
            if i != len(parts) - 1:
                toks.append(self.mask_token)
        return toks

    def encode(self, text, add_special_tokens=True):
        return [self._id(t) for t in self._split(text)]

    def decode(self, ids, skip_special_tokens=False):
        toks = [self.inv[i] for i in ids]
        if skip_special_tokens:
            toks = [t for t in toks if t not in (self.mask_token, "<eos>", "<pad>")]
        return " ".join(toks)


def test_build_mask_plan_oracle_budget():
    tok = ToyTokenizer()
    gold = {"Goods": "a brand new car", "Buyer": "Chuck"}
    keys = select_keys("gold", gold)
    assert keys == ["Buyer", "Goods"]
    plan = build_mask_plan(tok, gold, keys, "oracle", "Chuck bought a brand new car")
    # Buyer span "Chuck" -> 1 token; Goods -> 4 tokens
    assert plan.budgets == [1, 4]
    assert plan.total_masks == 5
    assert plan.skeleton.count(tok.mask_token) == 5


def test_select_keys_sorted_without_gold_leakage():
    gold = {"Seller": "Bob", "Place": "at the lot"}  # Place is non-core
    inv_all = ["Seller", "Buyer", "Goods", "Place"]
    inv_core = ["Seller", "Buyer", "Goods"]
    # Alphabetical order interleaves absent ("Buyer", "Goods") before present ("Seller")
    assert select_keys("all", gold, inv_all) == ["Buyer", "Goods", "Place", "Seller"]
    # Core key-set must not leak non-core gold FEs ("Place")
    assert select_keys("core", gold, inv_core) == ["Buyer", "Goods", "Seller"]


def test_reconstruct_from_masks_roundtrip():
    tok = ToyTokenizer()
    gold = {"Buyer": "Chuck", "Goods": "a brand new car"}
    keys = list(gold)
    plan = build_mask_plan(tok, gold, keys, "oracle", "x")
    # Simulate tokenizing the assistant skeleton and the model filling gold spans.
    input_ids = tok.encode(plan.skeleton)
    out_ids = list(input_ids)
    fills = tok.encode("Chuck") + tok.encode("a brand new car")
    mask_positions = [i for i, t in enumerate(input_ids) if t == tok.mask_token_id]
    for pos, fid in zip(mask_positions, fills):
        out_ids[pos] = fid
    rec = reconstruct_from_masks(tok, input_ids, out_ids, plan.keys, plan.budgets)
    assert rec == {"Buyer": "Chuck", "Goods": "a brand new car"}


def test_reconstruct_truncates_pad_for_fixed_budget():
    tok = ToyTokenizer()
    gold = {"Buyer": "Chuck"}
    plan = build_mask_plan(tok, gold, ["Buyer"], 5, "x")  # over-allocate 5 masks
    assert plan.budgets == [5]
    input_ids = tok.encode(plan.skeleton)
    out_ids = list(input_ids)
    fills = tok.encode("Chuck") + [tok.eos_token_id] * 4  # model pads the surplus
    positions = [i for i, t in enumerate(input_ids) if t == tok.mask_token_id]
    for pos, fid in zip(positions, fills):
        out_ids[pos] = fid
    rec = reconstruct_from_masks(tok, input_ids, out_ids, plan.keys, plan.budgets)
    assert rec == {"Buyer": "Chuck"}  # padding stripped => clean value


def _fill(tok, plan, per_key_token_lists):
    """Build input_ids from a skeleton and drop each key's token list into its mask run."""
    input_ids = tok.encode(plan.skeleton)
    out_ids = list(input_ids)
    positions = [i for i, t in enumerate(input_ids) if t == tok.mask_token_id]
    c = 0
    for k, b in zip(plan.keys, plan.budgets):
        grp = positions[c : c + b]
        c += b
        ids = per_key_token_lists[k]
        ids = ids[:b] + [tok.eos_token_id] * max(0, b - len(ids))
        for p, t in zip(grp, ids):
            out_ids[p] = t
    return input_ids, out_ids


def test_padding_diagnostics_clean_pad():
    tok = ToyTokenizer()
    plan = build_mask_plan(tok, {"Buyer": "Chuck"}, ["Buyer"], 5, "x")  # 5 masks
    ii, oo = _fill(tok, plan, {"Buyer": tok.encode("Chuck")})  # 1 content + 4 pad
    d = padding_diagnostics(tok, ii, oo, plan.keys, plan.budgets)[0]
    assert d["budget"] == 5 and d["used"] == 1
    assert d["content_after_pad"] is False and d["saturated"] is False


def test_padding_diagnostics_content_after_pad():
    tok = ToyTokenizer()
    plan = build_mask_plan(tok, {"Goods": "x"}, ["Goods"], 4, "x")
    # model emits: "a" <eos> "car" <eos>  -> content after the first pad
    seq = tok.encode("a") + [tok.eos_token_id] + tok.encode("car") + [tok.eos_token_id]
    ii, oo = _fill(tok, plan, {"Goods": seq})
    d = padding_diagnostics(tok, ii, oo, plan.keys, plan.budgets)[0]
    assert d["content_after_pad"] is True
    # reconstruction (pad baseline) silently drops "car"
    rec = reconstruct_from_masks(tok, ii, oo, plan.keys, plan.budgets)
    assert rec == {"Goods": "a"}


def test_padding_diagnostics_saturated():
    tok = ToyTokenizer()
    plan = build_mask_plan(tok, {"Goods": "x"}, ["Goods"], 3, "x")
    ii, oo = _fill(tok, plan, {"Goods": tok.encode("a big car")})  # exactly fills 3, no pad
    d = padding_diagnostics(tok, ii, oo, plan.keys, plan.budgets)[0]
    assert d["used"] == 3 and d["saturated"] is True


def test_parse_filled_json_block_and_pads():
    tok = ToyTokenizer()
    text = "```json\n{\"Buyer\": \"Chuck\", \"Goods\": \"a car<eos><eos>\"}\n```"
    out = parse_filled(text, tok)
    assert out == {"Buyer": "Chuck", "Goods": "a car"}


def test_score_exact_and_partial():
    gold = [{"Buyer": "Chuck", "Goods": "a brand new car"}]
    pred = [{"Buyer": "Chuck", "Goods": "a car"}]  # partial overlap on Goods
    inv = [{"Buyer", "Goods", "Seller"}]
    r = ev.score(pred, gold, inv)
    assert r.exact["tp"] == 1 and r.exact["fp"] == 1 and r.exact["fn"] == 1
    # Proportional token-overlap credit: "a car" vs "a brand new car" -> F1 = 2*2/(2+4) = 2/3.
    assert r.partial["tp"] == pytest.approx(1 + 2 / 3)
    assert r.partial["fp"] == pytest.approx(1 / 3) and r.partial["fn"] == pytest.approx(1 / 3)
    assert r.hallucinated_fe_rate == 0.0
    assert r.valid_json_rate == 1.0


def test_whitespace_mode_masks_unquoted():
    tok = ToyTokenizer()
    plan = build_mask_plan(tok, {"Buyer": "Chuck"}, ["Buyer"], 4, "x", mode="whitespace")
    # unquoted: `"Buyer": <M><M><M><M>` — no quote char immediately around the mask run
    assert '"Buyer": ' + tok.mask_token in plan.skeleton
    assert '"' + tok.mask_token not in plan.skeleton  # masks are NOT inside quotes


def test_reconstruct_null_token_skips_trailing_and_interior():
    tok = ToyTokenizer()
    null_id = tok._id("<NULL>")
    plan = build_mask_plan(tok, {"Goods": "x", "Seller": ""}, ["Goods", "Seller"], 7, "x")
    input_ids = tok.encode(plan.skeleton)
    out_ids = list(input_ids)
    # Goods has scattered + contiguous interior nulls AND trailing null; Seller is all-null
    goods_fills = (
        tok.encode("a")
        + [null_id]
        + tok.encode("brand")
        + [null_id, null_id]
        + tok.encode("car")
        + [null_id]
    )
    fills = goods_fills + [null_id] * 7
    pos = [i for i, t in enumerate(input_ids) if t == tok.mask_token_id]
    for p, f in zip(pos, fills):
        out_ids[p] = f
    rec = reconstruct_from_masks(tok, input_ids, out_ids, plan.keys, plan.budgets,
                                 skip_ids=(null_id,))
    assert rec == {"Goods": "a brand car"}  # Seller dropped; interior nulls stripped like ""
    diags = padding_diagnostics(tok, input_ids, out_ids, plan.keys, plan.budgets,
                                skip_ids=(null_id,))
    assert diags[0]["used"] == 3 and diags[0]["saturated"] is False
    assert diags[0]["content_after_pad"] is True  # tracks interior-null usage
    assert diags[1]["used"] == 0 and diags[1]["saturated"] is False


def test_build_training_target_interior_null_modes():
    tok = ToyTokenizer()
    null_id = tok._id("<NULL>")
    gold = {"Goods": "a brand new car", "Buyer": "Chuck", "Seller": ""}
    keys = ["Buyer", "Goods", "Seller"]
    plan = build_mask_plan(tok, gold, keys, 8, "x")
    input_ids = tok.encode(plan.skeleton)
    pos = [i for i, t in enumerate(input_ids) if t == tok.mask_token_id]

    for contiguous_prob in (1.0, 0.0):
        rng = random.Random(7)
        for _ in range(20):
            labels = build_training_target(
                tok, plan, input_ids, null_id,
                interior_null_prob=1.0, contiguous_prob=contiguous_prob, rng=rng,
            )
            buyer_slot = [labels[p] for p in pos[0:8]]
            goods_slot = [labels[p] for p in pos[8:16]]
            seller_slot = [labels[p] for p in pos[16:24]]

            # 1-token span stays left-aligned; absent slot stays all-null
            assert buyer_slot == tok.encode("Chuck") + [null_id] * 7
            assert seller_slot == [null_id] * 8

            # Multi-token span: pos 0 anchored, >=1 trailing null, >=1 interior null, exact roundtrip
            assert goods_slot[0] == tok.encode("a")[0]
            assert goods_slot[-1] == null_id
            assert [t for t in goods_slot if t != null_id] == tok.encode("a brand new car")
            first_null = goods_slot.index(null_id)
            assert any(t != null_id for t in goods_slot[first_null + 1 :])

            if contiguous_prob == 1.0:
                # Contiguous interior block: all interior nulls form a single run before trailing
                last_content = max(i for i, t in enumerate(goods_slot) if t != null_id)
                interior_nulls = [i for i in range(last_content) if goods_slot[i] == null_id]
                assert interior_nulls == list(range(interior_nulls[0], interior_nulls[-1] + 1))

            # Round-trip through reconstruct_from_masks(skip_ids=(null_id,))
            rec = reconstruct_from_masks(tok, input_ids, labels, plan.keys, plan.budgets,
                                         skip_ids=(null_id,))
            assert rec == {"Buyer": "Chuck", "Goods": "a brand new car"}


def test_build_training_target_pads_with_null():
    tok = ToyTokenizer()
    null_id = tok._id("<NULL>")
    gold = {"Buyer": "Chuck", "Seller": ""}  # Seller absent
    plan = build_mask_plan(tok, gold, ["Buyer", "Seller"], 3, "x")
    input_ids = tok.encode(plan.skeleton)
    labels = build_training_target(tok, plan, input_ids, null_id)
    pos = [i for i, t in enumerate(input_ids) if t == tok.mask_token_id]
    got = [labels[p] for p in pos]
    # Buyer: "Chuck"(1 tok) + null,null ; Seller: null,null,null
    assert got == tok.encode("Chuck") + [null_id] * 2 + [null_id] * 3
    # non-mask positions unchanged
    assert labels[0] == input_ids[0]


def test_parse_filled_picks_last_json_block():
    tok = ToyTokenizer()
    # prompt-like text has an EMPTY ```json ``` before the real filled block
    text = "instructions ```json ``` ... ```json\n{\"Buyer\": \"Chuck\"}\n```"
    out = parse_filled(text, tok)
    assert out == {"Buyer": "Chuck"}


def test_subsample_deterministic_random():
    data = list(range(100))
    a = subsample(data, 10, seed=0)
    b = subsample(data, 10, seed=0)
    c = subsample(data, 10, seed=1)
    assert a == b                       # reproducible for a given seed
    assert len(a) == 10
    assert a == sorted(a)               # returned in original order
    assert a != list(range(10))         # not just the first N
    assert a != c                       # different seed -> different sample
    assert subsample(data, None, 0) == data          # no limit -> unchanged
    assert subsample(data, 200, 0) == data           # limit >= len -> unchanged


def test_compute_fe_priors_and_dict_budget():
    tok = ToyTokenizer()
    ex1 = Example(idx=0, text="Chuck bought a brand new car", frame="Commerce_buy",
                  target=(6, 12),
                  fes=[FEAnnotation("Buyer", 0, 5, "Chuck"),
                       FEAnnotation("Goods", 13, 28, "a brand new car")])
    ex2 = Example(idx=1, text="Bob bought a truck yesterday", frame="Commerce_buy",
                  target=(4, 10),
                  fes=[FEAnnotation("Buyer", 0, 3, "Bob"),
                       FEAnnotation("Goods", 11, 18, "a truck"),
                       FEAnnotation("Time", 19, 28, "yesterday")])
    priors = compute_fe_priors([ex1, ex2], tok)
    assert priors.budget_for("Commerce_buy", "Buyer") == 1
    assert priors.budget_for("Commerce_buy", "Goods") == 3  # median(4, 2) = 3
    assert priors.freq_for("Commerce_buy", "Buyer") == 1.0
    assert priors.freq_for("Commerce_buy", "Time") == 0.5
    assert priors.freq_for("Commerce_buy", "Seller") == 0.0
    # Unseen frame falls back to global FE median ("Buyer" -> 1)
    assert priors.budget_for("Other_frame", "Buyer") == 1

    keys = ["Buyer", "Goods"]
    plan = build_mask_plan(
        tok, {"Buyer": "Chuck", "Goods": "a truck"}, keys,
        {k: priors.budget_for("Commerce_buy", k) for k in keys}, "x",
    )
    assert plan.budgets == [1, 3]
    assert plan.total_masks == 4


def test_whitespace_training_target_roundtrip():
    tok = ToyTokenizer()
    gold = {"Buyer": "Chuck", "Goods": "a brand new car", "Seller": ""}
    keys = ["Buyer", "Goods", "Seller"]
    plan = build_mask_plan(tok, gold, keys, 8, "x", mode="whitespace")
    input_ids = tok.encode(plan.skeleton)
    filled = build_whitespace_training_target(tok, plan, input_ids)
    rec = reconstruct_freeform(tok, input_ids, filled, plan.keys, plan.budgets)
    assert rec == {"Buyer": "Chuck", "Goods": "a brand new car"}


def test_score_flags_hallucinated_fe():
    gold = [{"Buyer": "Chuck"}]
    pred = [{"Buyer": "Chuck", "Invented_FE": "x"}]
    inv = [{"Buyer", "Goods"}]
    r = ev.score(pred, gold, inv)
    assert r.hallucinated_fe_rate == 0.5  # 1 of 2 predicted keys out of inventory


def test_contiguous_span_candidates_and_map_decoding():
    torch = pytest.importorskip("torch")
    from span_diffusion.infill import (
        build_candidate_spans,
        build_span_candidate_matrix,
        select_span_step_proposals,
    )

    tok = ToyTokenizer()
    null_id = tok._id("<NULL>")
    sent = "Kids of the court"
    cands = build_candidate_spans(tok, sent, max_len=3)
    # Contiguous word spans of length 1..3 only (10 total for 4 words minus 4-word span = 9)
    decoded = {tok.decode(list(c)) for c in cands}
    assert "Kids of the" in decoded
    assert "the court" in decoded
    assert "Kids court" not in decoded       # non-contiguous forbidden
    assert "of of of" not in decoded         # repetition forbidden
    assert "Kids of the court" not in decoded  # exceeds max_len=3

    cm, cl = build_span_candidate_matrix(cands, budget=4, pad_fill_id=null_id, allow_empty=True)
    assert cm[0].tolist() == [null_id] * 4 and int(cl[0]) == 0

    # Construct log-probs where independent argmax would emit ["of", "of", "of", "of"],
    # while "the court" + trailing nulls is the highest-scoring VALID contiguous span.
    V = len(tok.vocab) + 5
    lp = torch.full((4, V), -10.0)
    of_id = tok._id("of")
    the_id = tok._id("the")
    court_id = tok._id("court")
    for j in range(4):
        lp[j, of_id] = -0.05  # unconstrained argmax -> "of of of of"
    lp[0, the_id] = -0.2
    lp[1, court_id] = -0.2
    lp[2, null_id] = -0.1
    lp[3, null_id] = -0.1
    # Make all-null slightly worse than "the court" + 2 nulls
    lp[0, null_id] = -2.0
    lp[1, null_id] = -2.0

    cur = torch.full((4,), tok.mask_token_id, dtype=torch.long)
    best_row, conf = select_span_step_proposals(
        lp, cm, cl, cur, tok.mask_token_id, (null_id,), score_mode="joint"
    )
    assert best_row.tolist() == [the_id, court_id, null_id, null_id]
    assert conf.shape == (4,)

    # Multi-step consistency: commit pos 0 = the_id and pos 2 = null_id; pos 1 must remain valid!
    cur2 = torch.tensor([the_id, tok.mask_token_id, null_id, tok.mask_token_id])
    best_row2, _ = select_span_step_proposals(
        lp, cm, cl, cur2, tok.mask_token_id, (null_id,), score_mode="joint"
    )
    assert best_row2.tolist() == [the_id, court_id, null_id, null_id]

    # When null dominates every position, MAP selects empty [null, null, null, null]
    lp_empty = torch.full((4, V), -10.0)
    lp_empty[:, null_id] = -0.05
    best_empty, _ = select_span_step_proposals(
        lp_empty, cm, cl, cur, tok.mask_token_id, (null_id,), score_mode="joint"
    )
    assert best_empty.tolist() == [null_id] * 4

    # mean_tok mode ignores uncalibrated pad and picks highest mean-logp non-empty span
    cm_no_empty, cl_no_empty = build_span_candidate_matrix(
        cands, budget=4, pad_fill_id=null_id, allow_empty=False
    )
    lp_zs = torch.full((4, V), -10.0)
    lp_zs[0, the_id] = -0.2
    lp_zs[1, court_id] = -0.05
    best_mt, _ = select_span_step_proposals(
        lp_zs, cm_no_empty, cl_no_empty, cur, tok.mask_token_id, (null_id,), score_mode="mean_tok"
    )
    assert best_mt.tolist() == [the_id, court_id, null_id, null_id]


def test_custom_frame_xml_provider(tmp_path):
    from span_diffusion.framenet import FrameInfoProvider

    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <frame name="Vote" xmlns="http://framenet.icsi.berkeley.edu">
      <definition>&lt;def-root&gt;An \u200b&lt;fex name="Agent"&gt;Agent&lt;/fex&gt; votes.
        &lt;ex&gt;Sen. X &lt;t&gt;voted&lt;/t&gt; yes.&lt;/ex&gt;&lt;/def-root&gt;</definition>
      <FE name="Time" coreType="Pheripheral">
        <definition>&lt;def-root&gt;When it happened.&lt;ex&gt;Unclosed example.&lt;/def-root&gt;</definition>
      </FE>
      <FE name="Agent" coreType="Core">
        <definition>&lt;def-root&gt;The voter.&lt;/def-root&gt;</definition>
      </FE>
    </frame>"""
    (tmp_path / "Vote.xml").write_text(xml, encoding="utf-8")
    prov = FrameInfoProvider(extra_frames_dir=str(tmp_path))
    assert prov.fe_names("Vote") == ["Agent", "Time"]
    assert prov.fe_names("Vote", core_only=True) == ["Agent"]
    desc = prov.description("Vote")
    assert "\u200b" not in desc
    assert "Unclosed example" not in desc
    assert "Sen. X" not in desc
    assert "Time (Peripheral): When it happened." in desc
    assert "Agent (Core): The voter." in desc


def test_parse_factchecks_xml_disambiguation_and_normalization(tmp_path):
    from span_diffusion.ood_factcheck import parse_factchecks_xml

    # Simulates the real FrameAnnotator merger bug: 2 sibling sentences in the same paragraph
    # both receive copies of each other's annotationSets, plus duplicate FEs, adjacent multi-target,
    # and a legacy FE alias (First_Time_Point -> First_point_in_time).
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <fullTextAnnotation xmlns="http://framenet.icsi.berkeley.edu">
      <sentence corpID="500" docID="1" sentNo="1" paragNo="10" ID="1">
        <text>They voted for the bill .</text>
        <annotationSet status="UNANN" ID="10">
          <layer name="PENN">
            <label start="0" end="3" name="PRP"/>
            <label start="5" end="9" name="VBD"/>
            <label start="11" end="13" name="IN"/>
            <label start="15" end="17" name="DT"/>
            <label start="19" end="22" name="NN"/>
          </layer>
        </annotationSet>
        <annotationSet status="MANUAL" ID="701" luName="vote.v" frameName="Vote">
          <layer name="Target"><label start="5" end="9" name="Target"/></layer>
          <layer name="FE">
            <label start="0" end="3" name="Agent"/>
            <label start="0" end="3" name="Agent"/>
            <label start="15" end="22" name="Issue"/>
          </layer>
        </annotationSet>
        <annotationSet status="MANUAL" ID="702" luName="percent of.prep" frameName="Ratio">
          <layer name="Target">
            <label start="3" end="9" name="Target"/>
            <label start="11" end="12" name="Target"/>
          </layer>
          <layer name="FE">
            <label start="0" end="1" name="Ratio"/>
            <label start="14" end="19" name="Group"/>
          </layer>
        </annotationSet>
      </sentence>
      <sentence corpID="500" docID="1" sentNo="2" paragNo="10" ID="2">
        <text>50 percent of voters agree .</text>
        <annotationSet status="UNANN" ID="11">
          <layer name="PENN">
            <label start="0" end="1" name="CD"/>
            <label start="3" end="9" name="NN"/>
            <label start="11" end="12" name="IN"/>
            <label start="14" end="19" name="NNS"/>
          </layer>
        </annotationSet>
        <annotationSet status="MANUAL" ID="701" luName="vote.v" frameName="Vote">
          <layer name="Target"><label start="5" end="9" name="Target"/></layer>
          <layer name="FE">
            <label start="0" end="3" name="Agent"/>
            <label start="15" end="22" name="Issue"/>
          </layer>
        </annotationSet>
        <annotationSet status="MANUAL" ID="702" luName="percent of.prep" frameName="Ratio">
          <layer name="Target">
            <label start="3" end="9" name="Target"/>
            <label start="11" end="12" name="Target"/>
          </layer>
          <layer name="FE">
            <label start="0" end="1" name="Ratio"/>
            <label start="14" end="19" name="Group"/>
          </layer>
        </annotationSet>
      </sentence>
      <sentence corpID="500" docID="1" sentNo="1" paragNo="20" ID="3">
        <text>Wages rose more today than in 1990 .</text>
        <annotationSet status="UNANN" ID="12">
          <layer name="PENN">
            <label start="16" end="20" name="NN"/>
            <label start="22" end="25" name="IN"/>
            <label start="27" end="33" name="CD"/>
          </layer>
        </annotationSet>
        <annotationSet status="MANUAL" ID="703" luName="than.prep" frameName="Comparing_at_two_different_points_in_time">
          <layer name="Target"><label start="22" end="25" name="Target"/></layer>
          <layer name="FE">
            <label start="16" end="20" name="First_Time_Point"/>
            <label start="27" end="33" name="Second_Time_Point"/>
          </layer>
        </annotationSet>
      </sentence>
    </fullTextAnnotation>"""
    p = tmp_path / "mini_fc.xml"
    p.write_text(xml, encoding="utf-8")
    recs, stats = parse_factchecks_xml(p)
    assert len(recs) == 3
    by_frame = {r.frame: r for r in recs}
    # Vote assigned to sent 1, duplicate Agent deduplicated, exclusive ends
    v = by_frame["Vote"]
    assert v.text[v.target[0] : v.target[1]] == "voted"
    assert {nm: v.text[s:e] for nm, s, e in v.fe} == {"Agent": "They", "Issue": "the bill"}
    # Ratio assigned to sent 2, adjacent multi-target merged
    rt = by_frame["Ratio"]
    assert rt.text[rt.target[0] : rt.target[1]] == "percent of"
    assert {nm: rt.text[s:e] for nm, s, e in rt.fe} == {"Ratio": "50", "Group": "voters"}
    # Legacy FE alias mapped cleanly
    ct = by_frame["Comparing_at_two_different_points_in_time"]
    assert {nm: ct.text[s:e] for nm, s, e in ct.fe} == {
        "First_point_in_time": "today",
        "Second_point_in_time": "in 1990",
    }
