"""Parser & schema normalizer for Arslan et al. (2020) fact-checking frames
("Modeling Factual Claims with Semantic Frames", LREC 2020; Zenodo 3710507).

Why a dedicated parser is required (forensic findings on `FactChecks.xml`):
  1. Multi-sentence paragraph replication bug: in paragraphs (`paragNo`) containing >1 sentence,
     the original FrameAnnotator merger copied every sentence's `<annotationSet>` (with its
     original per-sentence character offsets) onto ALL sibling sentences in the paragraph and
     repeated them `k` times (inflating 3,215 unique annotations to 5,360 elements and producing
     1,744 out-of-bounds FE spans if parsed naively per `<sentence>`).
  2. Duplicate FE labels inside single `<annotationSet>`s (e.g., identical `(name, start, end)`
     repeated twice in `Ratio` annotations).
  3. FrameNet XML inclusive end offsets `[start, end]` must be converted to Python exclusive
     `[start, end + 1]` to match `data/fsp/os_*.pkl` (`Example.text[start:end]`).
  4. Adjacent multi-word targets (286 annotations, e.g. `percent` + `of`, `No` + `.` + `1`)
     are merged into one contiguous target span `(min_start, max_end + 1)` (verified `gap <= 1`
     on 100% of clean annotations).
  5. Legacy FE naming drift between `FactChecks.xml` and the authoritative Zenodo 3710507 XML
     definitions:
       - `Comparing_at_two_different_points_in_time`: `First_Time_Point` -> `First_point_in_time`,
         `Second_Time_Point` -> `Second_point_in_time`.
       - `Ratio`: `FactChecks.xml` includes 42 `Place` annotations absent from Zenodo's `Ratio.xml`;
         `prepare_custom_frames()` adds `Place (Peripheral)` cleanly to the curated `Ratio.xml`.
"""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

# Legacy FE aliases in FactChecks.xml -> canonical Zenodo 3710507 FE names
FE_NAME_ALIASES: dict[tuple[str, str], str] = {
    ("Comparing_at_two_different_points_in_time", "First_Time_Point"): "First_point_in_time",
    ("Comparing_at_two_different_points_in_time", "Second_Time_Point"): "Second_point_in_time",
}

# The 5 OECD frames evaluated in ClaimLens (Devasier et al., Findings ACL 2025)
CLAIMLENS_OECD_FRAMES: frozenset[str] = frozenset({
    "Occupy_rank_via_superlatives",
    "Comparing_two_entities",
    "Comparing_at_two_different_points_in_time",
    "Change_position_on_a_scale",
    "Occupy_rank",
})

# Irregular English inflections for verifying LU <-> target alignment during disambiguation
_IRREG_FORMS: dict[str, tuple[str, ...]] = {
    "say": ("said",),
    "tell": ("told",),
    "rise": ("rose", "risen"),
    "fall": ("fell", "fallen"),
    "grow": ("grew", "grown"),
    "make": ("made",),
    "build": ("built",),
    "lose": ("lost",),
    "win": ("won",),
    "cut": ("cut",),
    "good": ("best", "better"),
    "bad": ("worst", "worse"),
    "high": ("highest", "higher"),
    "low": ("lowest", "lower"),
    "big": ("biggest", "bigger"),
    "large": ("largest", "larger"),
    "small": ("smallest", "smaller"),
    "great": ("greatest", "greater"),
    "many": ("most", "more"),
    "much": ("most", "more"),
    "little": ("least", "less"),
    "few": ("fewest", "fewer"),
    "far": ("farthest", "furthest", "further"),
    "can": ("could", "ca"),
    "be able": ("able",),
    "lead": ("led",),
    "hold": ("held",),
    "take": ("took", "taken"),
    "give": ("gave", "given"),
    "come": ("came",),
    "go": ("went", "gone"),
    "see": ("saw", "seen"),
    "write": ("wrote", "written"),
    "speak": ("spoke", "spoken"),
    "run": ("ran",),
    "begin": ("began", "begun"),
    "bring": ("brought",),
    "buy": ("bought",),
    "spend": ("spent",),
    "send": ("sent",),
    "keep": ("kept",),
    "leave": ("left",),
    "pay": ("paid",),
    "stand": ("stood",),
    "hear": ("heard",),
    "put": ("put",),
    "set": ("set",),
    "find": ("found",),
    "become": ("became",),
    "drive": ("drove", "driven"),
}

_RATIO_PLACE_FE_XML = (
    '    <FE bgColor="FFA500" fgColor="FFFFFF" coreType="Peripheral" cBy="IDIR" '
    'abbrev="pla" name="Place" ID="50999">\n'
    '        <definition>&lt;def-root&gt; The location where the &lt;fex name="Ratio"&gt;'
    'Ratio&lt;/fex&gt; holds for the &lt;fex name="Group"&gt;Group&lt;/fex&gt;.'
    '&lt;/def-root&gt;</definition>\n'
    '    </FE>\n'
)


def _local(tag: str) -> str:
    return tag.split("}")[-1]


def _penn_boundaries(sent_el: ET.Element) -> tuple[set[int], set[int]]:
    starts: set[int] = set()
    ends: set[int] = set()
    for ann in sent_el:
        if _local(ann.tag) == "annotationSet" and ann.attrib.get("status") == "UNANN":
            for lyr in ann:
                if _local(lyr.tag) == "layer" and lyr.attrib.get("name") == "PENN":
                    for lbl in lyr:
                        if _local(lbl.tag) == "label":
                            starts.add(int(lbl.attrib["start"]))
                            ends.add(int(lbl.attrib["end"]))
    return starts, ends


def _lu_matches_target(lu_name: str, target_text: str) -> bool:
    lu_base = lu_name.split(".")[0].lower()
    lu_words = [w for w in lu_base.replace("_", " ").split() if len(w) >= 2]
    if not lu_words:
        return True
    t_low = target_text.lower()
    for w in lu_words:
        if w[: min(3, len(w))] in t_low:
            return True
        for form in _IRREG_FORMS.get(w, ()):
            if form in t_low:
                return True
    return False


def _word_boundary_ok(text: str, start: int, end_inc: int) -> bool:
    left_ok = start == 0 or not text[start - 1].isalnum() or not text[start].isalnum()
    right_ok = (
        end_inc == len(text) - 1
        or not text[end_inc + 1].isalnum()
        or not text[end_inc].isalnum()
    )
    return left_ok and right_ok


@dataclass
class ParsedRecord:
    text: str
    target: tuple[int, int]  # exclusive end, matching data/fsp/os_*.pkl
    frame: str
    lu: str
    fe: list[list]  # [[fe_name, start, end_excl], ...]
    tokens: list[str]
    sent_id: str
    parag_no: str
    ann_id: int


def parse_factchecks_xml(xml_path: str | Path) -> tuple[list[ParsedRecord], dict]:
    """Parse `FactChecks.xml` cleanly, recovering each unique annotation on its true sentence.

    Returns `(records, stats)` where every returned record satisfies:
      - non-empty FE list (deduplicated `(name, start, end)`),
      - all target & FE spans strictly within `[0, len(text)]` on clean word boundaries,
      - target text consistent with `luName`,
      - exclusive end offsets matching `span_diffusion.data.load_examples`.
    """
    root = ET.fromstring(Path(xml_path).read_text(encoding="utf-8", errors="ignore"))
    sents = [el for el in root.iter() if _local(el.tag) == "sentence"]

    by_parag: dict[tuple[str, str, str], list[ET.Element]] = defaultdict(list)
    for s in sents:
        pkey = (
            s.attrib.get("corpID", ""),
            s.attrib.get("docID", ""),
            s.attrib.get("paragNo", ""),
        )
        by_parag[pkey].append(s)

    stats: Counter = Counter()
    stats["raw_sentences"] = len(sents)
    stats["raw_paragraphs"] = len(by_parag)
    records: list[ParsedRecord] = []

    for pkey, group in by_parag.items():
        group = sorted(group, key=lambda x: int(x.attrib.get("sentNo", 0)))
        uniq_anns: dict[tuple, ET.Element] = {}
        for s in group:
            for a in s:
                if _local(a.tag) != "annotationSet" or not a.attrib.get("frameName"):
                    continue
                stats["raw_framed_ann_sets"] += 1
                t_lbls = tuple(
                    sorted(
                        {
                            (int(l.attrib["start"]), int(l.attrib["end"]))
                            for lyr in a
                            if _local(lyr.tag) == "layer" and lyr.attrib.get("name") == "Target"
                            for l in lyr
                            if _local(l.tag) == "label"
                        }
                    )
                )
                f_lbls = tuple(
                    sorted(
                        {
                            (l.attrib["name"], int(l.attrib["start"]), int(l.attrib["end"]))
                            for lyr in a
                            if _local(lyr.tag) == "layer" and lyr.attrib.get("name") == "FE"
                            for l in lyr
                            if _local(l.tag) == "label"
                        }
                    )
                )
                sig = (
                    int(a.attrib["ID"]),
                    a.attrib["frameName"],
                    a.attrib.get("luName", ""),
                    t_lbls,
                    f_lbls,
                )
                uniq_anns[sig] = a

        used_sent_for_shape: dict[tuple, set[int]] = defaultdict(set)
        for sig in sorted(uniq_anns.keys()):
            aid, fname, lu_name, t_lbls, f_lbls = sig
            stats["unique_parag_ann_sets"] += 1
            if not f_lbls:
                stats["dropped_no_fe"] += 1
                continue
            if not t_lbls:
                stats["dropped_no_target"] += 1
                continue

            cands = []
            for s_idx, s in enumerate(group):
                text_el = next((c for c in s if _local(c.tag) == "text"), None)
                txt = (text_el.text or "") if text_el is not None else ""
                if any(st < 0 or st > en or en >= len(txt) for st, en in t_lbls):
                    continue
                if any(st < 0 or st > en or en >= len(txt) for _, st, en in f_lbls):
                    continue
                ps, pe = _penn_boundaries(s)
                t_text = " ".join(txt[st : en + 1] for st, en in t_lbls)
                lu_hit = _lu_matches_target(lu_name, t_text)
                all_spans = list(t_lbls) + [(st, en) for _, st, en in f_lbls]
                wb_ok = sum(_word_boundary_ok(txt, st, en) for st, en in all_spans)
                penn_ok = sum((st in ps and en in pe) for st, en in all_spans)
                n_sp = len(all_spans)
                score = (
                    (100.0 if lu_hit else 0.0)
                    + (50.0 if wb_ok == n_sp else 0.0)
                    + 20.0 * (penn_ok / n_sp)
                    + 10.0 * (wb_ok / n_sp)
                )
                cands.append((score, s_idx, s, txt, lu_hit, wb_ok == n_sp))

            if not cands:
                stats["dropped_oob"] += 1
                continue
            cands.sort(key=lambda x: (-x[0], x[1]))
            best_sc = cands[0][0]
            top_cands = [c for c in cands if c[0] == best_sc]
            if len(top_cands) > 1:
                shape_key = (fname, t_lbls, f_lbls)
                chosen = next(
                    (c for c in top_cands if c[1] not in used_sent_for_shape[shape_key]),
                    top_cands[0],
                )
                used_sent_for_shape[shape_key].add(chosen[1])
                stats["resolved_parallel_ties"] += 1
            else:
                chosen = top_cands[0]

            _, _, s, txt, lu_hit, wb_all = chosen
            if not lu_hit or not wb_all:
                stats["dropped_corrupt_alignment"] += 1
                continue

            # Verify multi-word targets are contiguous (gap <= 1) and merge to exclusive span
            if len(t_lbls) > 1:
                max_gap = max(
                    t_lbls[i + 1][0] - t_lbls[i][1] - 1 for i in range(len(t_lbls) - 1)
                )
                if max_gap > 1:
                    stats["dropped_discontinuous_target"] += 1
                    continue
                stats["merged_adjacent_multi_targets"] += 1
            target_excl = (t_lbls[0][0], t_lbls[-1][1] + 1)

            fe_list: list[list] = []
            for raw_nm, st, en in f_lbls:
                canon_nm = FE_NAME_ALIASES.get((fname, raw_nm), raw_nm)
                if canon_nm != raw_nm:
                    stats["remapped_fe_aliases"] += 1
                fe_list.append([canon_nm, st, en + 1])

            records.append(
                ParsedRecord(
                    text=txt,
                    target=target_excl,
                    frame=fname,
                    lu=lu_name,
                    fe=fe_list,
                    tokens=txt.split(),
                    sent_id=s.attrib.get("ID", ""),
                    parag_no=pkey[2],
                    ann_id=aid,
                )
            )
            stats["clean_records"] += 1

    return records, dict(stats)


def prepare_custom_frames(zenodo_dir: str | Path, out_dir: str | Path) -> list[Path]:
    """Copy the 11 Zenodo 3710507 XML definitions into `out_dir`, adding the missing
    `Place` Peripheral FE to `Ratio.xml` (42 annotations in `FactChecks.xml` use `Ratio.Place`).
    """
    src_dir = Path(zenodo_dir)
    dst_dir = Path(out_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for xml_file in sorted(src_dir.glob("*.xml")):
        dst = dst_dir / xml_file.name
        if xml_file.name == "Ratio.xml":
            txt = xml_file.read_text(encoding="utf-8", errors="ignore")
            if 'name="Place"' not in txt:
                assert "</frame>" in txt
                txt = txt.replace("</frame>", _RATIO_PLACE_FE_XML + "</frame>")
            dst.write_text(txt, encoding="utf-8")
        else:
            shutil.copy2(xml_file, dst)
        written.append(dst)
    return written
