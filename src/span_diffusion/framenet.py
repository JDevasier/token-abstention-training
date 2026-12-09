"""Frame information: the FE inventory and description block that goes into the prompt.

Two sources are supported:
  1. A `frame_descriptions_*.csv` (name -> description string) as produced by the
     Devasier repo's `generate-descriptions.ipynb`. Use this for exact comparability
     with their experiments. Pass its path to `FrameInfoProvider`.
  2. `nltk.corpus.framenet` (FrameNet 1.7), used to build a description on the fly and,
     more importantly, to enumerate a frame's full FE inventory for the "all keys"
     infilling variant. Requires `nltk` + the `framenet_v17` corpus
     (`python -m nltk.downloader framenet_v17`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

_TAG = re.compile(r"<[^>]+>")


def _clean(text: str) -> str:
    """Strip FrameNet definition markup (<def-root>, <fex>, <ex>, entities, zero-width spaces)."""
    text = text.replace("\u200b", "")
    for a, b in (("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&")):
        text = text.replace(a, b)
    text = re.sub(r"<ex>.*?</ex>", "", text, flags=re.DOTALL)
    # Handle malformed XML definitions with an unclosed <ex> tag (e.g. Zenodo Vote.xml Side FE)
    text = re.sub(r"<ex>.*", "", text, flags=re.DOTALL)
    text = _TAG.sub("", text)
    return " ".join(text.split())


@dataclass
class FrameElement:
    name: str
    core_type: str  # Core / Peripheral / Extra-Thematic / Core-Unexpressed
    definition: str


def _load_frame_xml(xml_path: str) -> tuple[str, str, tuple[FrameElement, ...]]:
    """Parse a FrameNet-format frame definition XML (e.g., Arslan et al. 2020 Zenodo frames)."""
    import xml.etree.ElementTree as ET

    root = ET.parse(xml_path).getroot()
    local = lambda tag: tag.split("}")[-1]
    frame_name = root.attrib["name"].strip()
    def_el = next((c for c in root if local(c.tag) == "definition"), None)
    frame_def = _clean(def_el.text or "") if def_el is not None else ""
    fes: list[FrameElement] = []
    for el in root:
        if local(el.tag) != "FE":
            continue
        fe_def_el = next((c for c in el if local(c.tag) == "definition"), None)
        ct = el.attrib.get("coreType", "Unknown").strip()
        if ct.lower() == "pheripheral":
            ct = "Peripheral"
        fes.append(
            FrameElement(
                name=el.attrib["name"].strip(),
                core_type=ct,
                definition=_clean(fe_def_el.text or "") if fe_def_el is not None else "",
            )
        )
    ordered = tuple(sorted(fes, key=lambda e: (e.core_type != "Core", e.name)))
    return frame_name, frame_def, ordered


class FrameInfoProvider:
    """Provides per-frame FE inventory + a prompt description block."""

    def __init__(
        self,
        descriptions_csv: str | None = None,
        extra_frames_dir: str | None = None,
    ):
        self._desc: dict[str, str] = {}
        self._custom: dict[str, tuple[str, tuple[FrameElement, ...]]] = {}
        if descriptions_csv:
            import csv

            with open(descriptions_csv, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                key = "name" if "name" in reader.fieldnames else reader.fieldnames[0]
                val = (
                    "description"
                    if "description" in reader.fieldnames
                    else reader.fieldnames[-1]
                )
                for r in reader:
                    self._desc[r[key]] = r[val]
        if extra_frames_dir:
            from pathlib import Path

            for xml_path in sorted(Path(extra_frames_dir).glob("*.xml")):
                fname, fdef, fes = _load_frame_xml(str(xml_path))
                self._custom[fname] = (fdef, fes)

    @lru_cache(maxsize=None)
    def elements(self, frame_name: str) -> tuple[FrameElement, ...]:
        """Full FE inventory for a frame (custom XML if loaded, else nltk FrameNet 1.7)."""
        if frame_name in self._custom:
            return self._custom[frame_name][1]

        from nltk.corpus import framenet as fn

        frame = fn.frame_by_name(frame_name)
        out = []
        for fe_name, fe in frame.FE.items():
            out.append(
                FrameElement(
                    name=fe_name,
                    core_type=getattr(fe, "coreType", "Unknown"),
                    definition=_clean(getattr(fe, "definition", "") or ""),
                )
            )
        # Core FEs first, then the rest — matches how FSP prompts usually order them.
        return tuple(
            sorted(out, key=lambda e: (e.core_type != "Core", e.name))
        )

    def fe_names(self, frame_name: str, core_only: bool = False) -> list[str]:
        return [
            e.name
            for e in self.elements(frame_name)
            if (not core_only or e.core_type == "Core")
        ]

    def description(self, frame_name: str) -> str:
        """The `frame_info` block for the prompt. Prefer the Devasier CSV if available,
        else custom XML if loaded, else build a comparable block from FrameNet 1.7."""
        if frame_name in self._desc:
            return self._desc[frame_name]

        if frame_name in self._custom:
            frame_def, fes = self._custom[frame_name]
        else:
            from nltk.corpus import framenet as fn

            frame = fn.frame_by_name(frame_name)
            frame_def = _clean(frame.definition)
            fes = self.elements(frame_name)

        lines = [
            f"Frame Name: {frame_name}",
            f"Frame Definition: {frame_def}",
            "",
            "Frame Elements:",
        ]
        for e in fes:
            lines.append(f"{e.name} ({e.core_type}): {e.definition}")
        return "\n".join(lines)
