# File name: test_text27b_sefaria_bilingual.py
# Date: 12/18/26
# Author: Isaac Godfried.
"""Unit tests for ``src.finetuning.text27b.sefaria_bilingual`` on synthetic fixtures."""
from __future__ import annotations

import json
import random
from pathlib import Path

from src.finetuning.text27b import sefaria as _sef
from src.finetuning.text27b import sefaria_bilingual as SB


def _canon(title: str, refs_texts: list[tuple[str, int, str]]) -> _sef.CanonText:
    """Create a synthetic CanonText."""
    segs = [_sef.Segment(title=title, he_title="", section=sec, seg=idx, text=t) for sec, idx, t in refs_texts]
    return _sef.CanonText(title=title, he_title="", corpus="test", version="v1", licence="CC-BY", segments=segs, path=Path("x"))


def test_align_and_chunk_excludes_blocked_daf_and_pair() -> None:
    """Held-out canonical sections (and their paired a/b daf side) are excluded from chunks."""
    src = _canon("Berakhot", [
        ("2a", 1, "אמר רבי יוחנן משום רבי שמעון בר יוחאי " * 4),
        ("2b", 1, "מאימתי קורין את שמע בערבין משעה שהכהנים " * 4),
        ("5a", 1, "תניא רבי שמעון אומר כל הקובע מקום לתפלתו " * 4),
    ])
    tgt = _canon("Berakhot", [
        ("2a", 1, "Rabbi Yohanan said in the name of Rabbi Shimon " * 4),
        ("2b", 1, "From when do we recite the Shema in the evening " * 4),
        ("5a", 1, "It was taught: Rabbi Shimon says whoever fixes a place " * 4),
    ])
    blocked = {("berakhot", "2a"), ("berakhot", "2b")}
    chunks = SB.align_and_chunk_pair(src, tgt, blocked, min_src_chars=50)
    assert len(chunks) == 1
    assert chunks[0]["ref_start"] == "Berakhot 5a:1"


def test_load_heldout_canon_sections(tmp_path: Path) -> None:
    """Non-train rows in canon_diff.jsonl block both sides of a Talmud daf, while train rows do not."""
    p = tmp_path / "canon_diff.jsonl"
    rows = [
        {"messages": [{"role": "system", "content": ""}, {"role": "user", "content": ""}, {"role": "assistant", "content": '{"canonical_ref": "Shabbat 14a:2-14a:5"}'}], "meta": {"split": "heldout"}},
        {"messages": [{"role": "system", "content": ""}, {"role": "user", "content": ""}, {"role": "assistant", "content": '{"canonical_ref": "Shabbat 21b:1-21b:3"}'}], "meta": {"split": "train"}},
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    blocked = SB.load_heldout_canon_sections([p])
    assert ("shabbat", "14a") in blocked
    assert ("shabbat", "14b") in blocked
    assert ("shabbat", "21b") not in blocked


def test_strip_for_genizah_orthography() -> None:
    """Niqqud and modern punctuation are removed cleanly."""
    out = SB.strip_for_genizah_orthography("אָמַר רַבִּי יוֹחָנָן, שָׁלוֹם.", random.Random(0))
    assert "\u05B8" not in out and "," not in out and "." not in out
