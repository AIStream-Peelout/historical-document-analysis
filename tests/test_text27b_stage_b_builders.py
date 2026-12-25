# File name: test_text27b_stage_b_builders.py
# Date: 12/18/26
# Author: Isaac Godfried.
"""Unit tests for ``src.finetuning.text27b.stage_b_builders`` on synthetic fixtures."""
from __future__ import annotations

import json

from src.finetuning.text27b import stage_b_builders as SB


def test_evidence_catalogue_drops_unsupported_outside_facts() -> None:
    """Unsupported outside scholar facts (people, places, years) are excluded from the evidenced target."""
    src = "אל אחי יוסף בן משה בפסטאט בשנת אתקנב לשטרות שלום רב"
    desc = (
        "Letter to Yosef b. Moshe in Fustat dated 1241 CE. "
        "Written in the hand of Nahray b. Nissim from Alexandria in 1056."
    )
    tgt, st = SB.build_evidence_catalogue_target(
        source_text=src,
        doc_type="Letter",
        description=desc,
        people_names=["Yosef b. Moshe", "Nahray b. Nissim"],
        place_names=["Fustat", "Alexandria"],
        ref_ce_years=[1241],
        scholars={"goitein", "gil"},
    )
    assert tgt["document_type"] == "Letter"
    assert tgt["date"]["year_ce_start"] in (1240, 1241)
    assert tgt["date"]["quote"] is not None
    kept_people = [p["name"] for p in tgt["people"]]
    assert "Yosef b. Moshe" in kept_people
    assert "Nahray b. Nissim" not in kept_people
    assert all("role" in p for p in tgt["people"])
    kept_places = [p["name"] for p in tgt["places_mentioned"]]
    assert "Fustat" in kept_places
    assert "Alexandria" not in kept_places
    assert "Nahray" not in tgt["summary"]
    assert "1056" not in tgt["summary"]
    # Every quote must be verbatim Hebrew with proper final letters (never normalized final-folded)
    for item in tgt["people"] + tgt["places_mentioned"]:
        for tok in item["quote"].split():
            assert tok in src
    assert st["people_dropped"] == 1
    assert st["places_dropped"] == 1

    flat = SB.build_grounded_flat_catalogue_target(tgt, ["Judaeo-Arabic"])
    assert flat["document_type"] == "Letter"
    assert flat["languages"] == ["Judaeo-Arabic"]
    assert flat["date_year_ce"] in (1240, 1241)
    assert [p["name"] for p in flat["people"]] == kept_people
    assert flat["places"] == kept_places
    assert "Nahray" not in flat["summary"]


def test_read_alignment_ok_filters_garbled_or_truncated_reads() -> None:
    """Cleanly aligned machine reads pass while severely truncated or unrelated reads fail."""
    ed = "שלום רב לאחי היקר יוסף בן משה בפסטאט בשנת אתקנב לשטרות שלחתי לך עשרה דינרים"
    good_rd = "שלום רב לאחי היקר יוסף בן משה בפסטאט בשנת אתקנב לשטרות שלחתי לך [...] דינרים"
    bad_rd = "אבגדהוזחטיכלמנסעפצקרשת אבגדהוזחטיכלמנסעפצקרשת אבגדהוזחטיכלמנסעפצקרשת"
    assert SB.read_alignment_ok(ed, good_rd)
    assert not SB.read_alignment_ok(ed, bad_rd)
    assert not SB.read_alignment_ok(ed, "שלום")


def test_repair_read_target_numbers_marks_lost_digits_unreadable() -> None:
    """Numerals present in clean edition and target but destroyed in read become [unreadable],
    while section/folio markers like '§ 6 Recto' are preserved."""
    edition = "שלחתי לך 45 דינרים ו-12 רטל פשתן"
    read = "שלחתי לך [...] דינרים ו-12 רטל פשתן"
    target = "§ 6 Recto\nI sent you 45 dinars and 12 ratls of flax in 1055."
    repaired, n = SB.repair_read_target_numbers(edition, read, target)
    assert n == 1
    assert "§ 6 Recto" in repaired
    assert "[unreadable] dinars" in repaired
    assert "12 ratls" in repaired
    assert "1055" in repaired


def test_date_working_row_emits_think_and_json() -> None:
    """Date-working rows emit rule-derived <think> reasoning followed by valid JSON."""
    src = "בשנת אתקנב לשטרות"
    hits = SB.em.year_hits(src)
    assert hits
    row_pos = SB.build_date_working_row("r1", src, "HE", "Hebrew", hits[0], {"novel_round": "v0_3_novel"})
    ans = row_pos["messages"][2]["content"]
    assert "<think>" in ans and "</think>" in ans
    payload = json.loads(ans.split("</think>", 1)[1].strip())
    assert payload["date_stated"] is True
    assert payload["calendar"] == "Seleucid"

    row_neg = SB.build_date_working_row("r2", "שלום רב אחי", "HE", "Hebrew", None, {"novel_round": "v0_3_novel"})
    payload_neg = json.loads(row_neg["messages"][2]["content"].split("</think>", 1)[1].strip())
    assert payload_neg["date_stated"] is False


def test_clean_friedman_and_klein_ms_e() -> None:
    """Friedman trailing commentary is stripped and Klein MS E is detected."""
    cleaned = SB.clean_friedman_hebrew_target("תרגום עברי נקי.\nהערות: ראה גויטיין עמ 12")
    assert cleaned == "תרגום עברי נקי."
    assert SB.is_klein_ms_e({"shelfmark": "T-S B8.9"})
    assert not SB.is_klein_ms_e({"shelfmark": "T-S B8.1"})
