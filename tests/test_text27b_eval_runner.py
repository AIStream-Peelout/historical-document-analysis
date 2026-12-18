# File name: test_text27b_eval_runner.py
# Date: 12/18/26
# Author: Isaac Godfried.
"""Unit tests for ``src.finetuning.text27b.eval_runner`` using synthetic fixtures only."""
import json
from pathlib import Path

import pytest

from src.finetuning.text27b import eval_runner as R


def test_extract_and_materialise_eval_rows(tmp_path: Path) -> None:
    """Materialising E2_test_stratified, E2_read, and E7_noise_bands joins row IDs cleanly.

    :param tmp_path: Pytest temporary directory.
    """
    fam_dir = tmp_path / "families"
    fam_dir.mkdir()
    sample_rows = [
        {"messages": [{"role": "user", "content": "<document>\nאבג\n</document>"}, {"role": "assistant", "content": "ok"}],
         "meta": {"row_id": "r1", "family": "translate_en", "condition": "edition", "lang_class": "JA", "pgpid": "10"}},
        {"messages": [{"role": "user", "content": "<document>\nאבג\n</document>"}, {"role": "assistant", "content": "ok2"}],
         "meta": {"row_id": "r2", "family": "translate_en", "condition": "read", "lang_class": "JA", "pgpid": "10"}},
    ]
    (fam_dir / "translate_en.jsonl").write_text("\n".join(json.dumps(r) for r in sample_rows) + "\n", encoding="utf-8")

    eval_v1 = {
        "sets": {
            "E2_test_stratified": {"items": {"translate_en:JA": [{"pgpid": "10", "row_ids": ["r1"]}]}, "new_books": {"items": {}}},
            "E2_read": {"items": {"translate_en": [{"row_id": "r2", "band": "0-0.15"}]}},
            "E7_noise_bands": {"families": {"translate_en": {"items": [{"edition_row_ids": ["r1"], "read_row_id": "r2", "band": "0-0.15", "cer": 0.1}]}}},
        }
    }
    ev_path = tmp_path / "eval_v1.json"
    ev_path.write_text(json.dumps(eval_v1), encoding="utf-8")

    rows_e2, miss_e2 = R.materialise_eval_rows(ev_path, fam_dir, "E2_test_stratified", tmp_path / "e2.jsonl")
    assert len(rows_e2) == 1 and not miss_e2 and rows_e2[0]["meta"]["row_id"] == "r1"

    rows_e7, miss_e7 = R.materialise_eval_rows(ev_path, fam_dir, "E7_noise_bands")
    assert len(rows_e7) == 2 and not miss_e7


def test_split_thinking_and_compare_systems(tmp_path: Path) -> None:
    """Thinking parser separates off/low blocks and compare_systems computes paired contrasts.

    :param tmp_path: Pytest temporary directory.
    """
    assert R.split_thinking("answer text", "off") == ("", "answer text", False)
    assert R.split_thinking("step 1</think>\nfinal", "low") == ("step 1", "final", False)
    assert R.split_thinking("still thinking", "low") == ("still thinking", "", True)

    rows_p = tmp_path / "rows.jsonl"
    ha_p = tmp_path / "a.jsonl"
    hb_p = tmp_path / "b.jsonl"
    rows, ha, hb = [], [], []
    for i in range(8):
        ref = f"In the name of God. Ship {i + 10} carried 25 dinars and 50 dirhams from Alexandria."
        rows.append({
            "messages": [{"role": "user", "content": "<document>\nכתאב\n</document>"}, {"role": "assistant", "content": ref}],
            "meta": {"row_id": f"t{i}", "family": "translate_en", "condition": "edition", "lang_class": "JA", "pgpid": str(i)},
        })
        ha.append({"row_id": f"t{i}", "output_text": ref})
        hb.append({"row_id": f"t{i}", "output_text": "Unrelated text with 999."})
    rows_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    ha_p.write_text("\n".join(json.dumps(r) for r in ha) + "\n", encoding="utf-8")
    hb_p.write_text("\n".join(json.dumps(r) for r in hb) + "\n", encoding="utf-8")

    res = R.compare_systems(rows_p, ha_p, hb_p, "sys_a", "sys_b", n_boot=100)
    assert len(res["contrasts"]) == 1
    m = res["contrasts"][0]["metrics"]
    assert m["chrfpp"]["delta"] > 0 and m["chrfpp"]["excludes_0"]
    assert m["number_recall"]["delta"] == pytest.approx(1.0)
