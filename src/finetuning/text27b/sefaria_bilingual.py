# File name: sefaria_bilingual.py
# Date: 12/18/26
# Author: Isaac Godfried.
"""Download and build interleaved bilingual Sefaria training rows for Stage B.

Produces aligned cross-language training rows across:
- Talmud Bavli: William Davidson Aramaic <-> Modern Hebrew (Steinsaltz) <-> English,
  plus Rashi commentary-supported Gemara explanations.
- Mishnah: Mishnaic Hebrew <-> English (Joshua Kulp).
- Mishneh Torah: Medieval Rabbinic Hebrew <-> English (Eliyahu Touger / Sefaria Community).
- Midrash Rabbah: Classical Rabbinic Hebrew/Aramaic <-> English (Sefaria Midrash Rabbah 2022).
- Targum: Palestinian/Babylonian Aramaic <-> English.

Every passage overlapping any held-out/dev/test manuscript in ``canon_diff.jsonl`` is excluded
before any row is emitted.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import logging
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from src.finetuning.text27b import rows as _rows
from src.finetuning.text27b import sefaria as _sef

LOG = logging.getLogger(__name__)

DEFAULT_BILINGUAL_ROOT = Path("logs/text_finetune_27b/sefaria_bilingual")
DEFAULT_BOOKS_JSON = Path("logs/text_finetune_27b/sefaria/books.json")

_CATS = lambda b: list(b.get("categories") or [])

BILINGUAL_SPECS: Dict[str, _sef.CorpusSpec] = {
    "bavli_ar": _sef.CorpusSpec(
        "bavli_ar", "Talmud Bavli", "תלמוד בבלי",
        ("William Davidson Edition - Aramaic", "Wikisource Talmud Bavli"),
        lambda b: _CATS(b)[:2] == ["Talmud", "Bavli"] and len(_CATS(b)) > 2 and _CATS(b)[2].startswith("Seder "),
        language="Hebrew",
    ),
    "bavli_en": _sef.CorpusSpec(
        "bavli_en", "Talmud Bavli", "תלמוד בבלי",
        ("William Davidson Edition - English", "Sefaria Community Translation"),
        lambda b: _CATS(b)[:2] == ["Talmud", "Bavli"] and len(_CATS(b)) > 2 and _CATS(b)[2].startswith("Seder "),
        language="English",
    ),
    "bavli_steinsaltz_he": _sef.CorpusSpec(
        "bavli_steinsaltz_he", "Steinsaltz on Talmud Bavli", "שטיינזלץ על תלמוד בבלי",
        ("William Davidson Edition - Hebrew",),
        lambda b: str(b.get("title", "")).startswith("Steinsaltz on ") and "Talmud" in _CATS(b),
        language="Hebrew",
    ),
    "bavli_rashi": _sef.CorpusSpec(
        "bavli_rashi", "Rashi on Talmud Bavli", "רש\"י על תלמוד בבלי",
        ("Vilna Edition",),
        lambda b: _CATS(b)[:3] == ["Talmud", "Bavli", "Rishonim on Talmud"] and str(b.get("title", "")).startswith("Rashi on "),
        language="Hebrew",
    ),
    "mishnah_he": _sef.CorpusSpec(
        "mishnah_he", "Mishnah", "משנה",
        ("Torat Emet 357", "Mishnah, ed. Romm, Vilna 1913"),
        lambda b: _CATS(b)[:1] == ["Mishnah"] and len(_CATS(b)) > 1 and _CATS(b)[1].startswith("Seder "),
        language="Hebrew",
    ),
    "mishnah_en": _sef.CorpusSpec(
        "mishnah_en", "Mishnah", "משנה",
        ("Mishnah Yomit by Dr. Joshua Kulp", "Sefaria Community Translation"),
        lambda b: _CATS(b)[:1] == ["Mishnah"] and len(_CATS(b)) > 1 and _CATS(b)[1].startswith("Seder "),
        language="English",
    ),
    "mishneh_torah_he": _sef.CorpusSpec(
        "mishneh_torah_he", "Mishneh Torah", "משנה תורה",
        ("Wikisource Mishneh Torah", "Torat Emet 363", "Torat Emet 370"),
        lambda b: str(b.get("title", "")).startswith("Mishneh Torah, ") and _CATS(b)[:2] == ["Halakhah", "Mishneh Torah"],
        language="Hebrew",
    ),
    "mishneh_torah_en": _sef.CorpusSpec(
        "mishneh_torah_en", "Mishneh Torah", "משנה תורה",
        ("Mishneh Torah, trans. by Eliyahu Touger. Jerusalem, Moznaim Pub. c1986-c2007", "Sefaria Community Translation"),
        lambda b: str(b.get("title", "")).startswith("Mishneh Torah, ") and _CATS(b)[:2] == ["Halakhah", "Mishneh Torah"],
        language="English",
    ),
    "midrash_rabbah_he": _sef.CorpusSpec(
        "midrash_rabbah_he", "Midrash Rabbah", "מדרש רבה",
        ("Midrash Rabbah, Vilna, 1878", "Midrash Rabbah -- TE"),
        lambda b: "Midrash Rabbah" in _CATS(b) and "Rabbah" in str(b.get("title", "")),
        language="Hebrew",
    ),
    "midrash_rabbah_en": _sef.CorpusSpec(
        "midrash_rabbah_en", "Midrash Rabbah", "מדרש רבה",
        ("The Sefaria Midrash Rabbah, 2022", "Sefaria Community Translation"),
        lambda b: "Midrash Rabbah" in _CATS(b) and "Rabbah" in str(b.get("title", "")),
        language="English",
    ),
    "targum_ar": _sef.CorpusSpec(
        "targum_ar", "Targum", "תרגום",
        ("Mikraot Gedolot", "Targum Onkelos, vocalized according to the Yemenite Taj"),
        lambda b: any("Targum" in c for c in _CATS(b)) and str(b.get("title", "")).startswith(("Onkelos ", "Targum ")),
        language="Hebrew",
    ),
    "targum_en": _sef.CorpusSpec(
        "targum_en", "Targum", "תרגום",
        ("Sefaria Community Translation", "The Targum of Jonathan ben Uzziel, trans. J. W. Etheridge, London, 1862"),
        lambda b: any("Targum" in c for c in _CATS(b)) and str(b.get("title", "")).startswith(("Onkelos ", "Targum ")),
        language="English",
    ),
}

_HEB_NIQQUD_RE = re.compile(r"[\u0591-\u05C7]")
_PUNCT_NOISE_RE = re.compile(r"[,.;:?!\"'״׳()\[\]—–-]+")
_WS_RE = re.compile(r"\s+")
_REF_SECTION_RE = re.compile(r"^(.+?)\s+([0-9]+[ab]|[0-9]+)(?::[0-9]+)?")


def load_books_index(books_json: Path = DEFAULT_BOOKS_JSON) -> List[Dict[str, Any]]:
    """Load the pinned Sefaria ``books.json`` version index.

    :param books_json: Path to ``books.json``.
    :returns: List of version entry dictionaries.
    """
    raw = json.loads(books_json.read_text(encoding="utf-8"))
    return list(raw["books"] if isinstance(raw, dict) else raw)


def download_bilingual_corpora(
    corpora: Sequence[str],
    out_root: Path = DEFAULT_BILINGUAL_ROOT,
    books_json: Path = DEFAULT_BOOKS_JSON,
    local_reuse_root: Optional[Path] = Path("logs/text_finetune_27b/sefaria"),
    max_workers: int = 8,
) -> Dict[str, Any]:
    """Download selected Sefaria bilingual/commentary versions to ``out_root`` (resumable).

    Reuses already-cached JSON files under ``local_reuse_root`` when present instead of
    re-downloading them over the network.

    :param corpora: Keys in :data:`BILINGUAL_SPECS`.
    :param out_root: Destination cache root (recommended on network-attached storage).
    :param books_json: Pinned ``books.json`` path.
    :param local_reuse_root: Existing local Sefaria cache to check first.
    :param max_workers: Concurrent HTTP download workers.
    :returns: Manifest dictionary written to ``out_root / sefaria_bilingual_manifest.json``.
    """
    out_root.mkdir(parents=True, exist_ok=True)
    books = load_books_index(books_json)
    tasks: List[Tuple[str, Dict[str, Any], str]] = []
    for key in corpora:
        spec = BILINGUAL_SPECS[key]
        for entry in _sef.select_versions(books, spec):
            url = entry.get("json_url")
            if not url:
                continue
            rel = _sef.bucket_rel_path(str(url))
            tasks.append((key, dict(entry), rel))

    def _fetch_one(item: Tuple[str, Dict[str, Any], str]) -> Dict[str, Any]:
        key, entry, rel = item
        dest = out_root / rel
        if dest.exists() and dest.stat().st_size > 20:
            data_bytes = dest.read_bytes()
            status = "cached"
        elif local_reuse_root is not None and (local_reuse_root / rel).exists():
            data_bytes = (local_reuse_root / rel).read_bytes()
            _sef._atomic_write(dest, data_bytes)
            status = "reused_local"
        else:
            data_bytes = _sef._http_get(str(entry["json_url"]))
            _sef._atomic_write(dest, data_bytes)
            status = "downloaded"
        parsed = json.loads(data_bytes.decode("utf-8"))
        return {
            "corpus": key,
            "title": entry.get("title"),
            "language": entry.get("language"),
            "versionTitle": entry.get("versionTitle"),
            "licence": parsed.get("license") or "",
            "path": rel,
            "bytes": len(data_bytes),
            "sha256": hashlib.sha256(data_bytes).hexdigest(),
            "status": status,
        }

    records: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut_map = {ex.submit(_fetch_one, t): t for t in tasks}
        for fut in concurrent.futures.as_completed(fut_map):
            key, entry, rel = fut_map[fut]
            try:
                records.append(fut.result())
            except Exception as exc:
                errors.append({"corpus": key, "title": str(entry.get("title")), "error": str(exc)})
                LOG.warning("Failed %s %s: %s", key, entry.get("title"), exc)

    records.sort(key=lambda r: (r["corpus"], str(r["title"])))
    manifest = {
        "corpora": list(corpora),
        "n_texts": len(records),
        "n_errors": len(errors),
        "errors": errors,
        "texts": records,
    }
    (out_root / "sefaria_bilingual_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def load_heldout_canon_sections(canon_diff_paths: Sequence[Path]) -> Set[Tuple[str, str]]:
    """Collect ``(title, section)`` pairs from non-train splits of canonical-comparison files.

    :param canon_diff_paths: Paths to ``canon_diff.jsonl`` files.
    :returns: Set of ``(normalized_title, section_key)`` pairs that must never enter Sefaria training.
    """
    blocked: Set[Tuple[str, str]] = set()
    for path in canon_diff_paths:
        if not path.exists():
            continue
        for row in _rows.read_jsonl(path):
            meta = row.get("meta") or {}
            if meta.get("split") == "train":
                continue
            # Extract ref from assistant JSON target or meta
            ref = str(meta.get("canonical_ref") or meta.get("ref") or "")
            if not ref:
                msgs = row.get("messages") or []
                if len(msgs) >= 3:
                    content = msgs[2].get("content") or ""
                    m_ref = re.search(r'"canonical_ref"\s*:\s*"([^"]+)"', content)
                    if m_ref:
                        ref = m_ref.group(1)
            m = _REF_SECTION_RE.match(ref.strip())
            if m:
                title = m.group(1).strip().lower()
                sec = m.group(2).strip().lower()
                blocked.add((title, sec))
                # Also block adjacent daf side (e.g. 2a <-> 2b) for extra margin
                if sec.endswith("a"):
                    blocked.add((title, sec[:-1] + "b"))
                elif sec.endswith("b"):
                    blocked.add((title, sec[:-1] + "a"))
    return blocked


def strip_for_genizah_orthography(text: str, rng: random.Random) -> str:
    """Apply realistic unvocalized medieval Hebrew/Aramaic Genizah orthography to a canonical text.

    Removes vocalization/cantillation and modern punctuation, and introduces light common
    Rabbinic abbreviations (``אמר רבי`` -> ``אמ' ר'``, ``דאמר`` -> ``דאמ'``) to bridge
    canonical Rabbinic passages and manuscript transcriptions.

    :param text: Canonical Hebrew or Aramaic passage.
    :param rng: Seeded RNG.
    :returns: Unvocalized, lightly abbreviated text.
    """
    s = _HEB_NIQQUD_RE.sub("", text)
    s = _PUNCT_NOISE_RE.sub(" ", s)
    if rng.random() < 0.7:
        s = s.replace("אמר רבי", "אמ' ר'").replace("אמר רב ", "אמ' רב ")
    if rng.random() < 0.5:
        s = s.replace("והוא ", "והוא ").replace("ישראל", "ישר'")
    if rng.random() < 0.4:
        s = s.replace("הקדוש ברוך הוא", "הקב\"ה")
    return _WS_RE.sub(" ", s).strip()


def _section_key(ref: str) -> Tuple[str, str]:
    """Return ``(normalized_title, daf_or_chapter)`` for a Sefaria segment ref."""
    m = _REF_SECTION_RE.match(ref.strip())
    if not m:
        return ("", "")
    return (m.group(1).strip().lower(), m.group(2).strip().lower())


def _approx_tokens(messages: Sequence[Mapping[str, str]]) -> int:
    """Fast character-based token estimate (accurate within ~10% for Qwen Hebrew/English)."""
    total = 0
    for m in messages:
        txt = m.get("content") or ""
        heb = sum(1 for c in txt if "\u0590" <= c <= "\u05FF")
        other = len(txt) - heb
        total += int(heb / 1.9 + other / 3.8) + 8
    return total


def _make_row(
    row_id: str,
    family: str,
    lang_class: str,
    system_prompt: str,
    user_prompt: str,
    assistant_text: str,
    meta_extra: Dict[str, Any],
) -> Dict[str, Any]:
    """Assemble a standard text27b chat training row with explicit provenance metadata."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": assistant_text},
    ]
    meta = {
        "row_id": row_id,
        "family": family,
        "condition": meta_extra.pop("condition", "edition"),
        "lang_class": lang_class,
        "split": "train",
        "novel_round": "v0_3_novel",
        "source": "sefaria",
        "tokens": _approx_tokens(messages),
        **meta_extra,
    }
    return {"messages": messages, "meta": meta}


def align_and_chunk_pair(
    src_text: _sef.CanonText,
    tgt_text: _sef.CanonText,
    blocked_sections: Set[Tuple[str, str]],
    min_src_chars: int = 120,
    max_src_chars: int = 900,
    window_max_segs: int = 4,
) -> List[Dict[str, Any]]:
    """Align source and target ``CanonText`` segments by ``(section, seg)`` and group into natural chunks.

    :param src_text: Source-language canonical text (Hebrew/Aramaic).
    :param tgt_text: Target-language canonical text (English or Modern Hebrew).
    :param blocked_sections: Set of ``(title, section)`` pairs held out for evaluation.
    :param min_src_chars: Minimum source chunk length.
    :param max_src_chars: Maximum source chunk length.
    :param window_max_segs: Maximum segments merged into one chunk.
    :returns: List of aligned chunk dictionaries with ``ref_start``, ``ref_end``, ``src``, ``tgt``.
    """
    tgt_by_key = {(seg.section, seg.seg): seg.text for seg in tgt_text.segments if seg.text.strip()}
    src_title_norm = src_text.title.strip().lower()

    chunks: List[Dict[str, Any]] = []
    buf_refs: List[str] = []
    buf_src: List[str] = []
    buf_tgt: List[str] = []
    cur_sec: Optional[str] = None
    cur_len = 0

    def _flush() -> None:
        nonlocal buf_refs, buf_src, buf_tgt, cur_len
        if buf_src and cur_len >= min_src_chars:
            chunks.append({
                "title": src_text.title,
                "section": cur_sec or "",
                "ref_start": buf_refs[0],
                "ref_end": buf_refs[-1],
                "src": "\n".join(buf_src),
                "tgt": "\n".join(buf_tgt),
                "n_segs": len(buf_src),
            })
        buf_refs, buf_src, buf_tgt, cur_len = [], [], [], 0

    for seg in src_text.segments:
        stxt = seg.text.strip()
        ttxt = tgt_by_key.get((seg.section, seg.seg), "").strip()
        if not stxt or not ttxt:
            _flush()
            continue
        sec_norm = seg.section.split(":")[0].strip().lower()
        if (src_title_norm, sec_norm) in blocked_sections:
            _flush()
            continue
        if cur_sec is not None and seg.section != cur_sec:
            _flush()
        if buf_src and (cur_len + len(stxt) > max_src_chars or len(buf_src) >= window_max_segs):
            _flush()
        cur_sec = seg.section
        buf_refs.append(f"{src_text.title} {seg.section}:{seg.seg}")
        buf_src.append(stxt)
        buf_tgt.append(ttxt)
        cur_len += len(stxt)
    _flush()
    return chunks


def build_interleaved_sefaria_rows(
    bilingual_root: Path = DEFAULT_BILINGUAL_ROOT,
    canon_diff_paths: Sequence[Path] = (Path("logs/text_finetune_27b/v0_2/families/canon_diff.jsonl"),),
    out_path: Path = Path("logs/text_finetune_27b/v0_3_stage_b/families/sefaria_interleaved.jsonl"),
    target_tokens: int = 5_500_000,
    seed: int = 3407,
) -> Dict[str, Any]:
    """Build capped, stratified interleaved Sefaria training rows across all approved corpora.

    Allocates token budget across:
    - Talmud Bavli Aramaic -> English (25%)
    - Talmud Bavli Aramaic -> Modern Hebrew / Steinsaltz (15%)
    - Talmud Bavli + Rashi Gemara argument explanation (10%)
    - Mishnah Mishnaic Hebrew -> English (15%)
    - Mishneh Torah Medieval Hebrew -> English (15%)
    - Midrash Rabbah Classical Hebrew/Aramaic -> English (10%)
    - Targum Aramaic -> English (10%)

    20% of translation rows receive realistic unvocalized/abbreviated Genizah-style
    orthography (``condition="noised_orthography"``) to bridge canonical texts and
    manuscript fragments.

    :param bilingual_root: Root directory containing downloaded Sefaria JSONs and manifest.
    :param canon_diff_paths: Existing ``canon_diff.jsonl`` files for hold-out exclusion.
    :param out_path: Output JSONL path.
    :param target_tokens: Total approximate token budget for the interleaved Sefaria slice.
    :param seed: Deterministic random seed.
    :returns: Build report dictionary with counts per bucket and hold-out skips.
    """
    rng = random.Random(seed)
    man = json.loads((bilingual_root / "sefaria_bilingual_manifest.json").read_text(encoding="utf-8"))
    by_corpus_title: Dict[str, Dict[str, Path]] = {}
    for ent in man.get("texts") or []:
        by_corpus_title.setdefault(ent["corpus"], {})[ent["title"]] = bilingual_root / ent["path"]

    blocked = load_heldout_canon_sections(canon_diff_paths)
    LOG.info("Loaded %d blocked canonical sections from hold-outs", len(blocked))

    sys_tr = "You are a specialist in classical Jewish texts, Cairo Genizah manuscripts, Aramaic, Hebrew, and Judaeo-Arabic. Translate accurately and faithfully without inventing details not present in the source."
    sys_gem = "You are a scholar of Rabbinic literature and the Cairo Genizah. Explain the Aramaic/Hebrew passage clearly, identifying its legal or textual argument faithfully from the supplied text."

    buckets: Dict[str, List[Dict[str, Any]]] = {
        "bavli_ar_en": [],
        "bavli_ar_he_modern": [],
        "bavli_rashi_explain": [],
        "mishnah_he_en": [],
        "mishneh_torah_he_en": [],
        "midrash_rabbah_he_en": [],
        "targum_ar_en": [],
    }

    def _add_pair_bucket(
        bucket_key: str,
        src_corpus: str,
        tgt_corpus: str,
        lang_class: str,
        src_lang_label: str,
        tgt_lang_label: str,
        family: str,
        strip_prefix_tgt: str = "",
        rashi_map: Optional[Dict[str, Path]] = None,
    ) -> None:
        src_map = by_corpus_title.get(src_corpus, {})
        tgt_map = by_corpus_title.get(tgt_corpus, {})
        for title, src_p in sorted(src_map.items()):
            tgt_title = (strip_prefix_tgt + title) if strip_prefix_tgt else title
            tgt_p = tgt_map.get(tgt_title)
            if not tgt_p:
                continue
            src_ct = _sef.load_version(src_p, src_corpus)
            tgt_ct = _sef.load_version(tgt_p, tgt_corpus)
            chunks = align_and_chunk_pair(src_ct, tgt_ct, blocked)
            rashi_by_ref: Dict[str, str] = {}
            if rashi_map and ("Rashi on " + title) in rashi_map:
                rashi_ct = _sef.load_version(rashi_map["Rashi on " + title], "bavli_rashi")
                for seg in rashi_ct.segments:
                    # Rashi section on Talmud is e.g. "2a:1" (daf:line) -> map to "<title> 2a:1"
                    key_ref = f"{title} {seg.section}"
                    if seg.text.strip():
                        rashi_by_ref[key_ref] = (rashi_by_ref.get(key_ref, "") + " " + seg.text.strip()).strip()

            for idx, ch in enumerate(chunks):
                noisy = rng.random() < 0.20
                src_str = strip_for_genizah_orthography(ch["src"], rng) if noisy else ch["src"]
                cond = "noised_orthography" if noisy else "edition"
                rid = f"sef_{bucket_key}_{hashlib.sha1((ch['ref_start'] + '|' + ch['ref_end']).encode()).hexdigest()[:12]}"

                if rashi_map is not None:
                    # Emit Rashi-assisted Gemara explanation when Rashi covers ref_start
                    r_txt = rashi_by_ref.get(ch["ref_start"], "")
                    if len(r_txt) >= 60:
                        r_short = r_txt[:900]
                        user = (
                            f"Read this Babylonian Talmud passage ({ch['ref_start']}–{ch['ref_end']}) together with Rashi's commentary, "
                            f"and translate and explain the Gemara's argument in clear English.\n\n"
                            f"<document>\n{src_str}\n</document>\n\n"
                            f"<commentary source=\"Rashi\">\n{r_short}\n</commentary>"
                        )
                        buckets["bavli_rashi_explain"].append(
                            _make_row(
                                rid + "_rashi",
                                "sefaria_explain_gemara",
                                lang_class,
                                sys_gem,
                                user,
                                ch["tgt"],
                                {"title": title, "ref_start": ch["ref_start"], "ref_end": ch["ref_end"], "condition": cond},
                            )
                        )

                if tgt_lang_label == "Modern Hebrew":
                    user = (
                        f"Translate and elucidate this {src_lang_label} passage into clear Modern Hebrew.\n\n"
                        f"<document>\n{src_str}\n</document>"
                    )
                else:
                    user = (
                        f"Translate this {src_lang_label} passage into faithful, idiomatic English.\n\n"
                        f"<document>\n{src_str}\n</document>"
                    )
                buckets[bucket_key].append(
                    _make_row(
                        rid,
                        family,
                        lang_class,
                        sys_tr,
                        user,
                        ch["tgt"],
                        {"title": title, "ref_start": ch["ref_start"], "ref_end": ch["ref_end"], "condition": cond},
                    )
                )

    _add_pair_bucket(
        "bavli_ar_en", "bavli_ar", "bavli_en", "ARAM", "Talmudic Aramaic and Mishnaic Hebrew", "English",
        "sefaria_translate_en", rashi_map=by_corpus_title.get("bavli_rashi", {}),
    )
    _add_pair_bucket(
        "bavli_ar_he_modern", "bavli_ar", "bavli_steinsaltz_he", "ARAM", "Talmudic Aramaic", "Modern Hebrew",
        "sefaria_translate_he", strip_prefix_tgt="Steinsaltz on ",
    )
    _add_pair_bucket(
        "mishnah_he_en", "mishnah_he", "mishnah_en", "HE", "Mishnaic Hebrew", "English", "sefaria_translate_en"
    )
    _add_pair_bucket(
        "mishneh_torah_he_en", "mishneh_torah_he", "mishneh_torah_en", "HE", "Medieval Rabbinic Hebrew (Mishneh Torah)", "English",
        "sefaria_translate_en",
    )
    _add_pair_bucket(
        "midrash_rabbah_he_en", "midrash_rabbah_he", "midrash_rabbah_en", "HE", "Classical Rabbinic Hebrew and Aramaic (Midrash)", "English",
        "sefaria_translate_en",
    )
    _add_pair_bucket(
        "targum_ar_en", "targum_ar", "targum_en", "ARAM", "Aramaic Targum", "English", "sefaria_translate_en"
    )

    weights = {
        "bavli_ar_en": 0.25,
        "bavli_ar_he_modern": 0.15,
        "bavli_rashi_explain": 0.10,
        "mishnah_he_en": 0.15,
        "mishneh_torah_he_en": 0.15,
        "midrash_rabbah_he_en": 0.10,
        "targum_ar_en": 0.10,
    }

    selected: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {"blocked_sections": len(blocked), "target_tokens": target_tokens, "buckets": {}}
    for bkey, share in weights.items():
        pool = buckets[bkey]
        # Stratified round-robin by title so every tractate/book is evenly represented
        by_t: Dict[str, List[Dict[str, Any]]] = {}
        for r in pool:
            by_t.setdefault(str(r["meta"]["title"]), []).append(r)
        for lst in by_t.values():
            rng.shuffle(lst)
        titles = sorted(by_t)
        rng.shuffle(titles)
        interleaved: List[Dict[str, Any]] = []
        idx = 0
        while True:
            added = False
            for t in titles:
                if idx < len(by_t[t]):
                    interleaved.append(by_t[t][idx])
                    added = True
            if not added:
                break
            idx += 1

        cap = int(target_tokens * share)
        kept: List[Dict[str, Any]] = []
        tok_sum = 0
        for r in interleaved:
            t_est = int(r["meta"]["tokens"])
            if tok_sum + t_est > cap and kept:
                continue
            kept.append(r)
            tok_sum += t_est
            if tok_sum >= cap:
                break
        selected.extend(kept)
        report["buckets"][bkey] = {
            "pool_rows": len(pool),
            "selected_rows": len(kept),
            "selected_tokens": tok_sum,
            "titles": len({r["meta"]["title"] for r in kept}),
        }

    rng.shuffle(selected)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in selected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    report["total_selected_rows"] = len(selected)
    report["total_selected_tokens"] = sum(int(r["meta"]["tokens"]) for r in selected)
    (out_path.parent / "sefaria_interleaved_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for downloading and building Sefaria interleaved rows."""
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    dl = sub.add_parser("download", help="Download bilingual Sefaria corpora to NAS cache")
    dl.add_argument("--out-root", type=Path, default=DEFAULT_BILINGUAL_ROOT)
    dl.add_argument("--books-json", type=Path, default=DEFAULT_BOOKS_JSON)
    dl.add_argument("--corpora", nargs="*", default=list(BILINGUAL_SPECS.keys()))
    dl.add_argument("--workers", type=int, default=8)

    bd = sub.add_parser("build", help="Build holdout-filtered interleaved Sefaria JSONL")
    bd.add_argument("--bilingual-root", type=Path, default=DEFAULT_BILINGUAL_ROOT)
    bd.add_argument("--out", type=Path, default=Path("logs/text_finetune_27b/v0_3_stage_b/families/sefaria_interleaved.jsonl"))
    bd.add_argument("--target-tokens", type=int, default=5_500_000)
    bd.add_argument("--seed", type=int, default=3407)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.cmd == "download":
        man = download_bilingual_corpora(args.corpora, out_root=args.out_root, books_json=args.books_json, max_workers=args.workers)
        print(json.dumps({k: man[k] for k in ("n_texts", "n_errors")}, indent=2))
        return 0
    rep = build_interleaved_sefaria_rows(
        bilingual_root=args.bilingual_root,
        out_path=args.out,
        target_tokens=args.target_tokens,
        seed=args.seed,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
