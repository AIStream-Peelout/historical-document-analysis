# File name: stage_b_builders.py
# Date: 12/18/26
# Author: Isaac Godfried.
"""Stage B builders for the predominantly-new Genizah + interleaved Sefaria 27B run.

Provides deterministic, rule-derived builders for:
1. Evidence-tagged catalogue records (every person, place, and date paired with its verbatim
   input span via :class:`eval_metrics.TolerantSource` and :func:`eval_metrics.year_hits`;
   outside scholar knowledge removed unless supporting literature is supplied).
2. Rule-derived calendar-working reasoning rows (Seleucid, Anno Mundi, Hijri, and Hebrew
   letter-numerals) balanced with explicit "no date stated" abstention rows.
3. Noisy machine-read number-damage repair (marking numerals destroyed in a read as
   ``[unreadable]`` instead of training the model to guess them).
4. Novel Arabic Papyrology Database documentary rows (Arabic script + Hebrew-script
   transliteration).
5. Novel Genizah pairs (December PGP export, Aodeh v2.1, Frenkel, Friedman, Klein, and
   new canonical-difference rows), strictly checked against the v0_3 hold-outs.
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from src.finetuning.text27b import eval_metrics as em
from src.finetuning.text27b import holdouts as _ho
from src.finetuning.text27b import rows as _rows
from src.finetuning.text27b import scorer as _scorer
from src.finetuning.text27b import textnorm as _tn

LOG = logging.getLogger(__name__)

EVIDENCE_CATALOGUE_SYSTEM = (
    "You are a Cairo Genizah cataloguing specialist. Extract a structured JSON catalogue record "
    "strictly from the supplied document text. Every person, place, and date MUST include its exact "
    "verbatim quote from the document. Never invent outside historical knowledge, names, places, or "
    "dates that are not present in the document text."
)

EVIDENCE_CATALOGUE_USER_TMPL = (
    "Catalogue this {lang_label} document strictly from what is written in <document>. "
    "Return ONLY one valid JSON object with the keys:\n"
    "- document_type: one of \"Letter\", \"Legal document\", \"List or table\", \"Literary text\", "
    "\"State document\", \"Unknown\".\n"
    "- date: {{\"quote\": exact date line copied from <document> or null, "
    "\"calendar\": \"Seleucid\"|\"Anno Mundi\"|\"Hijri\"|null, "
    "\"original\": original date string or null, "
    "\"year_ce_start\": integer CE year or null, \"year_ce_end\": integer CE year or null}}. "
    "Leave all date fields null if no date is explicitly written in <document>.\n"
    "- origin: {{\"name\": string, \"quote\": exact span from <document>}} or null.\n"
    "- destination: {{\"name\": string, \"quote\": exact span from <document>}} or null.\n"
    "- places_mentioned: list of {{\"name\": string, \"quote\": exact span from <document>}} (or []).\n"
    "- people: list of {{\"name\": string, \"role\": string, \"quote\": exact name span from <document>}} "
    "(list EVERY person named in <document>; [] if none).\n"
    "- summary: 1-3 concise sentences describing ONLY facts, people, places, and dates explicitly present in <document>. "
    "Do NOT add outside scholarly dates, archive names, or people/places not written in <document>.\n\n"
    "<document>\n{text}\n</document>"
)

FLAT_CATALOGUE_SYSTEM = (
    "You are an expert philologist and historian of the Cairo Genizah, fluent in Judaeo-Arabic, "
    "Arabic, Hebrew and Aramaic documents. Follow the instruction exactly and do not invent facts, "
    "names, places, or dates that the document text itself does not support."
)

FLAT_CATALOGUE_USER_TMPL = (
    "Catalogue this {lang_label} document strictly from the text below. Return ONLY one valid JSON object "
    "with the keys: document_type, languages, date_text, date_year_ce, date_year_ce_max, "
    "origin_place, destination_place, people, places, summary. Use null or [] for any field not "
    "explicitly stated in the document.\n\n"
    "<document>\n{text}\n</document>"
)

DATE_WORKING_SYSTEM = (
    "You are a specialist in medieval Jewish and Islamic documentary chronology (Seleucid, "
    "Anno Mundi, and Hijri calendars). Quote the exact date phrase from the document if present, "
    "show the calendar conversion step by step, and return a JSON object with keys: date_stated, "
    "quote, calendar, original_year, year_ce_start, year_ce_end."
)

DATE_WORKING_USER_TMPL = (
    "Determine whether this {lang_label} document states an explicit year or calendar date in the "
    "text itself. If stated, quote the exact phrase and convert it to the Common Era; if not stated, "
    "set date_stated to false and all other fields to null.\n\n"
    "<document>\n{text}\n</document>"
)

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")
_ABBREV_END_RE = re.compile(r"\b(?:b|ca|c|f|fol|no|p|pp|r|v|d|l|ln|ed|vol|st|dr|mr|ms)\.$", re.I)
_PGP_META_PREFIX_RE = re.compile(r"(?:^|\n)\s*(?:Description from PGPID\s+\d+\s*:|See also PGPID\s+\d+\.?)\s*", re.I)
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A]")
_HEBREW_LETTER_RE = re.compile(r"[\u05D0-\u05EA]")
_ENGLISH_STOP_RE = re.compile(r"\b(the|and|of|to|from|in|for|with|letter|fragment|document|receipt|tax|contract|account)\b", re.I)
_GERMAN_FRENCH_RE = re.compile(r"\b(und|der|die|das|ein|eine|eines|mit|von|für|quittung|brief|steuern|lettre|reçu|contrat|fragment de|compte)\b", re.I)
_STANDALONE_INT_RE = re.compile(r"(?<![A-Za-z0-9/.-])(\d{1,4})(?![A-Za-z0-9/.-])")
_MARKER_BEFORE_INT_RE = re.compile(r"(?:§|\blines?|\blns?\.|\bfol\.|\bfolio|\bpp?\.|\bPGPID|\bdoc\.|\bno\.|\b#|\()\s*$", re.I)
_FRIEDMAN_COMMENTARY_RE = re.compile(r"(?:\n|^)\s*(?:הערות|פירוש|הערה|לשורה|שורה\s+\d+|Notes?:)\b.*$", re.S | re.I)
_KLEIN_MS_E_RE = re.compile(r"\bMS\.?\s*E\b|T-S\s+B8\.(?:4|6|7|9|10|11|12)|T-S\s+B6\.6|T-S\s+AS\s+70\.209", re.I)


def approx_tokens(messages: Sequence[Mapping[str, str]]) -> int:
    """Estimate Qwen token count for chat messages.

    :param messages: List of chat message dicts.
    :returns: Approximate rendered token count.
    """
    total = 0
    for m in messages:
        txt = m.get("content") or ""
        sem = sum(1 for c in txt if ("\u0590" <= c <= "\u05FF") or ("\u0600" <= c <= "\u06FF"))
        other = len(txt) - sem
        total += int(sem / 1.9 + other / 3.8) + 8
    return total


def _norm_era_name(era: str) -> str:
    """Map internal era code to human-readable calendar name."""
    return {"AM": "Anno Mundi", "AMs": "Anno Mundi (short)", "SEL": "Seleucid", "HIJ": "Hijri", "AH": "Hijri"}.get(era, era)


def _date_step_explanation(hit: em.YearHit) -> Tuple[int, int, str]:
    """Return ``(ce_lo, ce_hi, step_text)`` for one deterministic :class:`em.YearHit`.

    :param hit: Matched year hit from ``eval_metrics.year_hits``.
    :returns: Common-Era start year, end year, and concise rule-derived arithmetic explanation.
    """
    if hit.era == "AM":
        lo, hi = hit.ce_lo, hit.ce_hi
        expl = f"Anno Mundi year {hit.value}: subtract 3760/3761 -> {lo}–{hi} CE."
    elif hit.era == "AMs":
        yr = hit.value + 240
        lo, hi = yr - 1, yr
        expl = f"Short Anno Mundi year {hit.value} (5{hit.value:03d} AM): add 240 (minus 1 for autumn overlap) -> {lo}–{hi} CE."
    elif hit.era == "SEL":
        lo, hi = hit.ce_lo, hit.ce_hi
        expl = f"Seleucid year {hit.value}: subtract 311/312 -> {lo}–{hi} CE."
    elif hit.era in ("HIJ", "AH"):
        lo, hi = hit.ce_lo, hit.ce_hi
        expl = f"Hijri year {hit.value}: convert lunar year (622 + {hit.value} × 32/33) -> {lo}–{hi} CE."
    else:
        lo, hi = hit.ce_lo, hit.ce_hi
        expl = f"Year {hit.value} ({hit.era}) -> {lo}–{hi} CE."
    return lo, hi, expl


def _find_verbatim_token_span(candidate: str, source_text: str) -> str:
    """Find the best verbatim word or phrase in ``source_text`` supporting ``candidate``.

    :param candidate: Latin-script place or person name.
    :param source_text: Raw source document text.
    :returns: Matching verbatim substring from ``source_text``, or empty string if not isolated.
    """
    cand_low = candidate.lower()
    for tok in re.findall(r"[^\s,.;:()\[\]\"']+", source_text):
        if len(tok) < 2:
            continue
        if _scorer.candidate_grounded(cand_low, _scorer.SourceIndex.of(tok)):
            return tok
    return ""


_FINALS_FOLD = str.maketrans("ךםןףץ", "כמנפצ")


def _restore_verbatim_quote(norm_span: str, source_text: str) -> str:
    """Map a normalized/final-folded span back to exact verbatim token(s) in ``source_text``.

    :param norm_span: Matched span (possibly final-letter folded by ``TolerantSource``).
    :param source_text: Original document text shown to the model.
    :returns: Exact verbatim token(s) present in ``source_text``, or empty string if not found.
    """
    if not norm_span:
        return ""
    if norm_span in source_text:
        return norm_span
    src_tokens = re.findall(r"[^\s,.;:()\[\]\"']+", source_text)
    norm_to_raw: Dict[str, str] = {}
    for tok in src_tokens:
        key = re.sub(r"[\u0591-\u05C7\u064B-\u065F\u0670]", "", tok).translate(_FINALS_FOLD)
        if key and key not in norm_to_raw:
            norm_to_raw[key] = tok
    parts = norm_span.split()
    restored: List[str] = []
    for p in parts:
        pk = p.translate(_FINALS_FOLD)
        if pk in norm_to_raw:
            restored.append(norm_to_raw[pk])
        else:
            hit = next((raw for k, raw in norm_to_raw.items() if pk in k), "")
            if hit:
                restored.append(hit)
    return " ".join(restored)


def filter_summary_to_evidenced(
    description: str,
    source_text: str,
    scholars: Set[str],
    tol: Optional[em.TolerantSource] = None,
) -> Tuple[str, int, int]:
    """Keep only summary sentences whose named specifics are grounded in ``source_text``.

    :param description: Scholar-written description.
    :param source_text: Exact document text shown to the model (edition, read, or noised).
    :param scholars: Set of scholar surnames ignored by the specifics checker.
    :param tol: Optional pre-built :class:`em.TolerantSource`.
    :returns: ``(evidenced_summary, kept_sentences, dropped_sentences)``.
    """
    desc = _PGP_META_PREFIX_RE.sub("", (description or "").strip()).strip()
    if not desc:
        return "", 0, 0
    raw_parts = [s.strip() for s in _SENT_SPLIT_RE.split(desc) if s.strip()]
    sents: List[str] = []
    for part in raw_parts:
        if sents and _ABBREV_END_RE.search(sents[-1]):
            sents[-1] = sents[-1] + " " + part
        else:
            sents.append(part)
    kept: List[str] = []
    dropped = 0
    for sent in sents:
        if len(sent) < 12 or re.match(r"^\d{3,4}\)?\.?$", sent):
            dropped += 1
            continue
        sp = _scorer.specifics_split(sent, source_text, desc, scholar_names=scholars)
        unsupp = int(sp.get("unsupported_tolerant", sp["in_ref_only"] + sp["in_neither"]))
        if unsupp == 0:
            kept.append(sent)
        else:
            dropped += 1
    return " ".join(kept).strip(), len(kept), dropped


def build_evidence_catalogue_target(
    source_text: str,
    doc_type: Optional[str],
    description: str,
    people_names: Sequence[str],
    place_names: Sequence[str],
    ref_ce_years: Sequence[int],
    scholars: Set[str],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build one evidence-tagged catalogue JSON target strictly verified against ``source_text``.

    Every person, place, and date kept in the target carries an exact verbatim substring from
    ``source_text``. Any item without a verified span is excluded from the evidenced target.

    :param source_text: Exact document text shown in the user turn.
    :param doc_type: Document type label (e.g. ``Letter``, ``Legal document``).
    :param description: Scholar description text.
    :param people_names: Candidate people names from metadata/description.
    :param place_names: Candidate place names from metadata/description.
    :param ref_ce_years: Known Common Era year(s) for verifying date hits (optional).
    :param scholars: Set of scholar surnames.
    :returns: ``(target_obj, stats_dict)``.
    """
    tol = em.TolerantSource(source_text)
    hits = em.year_hits(source_text)

    # 1. Verify date strictly in source_text
    date_obj: Dict[str, Any] = {
        "quote": None,
        "original": None,
        "calendar": None,
        "year_ce_start": None,
        "year_ce_end": None,
    }
    matched_hit: Optional[em.YearHit] = None
    if hits:
        if ref_ce_years:
            matched_hit = em.match_year_hit(hits, min(ref_ce_years), max(ref_ce_years), tol=3)
        else:
            # Accept unambiguous non-short hit when no external CE ref is required
            matched_hit = next((h for h in hits if h.era != "AMs"), None)
    if matched_hit is not None:
        lo, hi, _ = _date_step_explanation(matched_hit)
        date_obj = {
            "quote": matched_hit.snippet.strip(),
            "original": str(matched_hit.value),
            "calendar": _norm_era_name(matched_hit.era),
            "year_ce_start": lo,
            "year_ce_end": hi,
        }

    # 2. Verify people strictly in source_text with verbatim quote
    evidenced_people: List[Dict[str, str]] = []
    seen_p: Set[str] = set()
    dropped_people = 0
    for name in people_names:
        nm = (name or "").strip()
        if not nm or nm.lower() in seen_p:
            continue
        seen_p.add(nm.lower())
        res = tol.person_supported(nm)
        if res is not None:
            span = res[1].strip() if len(res) > 1 and res[1] else ""
            verbatim = _restore_verbatim_quote(span, source_text)
            if verbatim:
                evidenced_people.append({"name": nm, "role": "mentioned", "quote": verbatim})
            else:
                dropped_people += 1
        else:
            dropped_people += 1

    # 3. Verify places strictly in source_text with verbatim quote
    idx = _scorer.SourceIndex.of(source_text)
    evidenced_places: List[Dict[str, str]] = []
    seen_pl: Set[str] = set()
    dropped_places = 0
    for pl in place_names:
        pn = (pl or "").strip()
        if not pn or pn.lower() in seen_pl:
            continue
        seen_pl.add(pn.lower())
        res = tol.support(pn.lower())
        if res is not None:
            span = res[1].strip() if len(res) > 1 and res[1] else ""
            verbatim = _restore_verbatim_quote(span, source_text) or _find_verbatim_token_span(pn, source_text)
            if verbatim:
                evidenced_places.append({"name": pn, "quote": verbatim})
            else:
                dropped_places += 1
        elif _scorer.candidate_grounded(pn.lower(), idx):
            span = _find_verbatim_token_span(pn, source_text)
            if span:
                evidenced_places.append({"name": pn, "quote": span})
            else:
                dropped_places += 1
        else:
            dropped_places += 1

    # 4. Evidenced summary (concise, never repetitive boilerplate)
    ev_summary, kept_s, dropped_s = filter_summary_to_evidenced(description, source_text, scholars, tol=tol)
    if not ev_summary:
        ev_summary = f"{doc_type or 'Document'} fragment."

    target = {
        "document_type": doc_type or "Unknown",
        "date": date_obj,
        "origin": None,
        "destination": None,
        "places_mentioned": evidenced_places,
        "people": evidenced_people,
        "summary": ev_summary,
    }
    stats = {
        "date_stated": matched_hit is not None,
        "date_hit": matched_hit,
        "people_kept": len(evidenced_people),
        "people_dropped": dropped_people,
        "places_kept": len(evidenced_places),
        "places_dropped": dropped_places,
        "summary_sents_kept": kept_s,
        "summary_sents_dropped": dropped_s,
    }
    return target, stats


def build_grounded_flat_catalogue_target(
    ev_target: Mapping[str, Any],
    languages: Sequence[str],
) -> Dict[str, Any]:
    """Convert an evidenced span-quoted catalogue target into the standard flat catalogue schema.

    Every date, person, place, and summary sentence is inherited directly from the strictly
    verified ``ev_target`` so zero ungrounded outside facts enter the flat target.

    :param ev_target: Output dict from :func:`build_evidence_catalogue_target`.
    :param languages: Document language label(s) (e.g. ``["Judaeo-Arabic"]``).
    :returns: Grounded flat-schema catalogue dictionary.
    """
    date_obj = ev_target.get("date") or {}
    cal = date_obj.get("calendar")
    orig = date_obj.get("original")
    date_text = f"{orig} ({cal})" if orig and cal else (orig or date_obj.get("quote"))
    return {
        "document_type": ev_target.get("document_type") or "Unknown",
        "languages": list(languages) if languages else ["Unknown"],
        "date_text": date_text,
        "date_year_ce": date_obj.get("year_ce_start"),
        "date_year_ce_max": date_obj.get("year_ce_end"),
        "origin_place": (ev_target.get("origin") or {}).get("name") if isinstance(ev_target.get("origin"), dict) else None,
        "destination_place": (ev_target.get("destination") or {}).get("name") if isinstance(ev_target.get("destination"), dict) else None,
        "people": [
            {"name": p["name"], "role": p.get("role") or "mentioned"}
            for p in (ev_target.get("people") or [])
            if isinstance(p, dict) and p.get("name")
        ],
        "places": [
            pl["name"]
            for pl in (ev_target.get("places_mentioned") or [])
            if isinstance(pl, dict) and pl.get("name")
        ],
        "summary": ev_target.get("summary") or "Document fragment.",
    }


def read_alignment_ok(edition_text: str, read_text: str) -> bool:
    """Return True when a machine transcription has minimal length and 3-gram overlap with its edition.

    Prevents training machine-read translation rows on severely truncated or misaligned reads
    that induce repetition loops, while every document still enters training via its clean edition.

    :param edition_text: Clean scholarly transcription.
    :param read_text: Machine transcription candidate.
    :returns: True when ``read_text`` aligns plausibly with ``edition_text``.
    """
    ed = re.sub(r"\s+", " ", (edition_text or "").strip())
    rd = re.sub(r"\s+", " ", (read_text or "").strip())
    if len(rd) < 60 or len(ed) < 40:
        return False
    ratio = len(rd) / max(1, len(ed))
    if ratio < 0.25 or ratio > 2.5:
        return False
    ed_3 = {ed[i : i + 3] for i in range(len(ed) - 2)}
    rd_3 = {rd[i : i + 3] for i in range(len(rd) - 2)}
    if not ed_3 or not rd_3:
        return False
    overlap = len(ed_3 & rd_3) / min(len(ed_3), len(rd_3))
    return overlap >= 0.18


def build_date_working_row(
    row_id: str,
    source_text: str,
    lang_class: str,
    lang_label: str,
    hit: Optional[em.YearHit],
    meta_extra: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a hybrid-thinking date-extraction row with rule-derived calendar arithmetic.

    :param row_id: Unique row identifier.
    :param source_text: Input document text.
    :param lang_class: Language class code (``JA``, ``AR``, ``HE``, ``ARAM``).
    :param lang_label: Human-readable language label.
    :param hit: Verified :class:`em.YearHit` in ``source_text``, or ``None`` for abstention rows.
    :param meta_extra: Extra metadata fields (``pgpid``, ``novel_round``, ``source``, etc.).
    :returns: Chat row dict with ``<think>...</think>`` working followed by JSON.
    """
    if hit is not None:
        lo, hi, expl = _date_step_explanation(hit)
        cal_name = _norm_era_name(hit.era)
        think = (
            f"Scanning the document for an explicit date formula.\n"
            f"Found verbatim date span: \"{hit.snippet.strip()}\".\n"
            f"Calendar era: {cal_name}; parsed year: {hit.value}.\n"
            f"Conversion: {expl}"
        )
        ans_obj = {
            "date_stated": True,
            "quote": hit.snippet.strip(),
            "calendar": cal_name,
            "original_year": hit.value,
            "year_ce_start": lo,
            "year_ce_end": hi,
        }
    else:
        think = "Scanning the document for an explicit calendar era or year formula. None is stated in the text."
        ans_obj = {
            "date_stated": False,
            "quote": None,
            "calendar": None,
            "original_year": None,
            "year_ce_start": None,
            "year_ce_end": None,
        }
    assistant = f"<think>\n{think}\n</think>\n{json.dumps(ans_obj, ensure_ascii=False)}"
    messages = [
        {"role": "system", "content": DATE_WORKING_SYSTEM},
        {"role": "user", "content": DATE_WORKING_USER_TMPL.format(lang_label=lang_label, text=source_text)},
        {"role": "assistant", "content": assistant},
    ]
    meta = {
        "row_id": row_id,
        "family": "date_working",
        "condition": meta_extra.pop("condition", "edition"),
        "lang_class": lang_class,
        "split": "train",
        "thinking_enabled": True,
        "date_stated": hit is not None,
        "tokens": approx_tokens(messages),
        **meta_extra,
    }
    return {"messages": messages, "meta": meta}


def repair_read_target_numbers(
    edition_text: str,
    read_text: str,
    target_text: str,
) -> Tuple[str, int]:
    """Replace numerals in ``target_text`` that were destroyed in ``read_text`` with ``[unreadable]``.

    Only replaces standalone integer tokens (>= 3, excluding tiny ambiguous numbers 1 and 2)
    that appear in the target AND whose numeric value is absent from ``read_text`` (checked via
    :func:`eval_metrics.extract_numbers` which covers digits, Arabic-Indic digits, and words)
    while present in the clean ``edition_text``.

    :param edition_text: Clean human transcription.
    :param read_text: Machine transcription or noised edition shown to the model.
    :param target_text: Human translation target.
    :returns: ``(repaired_target_text, n_replaced)``.
    """
    if not read_text or not target_text:
        return target_text, 0
    ed_nums = set(em.extract_numbers(edition_text)) if edition_text else set()
    read_nums = set(em.extract_numbers(read_text))
    # Also include raw digit integers present anywhere in read_text (and Arabic-Indic normalized)
    ar_trans = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
    read_digits = {int(m) for m in re.findall(r"\d+", read_text.translate(ar_trans))}
    ed_digits = {int(m) for m in re.findall(r"\d+", (edition_text or "").translate(ar_trans))}
    present_in_read = read_nums | {float(x) for x in read_digits}
    present_in_ed = ed_nums | {float(x) for x in ed_digits}

    replaced = 0

    def _sub(match: re.Match) -> str:
        nonlocal replaced
        val = int(match.group(1))
        if val < 3 or val >= 1000:  # avoid ambiguous "1"/"2" and CE years (1000-1999)
            return match.group(0)
        before = target_text[max(0, match.start() - 16) : match.start()]
        if _MARKER_BEFORE_INT_RE.search(before):
            return match.group(0)
        if float(val) in present_in_read:
            return match.group(0)
        if edition_text and float(val) not in present_in_ed:
            return match.group(0)
        replaced += 1
        return "[unreadable]"

    out = _STANDALONE_INT_RE.sub(_sub, target_text)
    return out, replaced


def _is_english_summary(text: str) -> bool:
    """Heuristically distinguish English APD summaries from German/French ones."""
    s = (text or "").strip()
    if len(s) < 20:
        return False
    en_hits = len(_ENGLISH_STOP_RE.findall(s))
    de_fr_hits = len(_GERMAN_FRENCH_RE.findall(s))
    return en_hits >= 2 and en_hits > de_fr_hits


def _apd_arabic_text(rec: Mapping[str, Any]) -> str:
    """Extract clean Arabic line text from an Arabic Papyrology Database record."""
    t = rec.get("text")
    if isinstance(t, dict):
        lines = t.get("lines") or []
        parts = [str(ln.get("text") or "").strip() for ln in lines if isinstance(ln, dict) and str(ln.get("text") or "").strip()]
        return "\n".join(parts)
    if isinstance(t, str):
        return t.strip()
    return ""


def build_apd_rows(
    apd_jsonl: Path,
    holdouts: _ho.Holdouts,
    scholars: Set[str],
    out_path: Path,
    seed: int = 3407,
) -> Dict[str, Any]:
    """Build novel Arabic Papyrology Database catalogue & date-working rows (Arabic + Hebrew script).

    :param apd_jsonl: Path to ``apd/documents.jsonl``.
    :param holdouts: v0_3 hold-out manifest.
    :param scholars: Scholar surname set.
    :param out_path: Destination JSONL file.
    :param seed: RNG seed for balancing undated abstention rows.
    :returns: Build statistics dictionary.
    """
    rng = random.Random(seed)
    rows_out: List[Dict[str, Any]] = []
    stats = Counter()
    undated_candidates: List[Tuple[str, str, str, str]] = []

    for rec in _rows.read_jsonl(apd_jsonl):
        doc_id = str(rec.get("doc_id") or "")
        inv = str(rec.get("inventory") or rec.get("title") or "")
        if holdouts.is_held(None, inv, None):
            stats["skipped_holdout"] += 1
            continue
        ar_text = _apd_arabic_text(rec)
        if len(_ARABIC_LETTER_RE.findall(ar_text)) < 40:
            stats["skipped_short"] += 1
            continue
        stats["eligible_docs"] += 1

        kind = str(rec.get("kind") or "").split(";")[0].strip() or "Document"
        place_raw = str(rec.get("place") or "").split("TM=")[0].strip()
        places = [place_raw] if place_raw and "unknown" not in place_raw.lower() else []
        date_str = str(rec.get("date") or "")
        ce_years = [int(y) for y in re.findall(r"\b(6\d\d|7\d\d|8\d\d|9\d\d|1\d\d\d)\b", date_str)]
        summary = str(rec.get("summary") or "").strip()

        # Produce both Arabic script and Hebrew-script transliteration (rescript)
        ja_rescript = _tn.transliterate_ar_to_ja(ar_text)
        variants = [
            ("edition", "AR", "Arabic", ar_text),
            ("edition_rescript", "AR", "Arabic written in Hebrew script", ja_rescript),
        ]

        # 1. Grounded catalogue rows (50% aligned span-quoted, 50% grounded flat schema) when summary is English
        if _is_english_summary(summary):
            stats["english_summary_docs"] += 1
            use_flat = (int(hashlib.sha1(doc_id.encode("utf-8")).hexdigest()[:8], 16) % 2) == 1
            for cond, lc, llabel, txt in variants:
                tgt_obj, cst = build_evidence_catalogue_target(
                    txt, kind, summary, [], places, ce_years, scholars
                )
                if use_flat:
                    flat_obj = build_grounded_flat_catalogue_target(tgt_obj, ["Arabic"])
                    messages = [
                        {"role": "system", "content": FLAT_CATALOGUE_SYSTEM},
                        {"role": "user", "content": FLAT_CATALOGUE_USER_TMPL.format(lang_label=llabel, text=txt)},
                        {"role": "assistant", "content": json.dumps(flat_obj, ensure_ascii=False)},
                    ]
                    fam_name = "catalogue_json"
                else:
                    messages = [
                        {"role": "system", "content": EVIDENCE_CATALOGUE_SYSTEM},
                        {"role": "user", "content": EVIDENCE_CATALOGUE_USER_TMPL.format(lang_label=llabel, text=txt)},
                        {"role": "assistant", "content": json.dumps(tgt_obj, ensure_ascii=False)},
                    ]
                    fam_name = "catalogue_json_evidenced"
                rows_out.append({
                    "messages": messages,
                    "meta": {
                        "row_id": f"apd_cat_{cond}_{doc_id}",
                        "doc_id": doc_id,
                        "family": fam_name,
                        "condition": cond,
                        "lang_class": lc,
                        "split": "train",
                        "novel_round": "v0_3_novel",
                        "source": "apd",
                        "tokens": approx_tokens(messages),
                    },
                })
                stats["catalogue_rows"] += 1

        # 2. Rule-derived date-working rows when Hijri date appears verbatim in Arabic text
        hits_ar = em.year_hits(ar_text)
        matched_ar = em.match_year_hit(hits_ar, min(ce_years), max(ce_years), tol=3) if ce_years else None
        if matched_ar is not None:
            rows_out.append(
                build_date_working_row(
                    f"apd_date_ar_{doc_id}", ar_text, "AR", "Arabic", matched_ar,
                    {"doc_id": doc_id, "condition": "edition", "novel_round": "v0_3_novel", "source": "apd"},
                )
            )
            stats["date_working_pos"] += 1
            # Also check Hebrew-script transliteration date hit
            hits_ja = em.year_hits(ja_rescript)
            matched_ja = em.match_year_hit(hits_ja, min(ce_years), max(ce_years), tol=3) if ce_years else None
            if matched_ja is not None:
                rows_out.append(
                    build_date_working_row(
                        f"apd_date_rescript_{doc_id}", ja_rescript, "AR", "Arabic written in Hebrew script", matched_ja,
                        {"doc_id": doc_id, "condition": "edition_rescript", "novel_round": "v0_3_novel", "source": "apd"},
                    )
                )
                stats["date_working_pos"] += 1
        elif not hits_ar:
            undated_candidates.append((doc_id, ar_text, ja_rescript, kind))

    # Balance with equal number of explicit no-date-stated rows from APD texts without explicit dates
    rng.shuffle(undated_candidates)
    n_neg_target = min(len(undated_candidates), max(50, stats["date_working_pos"] // 2))
    for doc_id, ar_text, ja_rescript, _ in undated_candidates[:n_neg_target]:
        rows_out.append(
            build_date_working_row(
                f"apd_nodate_ar_{doc_id}", ar_text, "AR", "Arabic", None,
                {"doc_id": doc_id, "condition": "edition", "novel_round": "v0_3_novel", "source": "apd"},
            )
        )
        stats["date_working_neg"] += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    out_stats = dict(stats)
    out_stats["total_rows"] = len(rows_out)
    out_stats["total_tokens"] = sum(int(r["meta"]["tokens"]) for r in rows_out)
    return out_stats


def clean_friedman_hebrew_target(text: str) -> str:
    """Strip trailing editorial commentary lines stuck to Friedman 1986 Hebrew translations.

    :param text: Raw extracted Hebrew translation.
    :returns: Cleaned Hebrew translation.
    """
    return _FRIEDMAN_COMMENTARY_RE.sub("", (text or "").strip()).strip()


def is_klein_ms_e(meta: Mapping[str, Any], user_text: str = "") -> bool:
    """Return True when a Klein Palestinian Targum record belongs to held-out Codex MS E.

    :param meta: Row metadata dictionary.
    :param user_text: User prompt text.
    :returns: True if the record matches MS E shelfmarks or siglum.
    """
    blob = " ".join(
        str(meta.get(k) or "")
        for k in ("shelfmark", "ms_siglum", "codex", "doc_id", "record_id", "row_id")
    ) + " " + user_text[:250]
    return bool(_KLEIN_MS_E_RE.search(blob))
