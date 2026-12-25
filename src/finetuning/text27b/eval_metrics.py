# File name: eval_metrics.py
# Date: 12/18/26
# Author: Isaac Godfried.
"""Tolerant grounding, deterministic year-expression parsing, number agreement, and generic paired bootstrap.

Ported and modularised from the 2026-12-17 handoff verification scripts
(``errors_dateparse.py``, ``errors_tolerant.py``, ``errors_probe_checks.py``) so that
:mod:`src.finetuning.text27b.scorer` (v3) reports:

* Year expressions stated in Hebrew, Judaeo-Arabic, Aramaic, or Arabic inputs (words, Hebrew letter
  numerals, and digits across Seleucid, Anno Mundi, and Hijri calendars).
* Tolerant entity and person grounding (fixing consonant-folding misses such as ``Yiṣḥaq`` / ``Eli``,
  biblical/place aliases, month names, and CE years converted from stated calendar dates), returning
  matched source spans when supported.
* Translation number recall and precision (integers ≥ 3 in digits or English words).
* Document-level bootstrap and paired bootstrap confidence intervals for any scalar aggregate metric
  (catalogue, date, number, and relation scores).
"""
from __future__ import annotations

import functools
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.finetuning.text27b import textnorm as tn

# ============================================================================== year expression finder
GEMATRIA: Dict[str, int] = dict(
    zip(
        "אבגדהוזחטיכלמנסעפצקרשת",
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200, 300, 400],
    )
)
GEMATRIA.update({"ך": 20, "ם": 40, "ן": 50, "ף": 80, "ץ": 90})

_NUMBER_WORDS: Dict[str, int] = {}


def _register_units(value: int, *words: str) -> None:
    """Register Hebrew, Aramaic, and Judaeo-Arabic number-word spellings.

    :param value: Numeric value of the word.
    :param words: Spellings to register.
    :returns: None.
    """
    for word in words:
        _NUMBER_WORDS[word] = value


_register_units(1, "אחד", "אחת", "חד", "חדא", "אחדי", "ואחד", "ואחדה", "אחדא")
_register_units(2, "שנים", "שתים", "שנה2", "תרין", "תרתין", "תרתי", "אתנין", "אתנתין", "אתני", "שתי")
_register_units(3, "שלשת", "שלושת", "תלאת", "שלש", "שלוש", "שלשה", "שלושה", "תלת", "תלתא", "תלאתה", "תלאתא", "תלתה", "תלתין3")
_register_units(4, "ארבע", "ארבעה", "ארבעא", "אלארבע", "ארבעת")
_register_units(5, "חמיש", "חמשת", "חמישת", "חמש", "חמשה", "חמשא", "כמס", "כמסה", "חמישה")
_register_units(6, "שש", "ששה", "שית", "שתא", "שיתא", "שיתה", "סת", "סתה", "ששא")
_register_units(7, "שבע", "שבעה", "שבעא", "סבע", "סבעה")
_register_units(8, "תמאן", "תמאנ", "תמן", "תמאני", "שמונה", "שמנה", "תמני", "תמניא", "תמנא", "תמאניה", "תמניה")
_register_units(9, "תשע", "תשעה", "תשעא", "תסע", "תסעה")
_register_units(10, "עשר", "עשרה", "עסר", "עשרא")
_register_units(20, "עשרים", "עשרין", "עסרין", "עשרון")
_register_units(30, "תלתון", "שלשים", "שלושים", "תלתין", "תלאתין", "תלאתון")
_register_units(40, "ארבעים", "ארבעין", "ארבעון")
_register_units(50, "חמשים", "חמשין", "חמישים", "כמסין", "כמסון")
_register_units(60, "ששים", "שיתין", "שתין", "סתין", "סתון")
_register_units(70, "שבעים", "שבעין", "סבעין", "סבעון")
_register_units(80, "שמונים", "שמנים", "תמנין", "תמאנין", "תמניין", "תמאנון")
_register_units(90, "תשעים", "תשעין", "תסעין", "תסעון")

_HUNDRED_WORDS = {"מאה", "מאות", "מאיה", "מיה", "מאיא", "מאא", "מאת", "מאוון", "מאוין", "מאיתין2"}
_TWO_HUNDRED_WORDS = {"מאתין", "מאתים", "מאתן", "מאיתין"}
_THOUSAND_WORDS = {"אלף", "אלפא", "אלפין", "אלפים"}
_FUSED_HUNDREDS = re.compile(r"^(תלאת|תלת|תלתה|ארבע|כמס|סת|סבע|תמאן|תמאנ|תמן|תסע)(מאיה|מאה|מיה|מאית|מאת|מאיא)$")

#: Hebrew and Hijri month/month-marker words in Hebrew script.
HEBREW_MONTHS = frozenset({
    "טבת", "כסלו", "מרחשון", "חשון", "תשרי", "אלול", "אב", "תמוז", "סיון",
    "אייר", "איר", "ניסן", "אדר", "שבט", "כסליו", "מחרם", "רגב", "שעבאן",
    "רמצאן", "שואל", "צפר", "שהר", "חדש", "חודש", "ירח", "לירח",
})

_GEM_STOP = frozenset({
    "אשר", "אתה", "אתר", "אתם", "אתן", "אשרי", "אשה", "אשת", "אתא", "אתת",
    "אקר", "ארץ", "אתנא", "אשיא", "אתי", "הקדש", "השם", "אתגה", "אשהר",
    "אתמנא", "אתנין", "אתני", "אתצל",
})

_DATE_CTX = re.compile(
    r"^(?:ד?שנת|ד?שנה|סנה|סנת|לסנה|בשנת|לשנת|משנת|שני|שנין|שנים|לשטרות|שטרות|ליצירה|לבריאת|לחרבן|למניינא|למנין)$"
)
_SHORT_YEAR_PREV = re.compile(r"^(?:ד?[בלמ]?שנת|[בלמ]?שנתינו|משנתנו|סנה|סנת|לסנה|בשנה)$")
_STRIP_PUNCT_RE = re.compile(r"[׳'’`´\"״·.\u0591-\u05C7|/\\\[\](){}<>⟦⟧]")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


@dataclass(frozen=True)
class YearHit:
    """One candidate year expression detected in a document text.

    :param value: Numeric value in the source calendar.
    :param era: Calendar code (``SEL``, ``AH``, ``AM``, or ``AMs`` for short 3-digit AM).
    :param ce_lo: Lower bound of corresponding Common Era year.
    :param ce_hi: Upper bound of corresponding Common Era year.
    :param kind: Expression form (``words``, ``digits``, or ``letters``).
    :param snippet: Local token window around the expression.
    """

    value: int
    era: str
    ce_lo: int
    ce_hi: int
    kind: str
    snippet: str


def _date_tokens(text: Optional[str]) -> List[str]:
    """Tokenise text into Hebrew-script words and ASCII digits after Arabic transliteration.

    :param text: Source document text.
    :returns: List of Hebrew-script or digit tokens.
    """
    t = tn.transliterate_ar_to_ja(text or "")
    t = _STRIP_PUNCT_RE.sub("", t)
    t = t.translate(_ARABIC_DIGITS)
    return re.findall(r"[א-ת]+|\d+", t)


def _number_word_kind(tok: str) -> Optional[Tuple[str, int]]:
    """Classify a Hebrew/Judaeo-Arabic number word, allowing leading ``ו`` / ``ל`` / ``אל`` prefixes.

    :param tok: Token to inspect.
    :returns: ``(kind, value)`` where kind is ``T``, ``H2``, ``H``, ``F``, or ``U``; or None.
    """
    candidates = (
        tok,
        tok[1:] if tok[:1] in "ול" else None,
        tok[2:] if tok[:2] == "אל" else None,
        tok[3:] if tok[:3] == "ואל" else None,
    )
    for word in candidates:
        if not word:
            continue
        if word in _THOUSAND_WORDS:
            return "T", 1000
        if word in _TWO_HUNDRED_WORDS:
            return "H2", 200
        if word in _HUNDRED_WORDS:
            return "H", 100
        mf = _FUSED_HUNDREDS.match(word)
        if mf:
            return "F", 100 * _NUMBER_WORDS[mf.group(1)]
        if word in _NUMBER_WORDS:
            return "U", _NUMBER_WORDS[word]
    return None


def _number_run_value(run: Sequence[Tuple[str, int]]) -> Tuple[int, bool, bool]:
    """Evaluate a sequence of classified number words.

    :param run: Sequence of ``(kind, value)`` tuples.
    :returns: ``(total_value, has_hundreds, has_thousands)``.
    """
    total = 0
    pend = 0
    last = 0
    has_h = False
    has_t = False
    for kind, val in run:
        if kind == "T":
            total += 1000 * (pend if pend in (4, 5) else 1)
            pend = 0
            has_t = True
        elif kind == "H":
            mult = last if 1 <= last <= 9 else 1
            total += 100 * mult + (pend - last if 1 <= last <= 9 else pend)
            pend = 0
            has_h = True
        elif kind == "H2":
            total += 200 + pend
            pend = 0
            has_h = True
        elif kind == "F":
            total += val + pend
            pend = 0
            has_h = True
        else:
            pend += val
        last = val if kind == "U" else 0
    return total + pend, has_h, has_t


def gematria_year(tok: str) -> Optional[List[int]]:
    """Decode a well-formed Hebrew letter-numeral token into candidate year values.

    :param tok: Hebrew-letter token.
    :returns: List of candidate integer values, or None when not a valid descending numeral.
    """
    def _descending_sum(s: str) -> Optional[int]:
        """Sum descending gematria values allowing ``תת`` / ``תתק`` and ``טו`` / ``טז``."""
        if not s or not all(c in GEMATRIA for c in s):
            return None
        vals = [GEMATRIA[c] for c in s]
        if len(set(s)) != len(s) and not re.search("תת|תתק", s):
            return None
        for a, b in zip(vals, vals[1:]):
            if a < b and not (a == 9 and b in (6, 7)):
                return None
        return sum(vals)

    if len(tok) < 2 or len(tok) > 6:
        return None
    out: List[int] = []
    val = _descending_sum(tok)
    if val and val >= 100:
        out.append(val)
    if tok[0] in "אדה" and len(tok) >= 3:
        rest = _descending_sum(tok[1:])
        if rest and rest >= 100:
            out.append(GEMATRIA[tok[0]] * 1000 + rest)
    return out or None


def _candidate_eras(value: int, has_ctx: bool) -> List[Tuple[str, int, int]]:
    """Map a numeric year value to plausible calendar eras and Common Era bounds.

    :param value: Raw numeric value.
    :param has_ctx: Whether a date context marker appears nearby.
    :returns: List of ``(era, ce_lo, ce_hi)`` tuples.
    """
    out: List[Tuple[str, int, int]] = []
    if 1200 <= value <= 2100:
        out.append(("SEL", value - 312, value - 311))
    if 250 <= value <= 1300 and has_ctx:
        approx = int(value * 0.970229 + 621.57)
        out.append(("AH", approx - 1, approx + 2))
    if 4500 <= value <= 5750:
        out.append(("AM", value - 3761, value - 3760))
    if 100 <= value <= 999 and has_ctx:
        out.append(("AMs", value + 239, value + 1240))
    return out


def year_hits(text: Optional[str]) -> List[YearHit]:
    """Find candidate year expressions in Hebrew, Judaeo-Arabic, Aramaic, or Arabic text.

    :param text: Source document text.
    :returns: List of :class:`YearHit` detections.
    """
    toks = _date_tokens(text)
    hits: List[YearHit] = []
    i = 0
    while i < len(toks):
        word = _number_word_kind(toks[i])
        if word:
            j = i
            run: List[Tuple[str, int]] = []
            while j < len(toks):
                nxt_w = _number_word_kind(toks[j])
                if not nxt_w:
                    break
                run.append(nxt_w)
                j += 1
            val, has_h, has_t = _number_run_value(run)
            ctx = any(_DATE_CTX.match(t) for t in toks[max(0, i - 3):i] + toks[j:j + 3])
            if (has_t and val > 1100) or (has_h and ctx and 250 <= val <= 1300):
                snip = " ".join(toks[max(0, i - 2):j + 2])
                for era, lo, hi in _candidate_eras(val, ctx):
                    if era != "AMs":
                        hits.append(YearHit(val, era, lo, hi, "words", snip))
            i = j
            continue
        if toks[i].isdigit():
            val = int(toks[i])
            ctx = any(_DATE_CTX.match(t) for t in toks[max(0, i - 3):i] + toks[i + 1:i + 3])
            snip = " ".join(toks[max(0, i - 2):i + 2])
            for era, lo, hi in _candidate_eras(val, ctx):
                if era != "AMs":
                    hits.append(YearHit(val, era, lo, hi, "digits", snip))
        else:
            if toks[i] not in _GEM_STOP and not _DATE_CTX.match(toks[i]) and toks[i] not in HEBREW_MONTHS:
                vals = gematria_year(toks[i])
            else:
                vals = None
            if vals:
                ctx = any(_DATE_CTX.match(t) for t in toks[max(0, i - 2):i] + toks[i + 1:i + 3])
                mon = any(t in HEBREW_MONTHS for t in toks[max(0, i - 3):i])
                prev = toks[i - 1] if i else ""
                nxt = _number_word_kind(toks[i + 1]) if i + 1 < len(toks) else None
                if nxt and nxt[0] == "U" and nxt[1] < 100:
                    vals = vals + [x + nxt[1] for x in vals if x % 10 == 0]
                snip = " ".join(toks[max(0, i - 2):i + 2])
                for val in vals:
                    if val >= 1000 and not (ctx or mon):
                        continue
                    if val < 1000 and not (
                        _SHORT_YEAR_PREV.match(prev)
                        or (i + 1 < len(toks) and "ליצירה" in toks[i + 1:i + 3])
                    ):
                        continue
                    for era, lo, hi in _candidate_eras(val, ctx or mon):
                        hits.append(YearHit(val, era, lo, hi, "letters", snip))
        i += 1
    return hits


def match_year_hit(hits: Sequence[YearHit], lo: int, hi: int, tol: int = 2) -> Optional[YearHit]:
    """Find the first year hit whose Common Era range intersects ``[lo - tol, hi + tol]``.

    :param hits: Candidate hits from :func:`year_hits`.
    :param lo: Reference lower Common Era year.
    :param hi: Reference upper Common Era year.
    :param tol: Year tolerance on each side.
    :returns: Matching :class:`YearHit`, or None.
    """
    for h in hits:
        if h.era == "AMs":
            if any(lo - tol <= h.value + off <= hi + tol for off in (239, 240, 1239, 1240)):
                return h
        elif h.ce_lo <= hi + tol and h.ce_hi >= lo - tol:
            return h
    return None


def date_stated_in_source(source: Optional[str], ref_date: Optional[Dict[str, Any]],
                          tol: int = 2) -> Tuple[bool, Optional[YearHit]]:
    """Determine whether a reference Common Era date corresponds to a year stated in ``source``.

    :param source: Input document text.
    :param ref_date: Reference date interval ``{"lo", "hi", ...}`` or None.
    :param tol: Year tolerance for matching converted dates.
    :returns: ``(found, matching_hit)``.
    """
    if not source or not ref_date:
        return False, None
    hit = match_year_hit(year_hits(source), int(ref_date["lo"]), int(ref_date["hi"]), tol=tol)
    return (hit is not None), hit


# ============================================================================== tolerant grounding
_LATIN_TO_HE_RULES: Tuple[Tuple[str, str], ...] = (
    ("sh", "(?:ש|[סצ][הח])"), ("kh", "[כח]"), ("gh", "[גע]"), ("th", "[תטס]"), ("dh", "[דז]"),
    ("ph", "פ"), ("tz", "צ"), ("ts", "צ"), ("b", "[בו]"), ("v", "[בו]"), ("p", "פ"), ("f", "פ"),
    ("m", "מ"), ("n", "נ"), ("l", "ל"), ("r", "ר"), ("q", "[קכ]"), ("k", "[כק]"), ("c", "[כקס]"),
    ("h", "[הח]"), ("s", "[סשצ]"), ("t", "[תט]"), ("d", "[דצט]"), ("z", "[זצט]"), ("y", "י"),
    ("j", "[גי]"), ("g", "ג"), ("w", "ו"), ("x", "(?:כס)"),
)

_ENTITY_ALIASES: Dict[str, str] = {
    "isaac": "יצחק|אסחק|אסחאק", "ishaq": "אסחק|אסחאק|יצחק",
    "abraham": "אברהם|אבראהים", "avraham": "אברהם|אבראהים", "ibrahim": "אברהם|אבראהים",
    "jacob": "יעקב|יעקוב", "joseph": "יוסף", "moses": "משה|מוסי", "musa": "מוסי|משה",
    "solomon": "שלמה|סלימאן", "samuel": "שמואל|אסמאעיל",
    "elijah": "אליהו|אליה", "eliyyahu": "אליהו|אליה", "judah": "יהודה",
    "joshua": "יהושע|ישועה", "yeshua": "ישוע", "nathan": "נתן", "ephraim": "אפרים",
    "eleazar": "אלעזר", "japheth": "יפת", "david": "דוד|דויד|דאוד",
    "eli": "עלי", "ali": "עלי",
    "alexandria": "א?ס?כ?נדרי|סכנדר|נא אמון|אסכנד", "alexandrian": "סכנדר|אכסנדר",
    "jerusalem": "ירושל|אלקדס|מקדס|עיר הקדש|עיר הקודש",
    "fustat": "פסטאט|פוסטאט|פסטט|פצטאט|מצר", "cairo": "קאהר|מצר",
    "egypt": "מצר", "egyptian": "מצר", "nile": "ניל",
    "palestine": "ארץ ישראל|אלשאם|ארץ הצבי|פלסטין", "syria": "שאם",
    "damascus": "דמשק", "tyre": "צור", "sicily": "צקלי|סקלי",
    "ashkelon": "עסקלאן|אשקלון", "ascalon": "עסקלאן|אשקלון",
    "yemen": "ימן|תימן", "india": "הנד|הודו", "aden": "עדן",
    "maghrib": "מגרב|מערב", "byzantium": "רום", "spain": "אנדלס|ספרד",
    "andalus": "אנדלס|ספרד", "torah": "תורה", "allah": "אללה",
    "mevorakh": "מבורך|מבארך", "gaon": "גאון", "nagid": "נגיד",
    "hayya": "האיי|היי|האי", "berakhot": "ברכות",
    "baghdad": "בגדאד|בבל", "qayrawan": "קירואן|קרואן", "kairouan": "קירואן",
}

_ENGLISH_MONTHS = frozenset(
    "january february march april may june july august september october november december".split()
)
_HEBREW_FINALS = str.maketrans("ךםןףץ", "כמנפצ")
_HEBREW_MONTH_RE = re.compile(
    "|".join(
        sorted(
            (m.translate(_HEBREW_FINALS) for m in HEBREW_MONTHS
             if len(m) > 2 and m not in ("שהר", "חדש", "חודש", "ירח", "לירח", "שואל")),
            key=len,
            reverse=True,
        )
    )
)
_TOL_STRIP_RE = re.compile(r"[׳'’`´\"״·.\u0591-\u05C7|/\\\[\](){}<>⟦⟧〚〛?!]")
_NAME_STOP_SHORT = frozenset({"ibn", "bin", "bat", "abu", "abi", "umm"})


@functools.lru_cache(maxsize=4096)
def tolerant_hebrew_pattern(folded_token: str) -> Optional[re.Pattern]:
    """Build a vowel- and prefix-tolerant Hebrew-script regex for one folded Latin token.

    :param folded_token: Lowercase diacritic-free Latin token.
    :returns: Compiled regex (with final Hebrew letters folded), or None if fewer than 2 consonants.
    """
    word = re.sub(r"[^a-z ]", "", folded_token)
    if word.startswith("al") and len(word) > 4 and folded_token not in ("alexandria", "alexandrian", "ali", "allah"):
        word = word[2:].strip()
    parts: List[str] = []
    n_cons = 0
    i = 0
    while i < len(word):
        matched = False
        for src, dst in _LATIN_TO_HE_RULES:
            if word.startswith(src, i):
                parts.append(dst)
                n_cons += 1
                i += len(src)
                if i < len(word) and word[i] == src[-1]:
                    i += 1
                matched = True
                break
        if not matched:
            i += 1
    if n_cons < 2:
        return None
    core = "[אויעה]{0,2}".join(parts)
    pattern = r"(?<![א-ת])[ולבכהדש]{0,2}(?:אל)?[עאיה]{0,2}" + core + r"[אויהעת]{0,2}(?![א-ת])"
    return re.compile(pattern.translate(_HEBREW_FINALS))


def normalise_for_tolerant(source: Optional[str]) -> str:
    """Normalise source text into a Hebrew-script view with Arabic transliterated and finals folded.

    :param source: Raw source document text.
    :returns: Normalised string.
    """
    t = tn.transliterate_ar_to_ja(source or "")
    t = _TOL_STRIP_RE.sub("", t)
    return t.translate(_HEBREW_FINALS)


class TolerantSource:
    """Cached tolerant grounding view of one input document text.

    :param source: Raw input text.
    """

    def __init__(self, source: Optional[str]) -> None:
        self.raw: str = source or ""
        self.norm: str = normalise_for_tolerant(self.raw)
        self._years: Optional[List[YearHit]] = None

    def years(self) -> List[YearHit]:
        """Lazily computed :func:`year_hits` of the raw input.

        :returns: List of :class:`YearHit` detections.
        """
        if self._years is None:
            self._years = year_hits(self.raw)
        return self._years

    def support(self, cand: str) -> Optional[Tuple[str, str]]:
        """Check whether a folded candidate is supported by the tolerant pass and return its span.

        :param cand: Folded entity or year candidate.
        :returns: ``(reason, matched_span)`` where reason is one of ``year_stated``,
            ``year_converted``, ``month``, ``alias``, ``translit``; or None when unsupported.
        """
        if cand.isdigit():
            val = int(cand)
            for h in self.years():
                if h.value == val:
                    return "year_stated", h.snippet
                if h.era == "AMs" and any(abs(h.value + off - val) <= 1 for off in (239, 240, 1239, 1240, 4000, 5000)):
                    return "year_converted", h.snippet
                if h.ce_lo - 2 <= val <= h.ce_hi + 2:
                    return "year_converted", h.snippet
            return None
        if cand in _ENGLISH_MONTHS:
            m = _HEBREW_MONTH_RE.search(self.norm)
            return ("month", m.group(0)) if m else None
        alias = _ENTITY_ALIASES.get(cand)
        if alias:
            m = re.search(alias.translate(_HEBREW_FINALS), self.norm)
            if m:
                return "alias", m.group(0)
        toks = cand.split()
        spans: List[str] = []
        for tok in toks:
            pat = tolerant_hebrew_pattern(tok)
            if pat:
                m = pat.search(self.norm)
                if m:
                    spans.append(m.group(0))
        if spans and len(spans) * 2 >= len(toks):
            return "translit", " ".join(spans)
        return None

    def supported_reason(self, cand: str) -> Optional[str]:
        """Return only the support reason for a candidate, or None.

        :param cand: Folded candidate.
        :returns: Reason string or None.
        """
        res = self.support(cand)
        return res[0] if res else None

    def person_supported(self, name: str) -> Optional[Tuple[str, str]]:
        """Check whether a predicted person name is supported by the tolerant pass.

        :param name: Predicted person name (unfolded).
        :returns: ``(reason, matched_span)`` when at least half of significant tokens match, else None.
        """
        toks = [t for t in re.findall(r"[a-z]{3,}", tn.strip_marks(name or "")) if t not in _NAME_STOP_SHORT]
        if not toks:
            return None
        hits: List[Tuple[str, str]] = []
        for tok in toks:
            sup = self.support(tok)
            if sup:
                hits.append(sup)
        if len(hits) * 2 >= len(toks):
            return hits[0][0], " ".join(s for _, s in hits)
        return None


# ============================================================================== number agreement
_EN_NUM_WORDS: Dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_LINE_NUM_STRIP = re.compile(r"\((?:[vr]\.|line|l\.)?\s*\d+[-–\d]*\)|\[\d+\]|^\s*\d+[.)]", flags=re.M)
_EN_WORD_NUM_RE = re.compile(
    r"\b((?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    r"(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?"
    r"|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)\b"
)


def extract_numbers(text: Optional[str], min_value: int = 3) -> Counter:
    """Extract a multiset of integers ``>= min_value`` stated as digits or English words.

    Line markers such as ``(1–2)``, ``[3]``, and line-initial ``1.`` are stripped first, and
    thousands commas (``1,048``) are joined.

    :param text: Translation or reference text.
    :param min_value: Minimum integer value to retain (default 3, matching ``errors_probe_checks.py``).
    :returns: ``Counter`` mapping integer value to frequency.
    """
    cleaned = _LINE_NUM_STRIP.sub("", text or "").lower()
    cleaned = re.sub(r"(\d),(\d{3})", r"\1\2", cleaned)
    counts: Counter = Counter()
    for m in re.findall(r"\d+", cleaned):
        val = int(m)
        if val >= min_value:
            counts[val] += 1
    for m in _EN_WORD_NUM_RE.finditer(cleaned):
        val = sum(_EN_NUM_WORDS[w] for w in re.split(r"[- ]", m.group(1)))
        if val >= min_value:
            counts[val] += 1
    return counts


def number_agreement(hyp: Optional[str], ref: Optional[str], min_value: int = 3) -> Dict[str, Any]:
    """Multiset number recall and precision of one translation hypothesis against its reference.

    :param hyp: Model translation.
    :param ref: Human reference translation.
    :param min_value: Minimum integer value counted (default 3).
    :returns: ``{"tp", "n_ref", "n_hyp", "recall", "precision"}``.
    """
    a = extract_numbers(ref, min_value=min_value)
    b = extract_numbers(hyp, min_value=min_value)
    tp = sum((a & b).values())
    n_ref = sum(a.values())
    n_hyp = sum(b.values())
    return {
        "tp": tp,
        "n_ref": n_ref,
        "n_hyp": n_hyp,
        "recall": (tp / n_ref) if n_ref else None,
        "precision": (tp / n_hyp) if n_hyp else None,
    }


def aggregate_number_agreement(rows: Sequence[Dict[str, Any]], min_ref_nums: int = 3) -> Dict[str, Any]:
    """Micro-averaged number recall and precision across scored translation rows.

    Reports both all rows with any reference number and the subset with at least ``min_ref_nums``
    reference numbers (matching ``errors_probe_checks.py``).

    :param rows: Scored rows containing a ``numbers`` dict from :func:`number_agreement`.
    :param min_ref_nums: Minimum reference numbers for the headline dense-number subset.
    :returns: Dict with ``docs``, ``n_ref``, ``n_hyp``, ``tp``, ``recall``, ``precision``, and
        ``all_docs`` / ``all_recall`` / ``all_precision``.
    """
    dense = [r["numbers"] for r in rows if r.get("numbers") and r["numbers"]["n_ref"] >= min_ref_nums]
    all_n = [r["numbers"] for r in rows if r.get("numbers")]

    def _micro(items: Sequence[Dict[str, Any]]) -> Tuple[int, int, int, Optional[float], Optional[float]]:
        tp = sum(x["tp"] for x in items)
        nr = sum(x["n_ref"] for x in items)
        nh = sum(x["n_hyp"] for x in items)
        return tp, nr, nh, (tp / nr if nr else None), (tp / nh if nh else None)

    tp, nr, nh, rec, prec = _micro(dense)
    _, nr_all, nh_all, rec_all, prec_all = _micro(all_n)
    return {
        "docs": len(dense),
        "tp": tp,
        "n_ref": nr,
        "n_hyp": nh,
        "recall": rec,
        "precision": prec,
        "all_n_ref": nr_all,
        "all_n_hyp": nh_all,
        "all_recall": rec_all,
        "all_precision": prec_all,
    }


# ============================================================================== generic paired bootstrap
def bootstrap_metric(
    rows: Sequence[Dict[str, Any]],
    stat_fn: Callable[[Sequence[Dict[str, Any]]], Optional[float]],
    n_boot: int = 1000,
    seed: int = 3407,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Document-level percentile bootstrap confidence interval for any scalar aggregate metric.

    :param rows: Per-document scored rows.
    :param stat_fn: Function mapping a sequence of rows to a scalar float (or None if undefined).
    :param n_boot: Number of bootstrap resamples.
    :param seed: Random seed.
    :param alpha: 1 − confidence level.
    :returns: ``{"score", "lo", "hi", "n", "n_boot"}``.
    """
    n = len(rows)
    if n == 0:
        return {"score": None, "lo": None, "hi": None, "n": 0, "n_boot": n_boot}
    point = stat_fn(rows)
    if point is None:
        return {"score": None, "lo": None, "hi": None, "n": n, "n_boot": n_boot}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    vals: List[float] = []
    for sample_idx in idx:
        v = stat_fn([rows[i] for i in sample_idx])
        if v is not None:
            vals.append(float(v))
    if not vals:
        return {"score": float(point), "lo": None, "hi": None, "n": n, "n_boot": n_boot}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "score": float(point),
        "lo": float(np.quantile(arr, alpha / 2)),
        "hi": float(np.quantile(arr, 1 - alpha / 2)),
        "n": n,
        "n_boot": len(vals),
    }


def paired_bootstrap_metric(
    rows_a: Sequence[Dict[str, Any]],
    rows_b: Sequence[Dict[str, Any]],
    stat_fn: Callable[[Sequence[Dict[str, Any]]], Optional[float]],
    n_boot: int = 1000,
    seed: int = 3407,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Paired document-level bootstrap of the difference ``stat_fn(a) - stat_fn(b)`` on aligned documents.

    :param rows_a: Scored rows of system / condition A.
    :param rows_b: Scored rows of system / condition B on the same documents in the same order.
    :param stat_fn: Scalar aggregate function returning a float or None.
    :param n_boot: Number of bootstrap resamples.
    :param seed: Random seed.
    :param alpha: 1 − confidence level.
    :returns: ``{"a", "b", "delta", "lo", "hi", "p_le0", "excludes_0", "n", "n_boot"}``.
    :raises ValueError: When ``rows_a`` and ``rows_b`` differ in length.
    """
    if len(rows_a) != len(rows_b):
        raise ValueError("paired_bootstrap_metric needs aligned row lists")
    n = len(rows_a)
    if n == 0:
        return {
            "a": None, "b": None, "delta": None, "lo": None, "hi": None,
            "p_le0": None, "excludes_0": False, "n": 0, "n_boot": n_boot,
        }
    va, vb = stat_fn(rows_a), stat_fn(rows_b)
    if va is None or vb is None:
        return {
            "a": va, "b": vb, "delta": None, "lo": None, "hi": None,
            "p_le0": None, "excludes_0": False, "n": n, "n_boot": n_boot,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    deltas: List[float] = []
    for sample_idx in idx:
        sa = stat_fn([rows_a[i] for i in sample_idx])
        sb = stat_fn([rows_b[i] for i in sample_idx])
        if sa is not None and sb is not None:
            deltas.append(float(sa) - float(sb))
    if not deltas:
        return {
            "a": float(va), "b": float(vb), "delta": float(va) - float(vb),
            "lo": None, "hi": None, "p_le0": None, "excludes_0": False, "n": n, "n_boot": 0,
        }
    arr = np.asarray(deltas, dtype=np.float64)
    lo = float(np.quantile(arr, alpha / 2))
    hi = float(np.quantile(arr, 1 - alpha / 2))
    return {
        "a": float(va),
        "b": float(vb),
        "delta": float(va) - float(vb),
        "lo": lo,
        "hi": hi,
        "p_le0": float(np.mean(arr <= 0.0)),
        "excludes_0": lo > 0.0 or hi < 0.0,
        "n": n,
        "n_boot": len(deltas),
    }


def paired_bootstrap_ratio(
    num_a: Sequence[float],
    den_a: Sequence[float],
    num_b: Sequence[float],
    den_b: Sequence[float],
    n_boot: int = 1000,
    seed: int = 3407,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Vectorised paired document-level bootstrap for ratio/mean metrics ``sum(num) / sum(den)``.

    :param num_a: Per-document numerators for system A.
    :param den_a: Per-document denominators for system A (all 1.0 for simple means).
    :param num_b: Per-document numerators for system B (same documents and order).
    :param den_b: Per-document denominators for system B.
    :param n_boot: Number of bootstrap resamples.
    :param seed: Random seed.
    :param alpha: 1 − confidence level.
    :returns: ``{"a", "b", "delta", "lo", "hi", "p_le0", "excludes_0", "n", "n_boot"}``.
    :raises ValueError: When input lengths differ.
    """
    na = np.asarray(num_a, dtype=np.float64)
    da = np.asarray(den_a, dtype=np.float64)
    nb = np.asarray(num_b, dtype=np.float64)
    db = np.asarray(den_b, dtype=np.float64)
    if not (len(na) == len(da) == len(nb) == len(db)):
        raise ValueError("paired_bootstrap_ratio needs equal-length vectors")
    n = len(na)
    if n == 0 or da.sum() == 0.0 or db.sum() == 0.0:
        va = float(na.sum() / da.sum()) if (n and da.sum() > 0.0) else None
        vb = float(nb.sum() / db.sum()) if (n and db.sum() > 0.0) else None
        return {
            "a": va, "b": vb, "delta": None, "lo": None, "hi": None,
            "p_le0": None, "excludes_0": False, "n": n, "n_boot": 0,
        }
    va = float(na.sum() / da.sum())
    vb = float(nb.sum() / db.sum())
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    sa_num = na[idx].sum(axis=1)
    sa_den = da[idx].sum(axis=1)
    sb_num = nb[idx].sum(axis=1)
    sb_den = db[idx].sum(axis=1)
    valid = (sa_den > 0.0) & (sb_den > 0.0)
    if not np.any(valid):
        return {
            "a": va, "b": vb, "delta": va - vb, "lo": None, "hi": None,
            "p_le0": None, "excludes_0": False, "n": n, "n_boot": 0,
        }
    deltas = (sa_num[valid] / sa_den[valid]) - (sb_num[valid] / sb_den[valid])
    lo = float(np.quantile(deltas, alpha / 2))
    hi = float(np.quantile(deltas, 1 - alpha / 2))
    return {
        "a": va,
        "b": vb,
        "delta": va - vb,
        "lo": lo,
        "hi": hi,
        "p_le0": float(np.mean(deltas <= 0.0)),
        "excludes_0": lo > 0.0 or hi < 0.0,
        "n": n,
        "n_boot": int(valid.sum()),
    }

