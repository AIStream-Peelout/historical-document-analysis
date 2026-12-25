"""Domain-balanced, zero-leakage full-page pool builder for Arm 4 GRPO."""

from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

_DOCUMENTARY_SOURCES = frozenset(
    {
        "pgp_edition_pages",
        "pgp_edition",
        "legacy_store_diplomatic",
        "legacy_store_scrape",
        "scanned_edition",
        "ktiv_nli",
        "book_edition",
        "run2_edition",
    }
)
_KTIV_SOURCES = frozenset({"ktiv_transcription"})
_ARABIC_GENIZAH_SOURCES = frozenset({"arabic_genizah", "arabic_editions", "apd_edition"})


def classify_grpo_domain(source: str) -> Optional[str]:
    """Map a ``full_union`` row source tag to its GRPO Genizah domain bucket.

    External non-Genizah Arabic corpora (Muharaf, Baybars, Agapet, Iskandar) return
    ``None`` so 100% of GRPO rollout budget stays focused on Cairo Genizah manuscripts.

    :param source: Row ``source`` column string.
    :type source: str
    :return: One of ``documentary``, ``ktiv``, ``arabic_genizah``, or ``None`` if excluded.
    :rtype: Optional[str]
    """
    if source in _DOCUMENTARY_SOURCES:
        return "documentary"
    if source in _KTIV_SOURCES:
        return "ktiv"
    if source in _ARABIC_GENIZAH_SOURCES:
        return "arabic_genizah"
    return None


def build_grpo_page_order(
    sources: Sequence[str],
    tasks: Sequence[str],
    answers: Sequence[str],
    *,
    domain_shares: Mapping[str, float],
    min_target_chars: int = 150,
    max_target_chars: int = 3500,
    seed: int = 3407,
    target_stream_len: int = 2400,
) -> Tuple[List[int], Dict[str, Any]]:
    """Build a deterministic, domain-balanced index stream of clean full-page Genizah rows.

    Keeps only ``fragment_transcribe`` rows whose normalized character length falls within
    ``[min_target_chars, max_target_chars]`` and interleaves the three Genizah domains
    deterministically according to ``domain_shares`` (default 60% documentary, 25% KTIV,
    15% Arabic Genizah).

    :param sources: ``source`` column aligned with dataset indices.
    :type sources: Sequence[str]
    :param tasks: ``task`` column aligned with dataset indices.
    :type tasks: Sequence[str]
    :param answers: ``answer`` column aligned with dataset indices.
    :type answers: Sequence[str]
    :param domain_shares: Mapping from domain name to target sampling share.
    :type domain_shares: Mapping[str, float]
    :param min_target_chars: Minimum reference character length.
    :type min_target_chars: int
    :param max_target_chars: Maximum reference character length.
    :type max_target_chars: int
    :param seed: Deterministic RNG seed.
    :type seed: int
    :param target_stream_len: Length of the generated deterministic index stream.
    :type target_stream_len: int
    :return: Tuple ``(ordered_indices, stats_dict)``.
    :rtype: Tuple[List[int], Dict[str, Any]]
    :raises ValueError: If any requested domain has zero eligible rows.
    """
    if not (len(sources) == len(tasks) == len(answers)):
        raise ValueError("sources, tasks, and answers must have identical length")

    rng = np.random.default_rng(seed)
    pools: Dict[str, List[int]] = {dom: [] for dom in domain_shares}
    excluded_reasons: Counter[str] = Counter()

    for idx, (src, task, ans) in enumerate(zip(sources, tasks, answers)):
        if task != "fragment_transcribe":
            excluded_reasons["non_full_page_task"] += 1
            continue
        dom = classify_grpo_domain(src)
        if dom is None or dom not in pools:
            excluded_reasons["non_genizah_domain"] += 1
            continue
        n_chars = len((ans or "").strip())
        if n_chars < min_target_chars:
            excluded_reasons["too_short"] += 1
            continue
        if n_chars > max_target_chars:
            excluded_reasons["too_long"] += 1
            continue
        pools[dom].append(idx)

    for dom, idxs in pools.items():
        if not idxs:
            raise ValueError(f"GRPO pool domain {dom!r} has zero eligible full-page rows")

    # Deterministic per-domain shuffled queues with wraparound if stream exceeds one pass.
    domains = sorted(domain_shares.keys())
    probs = np.array([float(domain_shares[d]) for d in domains], dtype=np.float64)
    probs = probs / probs.sum()

    queues: Dict[str, List[int]] = {}
    cursors: Dict[str, int] = {}
    for dom in domains:
        perm = rng.permutation(pools[dom]).tolist()
        queues[dom] = perm
        cursors[dom] = 0

    stream: List[int] = []
    drawn_counts: Counter[str] = Counter()
    chosen_domains = rng.choice(domains, size=target_stream_len, p=probs).tolist()
    for dom in chosen_domains:
        if cursors[dom] >= len(queues[dom]):
            queues[dom] = rng.permutation(pools[dom]).tolist()
            cursors[dom] = 0
        stream.append(int(queues[dom][cursors[dom]]))
        cursors[dom] += 1
        drawn_counts[dom] += 1

    stats: Dict[str, Any] = {
        "eligible_by_domain": {d: len(pools[d]) for d in domains},
        "stream_len": len(stream),
        "drawn_by_domain": dict(sorted(drawn_counts.items())),
        "excluded": dict(sorted(excluded_reasons.items())),
    }
    return stream, stats
