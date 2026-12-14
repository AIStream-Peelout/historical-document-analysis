"""Verifiable -CER reward scoring, loop/collapse guards, and group-relative advantages."""

import math
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from src.datasets.evaluations.metrics import cer_levenshtein, normalize_whitespace

# Detects any 10+ non-whitespace-or-mixed span repeated 4+ times consecutively.
_CONSECUTIVE_REPEAT_RE = re.compile(r"(.{10,80}?)\1{3,}", re.DOTALL)


@dataclass(frozen=True)
class RolloutScore:
    """Per-rollout verifiable scoring record for GRPO advantage computation and logging.

    :param cer: Exact strict Levenshtein CER from ``metrics.cer_levenshtein``.
    :type cer: float
    :param reward: Composite scalar reward used for GRPO advantages.
    :type reward: float
    :param hit_token_limit: Whether generation hit ``max_new_tokens`` without emitting EOS.
    :type hit_token_limit: bool
    :param has_loop: Whether repetition-loop pathology was detected in the output text.
    :type has_loop: bool
    :param collapsed: Whether output collapsed below 25% of reference length.
    :type collapsed: bool
    :param len_ratio: Normalized character length ratio ``len(pred) / max(len(ref), 1)``.
    :type len_ratio: float
    """

    cer: float
    reward: float
    hit_token_limit: bool
    has_loop: bool
    collapsed: bool
    len_ratio: float


def detect_repetition_loop(
    text: str,
    *,
    tail_window: int = 240,
    ngram_size: int = 10,
    min_unique_ratio: float = 0.30,
) -> bool:
    """Detect degenerate autoregressive repetition loops in a transcription rollout.

    Triggers on either (a) any 10–80 character span repeated 4+ times back-to-back, or
    (b) low n-gram diversity in the final ``tail_window`` characters (catching multi-line
    periodic loops that slightly vary spacing/punctuation).

    :param text: Decoded model transcription.
    :type text: str
    :param tail_window: Number of trailing characters inspected for low n-gram diversity.
    :type tail_window: int
    :param ngram_size: Character n-gram size for tail diversity check.
    :type ngram_size: int
    :param min_unique_ratio: Minimum fraction of unique n-grams in the tail before flagging a loop.
    :type min_unique_ratio: float
    :return: ``True`` if a repetition loop is detected, ``False`` otherwise.
    :rtype: bool
    """
    norm = normalize_whitespace(text)
    if len(norm) < 40:
        return False
    if _CONSECUTIVE_REPEAT_RE.search(norm) is not None:
        return True
    if len(norm) >= tail_window:
        tail = norm[-tail_window:]
        n_total = len(tail) - ngram_size + 1
        if n_total > 0:
            unique_ngrams = len({tail[i : i + ngram_size] for i in range(n_total)})
            if (unique_ngrams / n_total) < min_unique_ratio:
                return True
    return False


def score_rollout(
    prediction: str,
    reference: str,
    *,
    hit_token_limit: bool,
    cer_cap: float = 2.0,
    token_limit_penalty: float = 0.50,
    loop_penalty: float = 0.50,
    collapse_penalty: float = 0.25,
    min_len_ratio: float = 0.25,
) -> RolloutScore:
    """Compute the verifiable composite GRPO reward for a single page transcription rollout.

    Reward formula:
    ``reward = (1.0 - min(cer, cer_cap)) - token_limit_penalty - loop_penalty - collapse_penalty``

    :param prediction: Decoded rollout text.
    :type prediction: str
    :param reference: Ground-truth page transcription.
    :type reference: str
    :param hit_token_limit: ``True`` if rollout reached ``max_new_tokens`` without EOS.
    :type hit_token_limit: bool
    :param cer_cap: Upper clamp on CER inside the linear accuracy term so a single extreme
        outlier does not swamp variance.
    :type cer_cap: float
    :param token_limit_penalty: Penalty subtracted when generation fails to emit EOS.
    :type token_limit_penalty: float
    :param loop_penalty: Penalty subtracted when :func:`detect_repetition_loop` fires.
    :type loop_penalty: float
    :param collapse_penalty: Penalty subtracted when output collapses below ``min_len_ratio``.
    :type collapse_penalty: float
    :param min_len_ratio: Minimum normalized character length ratio before flagging collapse.
    :type min_len_ratio: float
    :return: Frozen :class:`RolloutScore`.
    :rtype: RolloutScore
    """
    ref_norm = normalize_whitespace(reference)
    pred_norm = normalize_whitespace(prediction)
    cer = float(cer_levenshtein(prediction, reference))
    len_ratio = len(pred_norm) / max(len(ref_norm), 1)
    has_loop = detect_repetition_loop(prediction)
    collapsed = len_ratio < min_len_ratio

    reward = 1.0 - min(cer, cer_cap)
    if hit_token_limit:
        reward -= token_limit_penalty
    if has_loop:
        reward -= loop_penalty
    if collapsed:
        reward -= collapse_penalty

    return RolloutScore(
        cer=cer,
        reward=float(reward),
        hit_token_limit=bool(hit_token_limit),
        has_loop=has_loop,
        collapsed=collapsed,
        len_ratio=float(len_ratio),
    )


def compute_group_advantages(
    scores: Sequence[RolloutScore],
    *,
    max_best_cer: float = 0.45,
    min_reward_std: float = 1e-4,
) -> Tuple[Optional[List[float]], str]:
    """Compute group-normalized GRPO advantages with online target-defect and tie guards.

    If even the best rollout in the group has ``cer > max_best_cer``, the page is skipped
    (``"noisy_target"``) so RL never learns to drop lines on truncated or mispaired editions.
    If all rollouts achieve virtually identical rewards (``std < min_reward_std``), the page
    is skipped (``"zero_variance"``).

    :param scores: Sequence of G >= 2 :class:`RolloutScore` instances for one page.
    :type scores: Sequence[RolloutScore]
    :param max_best_cer: Maximum acceptable best-of-G CER before treating target as suspect.
    :type max_best_cer: float
    :param min_reward_std: Minimum reward standard deviation required to produce advantages.
    :type min_reward_std: float
    :return: Tuple ``(advantages_or_none, status_tag)`` where ``status_tag`` is one of
        ``"ok"``, ``"noisy_target"``, or ``"zero_variance"``.
    :rtype: Tuple[Optional[List[float]], str]
    :raises ValueError: If fewer than 2 scores are provided.
    """
    if len(scores) < 2:
        raise ValueError(f"Expected at least 2 rollouts per group, got {len(scores)}")

    best_cer = min(s.cer for s in scores)
    if best_cer > max_best_cer:
        return None, "noisy_target"

    rewards = [s.reward for s in scores]
    mean_r = sum(rewards) / len(rewards)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std_r = math.sqrt(var_r)
    if std_r < min_reward_std:
        return None, "zero_variance"

    advantages = [(r - mean_r) / (std_r + 1e-8) for r in rewards]
    return advantages, "ok"
