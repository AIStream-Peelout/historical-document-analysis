# File name: hybrid_render.py
# Date: 12/18/26
# Author: Isaac Godfried.
"""Hybrid-thinking chat rendering and label-mask verification for Qwen 3.8 text27b runs.

Supports both:
- Standard non-thinking rows (``meta.thinking_enabled`` falsy): rendered with
  ``enable_thinking=False``; prompt (including empty ``<think>\\n\\n</think>\\n\\n``) is masked
  and only the assistant answer + ``<|im_end|>`` is supervised.
- Concise reasoning rows (``meta.thinking_enabled == True``, e.g. ``date_working``):
  assistant content carries ``<think>\\n...\\n</think>\\n{answer}``; rendered with
  ``enable_thinking=True`` so prompt ends at ``<|im_start|>assistant\\n<think>\\n`` (masked)
  and ``{reasoning}\\n</think>\\n\\n{answer}<|im_end|>`` is supervised cleanly with zero
  double-think tags.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

_THINK_RE = re.compile(r"^\s*<think>\s*(.*?)\s*</think>\s*(.*)\Z", re.S)
ASSISTANT_OPEN = "<|im_start|>assistant\n"
EMPTY_THINK = "<think>\n\n</think>\n\n"
IM_END = "<|im_end|>"


def split_think_content(content: str) -> Tuple[Optional[str], str]:
    """Split an assistant message into ``(reasoning, answer)`` when wrapped in ``<think>``.

    :param content: Raw assistant message string.
    :returns: ``(reasoning_str, answer_str)`` or ``(None, content.strip())`` if no think block.
    """
    m = _THINK_RE.match(content or "")
    if not m:
        return None, (content or "").strip()
    return m.group(1).strip(), m.group(2).strip()


def nfc_messages(messages: Sequence[Mapping[str, Any]]) -> List[Dict[str, str]]:
    """Return NFC-normalized ``[{"role", "content"}, ...]`` copies.

    :param messages: Raw chat messages.
    :returns: Normalized message dicts.
    """
    return [
        {"role": str(m["role"]), "content": unicodedata.normalize("NFC", str(m.get("content") or ""))}
        for m in messages
    ]


def render_hybrid_pair(
    messages: Sequence[Mapping[str, Any]],
    apply_template: Callable[..., str],
    thinking_enabled: bool = False,
) -> Tuple[str, str, str]:
    """Render one chat row into ``(full_text, prompt_prefix, supervised_completion)``.

    :param messages: ``[system, user, assistant]`` chat messages.
    :param apply_template: Tokenizer ``apply_chat_template`` callable taking
        ``(msgs, tokenize=False, add_generation_prompt=..., enable_thinking=...)``.
    :param thinking_enabled: Whether this row supervises a non-empty thinking trace.
    :returns: ``(full_rendered_text, masked_prompt_prefix, supervised_completion)``.
    :raises ValueError: When a thinking-enabled row lacks a valid ``<think>...</think>`` block
        or a non-thinking row contains stray think tags.
    """
    msgs = nfc_messages(messages)
    if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
        raise ValueError("messages must end with an assistant turn")
    prefix_msgs = msgs[:-1]
    raw_asst = msgs[-1]["content"]

    if not thinking_enabled:
        if "<think>" in raw_asst or "</think>" in raw_asst:
            raise ValueError("non-thinking row contains <think> tags in assistant content")
        prompt = unicodedata.normalize(
            "NFC",
            apply_template(prefix_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False),
        )
        # Ensure empty think block is part of the masked prompt prefix
        if not prompt.endswith(EMPTY_THINK):
            if prompt.endswith(ASSISTANT_OPEN):
                prompt = prompt + EMPTY_THINK
            else:
                raise ValueError(f"unexpected non-thinking prompt tail: {prompt[-40:]!r}")
        completion = raw_asst.strip() + IM_END + "\n"
        return prompt + completion, prompt, completion

    reasoning, answer = split_think_content(raw_asst)
    if reasoning is None or not reasoning or not answer:
        raise ValueError("thinking_enabled row must contain non-empty <think>...</think> followed by answer")
    prompt = unicodedata.normalize(
        "NFC",
        apply_template(prefix_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True),
    )
    if prompt.endswith(ASSISTANT_OPEN):
        prompt = prompt + "<think>\n"
    elif not prompt.endswith("<think>\n"):
        raise ValueError(f"unexpected thinking prompt tail: {prompt[-40:]!r}")
    completion = f"{reasoning}\n</think>\n\n{answer}{IM_END}\n"
    return prompt + completion, prompt, completion


def verify_hybrid_row(
    row: Mapping[str, Any],
    apply_template: Callable[..., str],
    encode: Callable[[str], List[int]],
    decode: Callable[[Sequence[int]], str],
    max_seq: int = 6144,
) -> Tuple[List[str], int]:
    """Run the rung-0 render + tokenization + label-mask guardrail on one row.

    :param row: JSONL row dict with ``messages`` and ``meta``.
    :param apply_template: Tokenizer ``apply_chat_template`` callable.
    :param encode: Tokenizer ``encode(text, add_special_tokens=False)`` callable.
    :param decode: Lossless tokenizer ``decode(ids, skip_special_tokens=False)`` callable.
    :param max_seq: Maximum allowed sequence length.
    :returns: ``(problems, total_tokens)``.
    """
    problems: List[str] = []
    meta = row.get("meta") or {}
    thinking = bool(meta.get("thinking_enabled"))
    try:
        full_text, prompt, completion = render_hybrid_pair(row["messages"], apply_template, thinking_enabled=thinking)
    except ValueError as exc:
        return [str(exc)], 0

    if full_text.count("<think>") != 1 or full_text.count("</think>") != 1:
        problems.append(f"expected exactly 1 <think>/</think> pair, got {full_text.count('<think>')}/{full_text.count('</think>')}")
    if not thinking and EMPTY_THINK not in full_text:
        problems.append("non-thinking row missing empty think block")

    p_ids = encode(prompt)
    c_ids = encode(completion)
    ids = p_ids + c_ids
    if len(ids) > max_seq:
        problems.append(f"sequence length {len(ids)} exceeds max_seq={max_seq}")
    if decode(p_ids) != prompt:
        problems.append("masked prompt ids do not round-trip decode to prompt")
    if decode(c_ids) != completion:
        problems.append("supervised completion ids do not round-trip decode to completion")
    if not thinking and ("<think>" in decode(c_ids) or "</think>" in decode(c_ids)):
        problems.append("think tag leaked into supervised tokens of a non-thinking row")
    return problems, len(ids)
