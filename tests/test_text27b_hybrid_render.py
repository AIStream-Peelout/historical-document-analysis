# File name: test_text27b_hybrid_render.py
# Date: 12/18/26
# Author: Isaac Godfried.
"""Unit tests for ``src.finetuning.text27b.hybrid_render``."""
from __future__ import annotations

from src.finetuning.text27b import hybrid_render as HR


def _fake_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs]
    if add_generation_prompt:
        if enable_thinking:
            parts.append("<|im_start|>assistant\n<think>\n")
        else:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


def _fake_encode(s: str) -> list[int]:
    return [ord(c) for c in s]


def _fake_decode(ids) -> str:
    return "".join(chr(i) for i in ids)


def test_non_thinking_row_masks_empty_think() -> None:
    """Non-thinking rows mask the empty think block and supervise only the answer."""
    row = {
        "messages": [
            {"role": "system", "content": "Sys"},
            {"role": "user", "content": "Translate"},
            {"role": "assistant", "content": "Peace."},
        ],
        "meta": {"thinking_enabled": False},
    }
    probs, n_tok = HR.verify_hybrid_row(row, _fake_template, _fake_encode, _fake_decode)
    assert probs == [] and n_tok > 0


def test_thinking_row_supervises_single_think_block_without_double_tags() -> None:
    """Thinking rows supervise reasoning + closing tag + answer with exactly one think pair."""
    row = {
        "messages": [
            {"role": "system", "content": "Sys"},
            {"role": "user", "content": "Date?"},
            {"role": "assistant", "content": "<think>\nSeleucid 1427 - 311 = 1116.\n</think>\n{\"year\": 1116}"},
        ],
        "meta": {"thinking_enabled": True},
    }
    probs, n_tok = HR.verify_hybrid_row(row, _fake_template, _fake_encode, _fake_decode)
    assert probs == [] and n_tok > 0
    full, prompt, comp = HR.render_hybrid_pair(row["messages"], _fake_template, thinking_enabled=True)
    assert full.count("<think>") == 1 and full.count("</think>") == 1
    assert prompt.endswith("<|im_start|>assistant\n<think>\n")
    assert comp.startswith("Seleucid 1427 - 311 = 1116.\n</think>\n\n{\"year\": 1116}")
