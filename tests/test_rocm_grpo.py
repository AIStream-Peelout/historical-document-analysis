"""Unit and integration tests for the Arm 4 ROCm -CER GRPO package."""

import json
import math
from pathlib import Path
from typing import List

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from src.finetuning.qwen_hebrew.rocm.grpo.config import (
    ARM3_MERGED_REPO,
    ARM3_MERGED_REVISION,
    get_arm4_grpo_config,
)
from src.finetuning.qwen_hebrew.rocm.grpo.loss import (
    grpo_rollout_loss,
    schulman_k3_kl,
    sequence_token_logprobs,
)
from src.finetuning.qwen_hebrew.rocm.grpo.pool import (
    build_grpo_page_order,
    classify_grpo_domain,
)
from src.finetuning.qwen_hebrew.rocm.grpo.rewards import (
    compute_group_advantages,
    detect_repetition_loop,
    score_rollout,
)
from src.finetuning.qwen_hebrew.rocm.grpo.run_grpo import (
    adaptive_max_new_tokens,
    find_latest_local_grpo_checkpoint,
    parse_args,
    trim_rollout_token_ids,
    verify_lm_only_lora_gate,
)


def test_arm4_grpo_config_and_cli_parsing() -> None:
    """Arm 4 config must pin Arm 3 step 1222 merged revision, 29 GB cap, and valid domain shares."""
    cfg = get_arm4_grpo_config()
    assert cfg.base_repo == ARM3_MERGED_REPO
    assert cfg.base_revision == ARM3_MERGED_REVISION
    assert cfg.max_steps == 150
    assert cfg.group_size == 4
    assert cfg.pages_per_step == 4
    assert cfg.vram_cap_gb == 29.0
    assert math.isclose(sum(cfg.domain_shares().values()), 1.0)

    args = parse_args(["--max-steps", "50", "--group-size", "4", "--smoke-only"])
    assert args.max_steps == 50
    assert args.group_size == 4
    assert args.smoke_only is True

    with pytest.raises(ValueError):
        get_arm4_grpo_config(group_size=1)


def test_detect_repetition_loop_and_score_rollout_penalties() -> None:
    """Verifiable reward must score clean text accurately and penalize loops, token caps, and collapses."""
    ref = "בשמך רחמנא אלדי אעלם בה מולאי אלשיך אלגליל אטאל אללה בקאה ואדאם עזה ונעמאה וכתבת הדא אלכתאב מן מצר"
    assert detect_repetition_loop(ref) is False

    # Consecutive repeated phrase loop.
    looped = ref[:30] + (" אלשיך אלגליל אטאל" * 6)
    assert detect_repetition_loop(looped) is True

    # Periodic tail diversity collapse.
    tail_loop = ref + (" אבגדהוזחטי כלמנסעפצקר " * 14)
    assert detect_repetition_loop(tail_loop) is True

    perfect = score_rollout(ref, ref, hit_token_limit=False)
    assert perfect.cer == 0.0
    assert perfect.reward == pytest.approx(1.0)
    assert not perfect.has_loop and not perfect.collapsed and not perfect.hit_token_limit

    # One-character substitution (dalet -> resh) should beat both collapse and loop.
    near = ref.replace("אלדי", "אלרי", 1)
    s_near = score_rollout(near, ref, hit_token_limit=False)
    assert 0.0 < s_near.cer < 0.05
    assert s_near.reward > 0.95

    # Collapsed / empty read must be strictly penalized below 0.0 (anti-abstention).
    s_empty = score_rollout("", ref, hit_token_limit=False)
    assert s_empty.collapsed is True
    assert s_empty.reward == pytest.approx(-0.25)

    # Loop + token-limit runaway gets heavy negative reward.
    s_runaway = score_rollout(looped, ref, hit_token_limit=True)
    assert s_runaway.has_loop is True
    assert s_runaway.hit_token_limit is True
    assert s_runaway.reward < 0.0


def test_compute_group_advantages_guards_and_normalization() -> None:
    """Group advantages must skip noisy targets and ties, and normalize valid groups to zero mean / unit std."""
    ref = "אבגדהוזחטיכלמנסעפצקרשת " * 10

    # Valid group with spread.
    scores = [
        score_rollout(ref, ref, hit_token_limit=False),
        score_rollout(ref.replace("א", "ב", 3), ref, hit_token_limit=False),
        score_rollout(ref.replace("א", "ג", 8), ref, hit_token_limit=False),
        score_rollout(ref[:-40], ref, hit_token_limit=False),
    ]
    advs, status = compute_group_advantages(scores, max_best_cer=0.45)
    assert status == "ok" and advs is not None and len(advs) == 4
    assert advs[0] > 0.0 and advs[-1] < 0.0
    assert abs(sum(advs)) < 1e-6
    std = math.sqrt(sum(a * a for a in advs) / len(advs))
    assert std == pytest.approx(1.0, abs=1e-4)

    # Noisy-target guard: even best rollout > 0.45 CER -> skip.
    bad_scores = [score_rollout("ש" * 200, ref, hit_token_limit=False) for _ in range(4)]
    adv_bad, st_bad = compute_group_advantages(bad_scores, max_best_cer=0.45)
    assert adv_bad is None and st_bad == "noisy_target"

    # Zero-variance tie guard -> skip.
    tied = [score_rollout(ref, ref, hit_token_limit=False) for _ in range(4)]
    adv_tie, st_tie = compute_group_advantages(tied, max_best_cer=0.45)
    assert adv_tie is None and st_tie == "zero_variance"


def test_grpo_loss_kl_signs_masking_and_clipping() -> None:
    """GRPO loss must mask prompt tokens, yield exact zero KL at identity, and clip extreme ratios."""
    torch.manual_seed(0)
    logits_pol = torch.randn(1, 6, 11, requires_grad=True)
    logits_ref = logits_pol.detach().clone()
    # First 3 tokens are prompt (-100), last 3 are response tokens.
    labels = torch.tensor([[-100, -100, -100, 2, 5, 7]])

    lp_pol, mask = sequence_token_logprobs(logits_pol, labels)
    lp_ref, _ = sequence_token_logprobs(logits_ref, labels)
    assert mask.tolist() == [[False, False, True, True, True]]

    kl_zero = schulman_k3_kl(lp_pol, lp_ref)
    assert torch.allclose(kl_zero, torch.zeros_like(kl_zero), atol=1e-6)

    # Positive advantage should pull probability UP (negative d(loss)/d(lp_pol) on response positions).
    loss_pos, diag_pos = grpo_rollout_loss(
        lp_pol, lp_pol.detach(), lp_ref, mask, advantage=1.5, kl_beta=0.04
    )
    assert diag_pos["kl"] == pytest.approx(0.0, abs=1e-6)
    assert diag_pos["n_tokens"] == 3.0
    loss_pos.backward()
    assert logits_pol.grad is not None
    # Prompt positions (t=0, t=1) predicting masked labels[1], labels[2] must receive zero gradient.
    assert torch.allclose(logits_pol.grad[:, :2, :], torch.zeros_like(logits_pol.grad[:, :2, :]))
    # Response logit at labels[3]=2 (predicted by logits[:, 2, 2]) must have negative gradient -> increases logit.
    assert logits_pol.grad[0, 2, 2].item() < 0.0

    # Divergent policy vs ref must yield strictly positive KL and active clipping when ratio > 1 + eps.
    lp_old = lp_pol.detach() - 0.5  # ratio = exp(0.5) ~= 1.65 > 1.20
    loss_clip, diag_clip = grpo_rollout_loss(
        lp_pol.detach() + 0.1, lp_old, lp_ref, mask, advantage=1.0, kl_beta=0.04, clip_eps=0.20
    )
    assert diag_clip["kl"] > 0.0
    assert diag_clip["clip_frac"] == pytest.approx(1.0)
    assert math.isfinite(loss_clip.item())


def test_build_grpo_page_order_filters_and_balances_domains() -> None:
    """GRPO page pool must drop external Arabic, non-full-page tasks, and out-of-range lengths."""
    sources: List[str] = []
    tasks: List[str] = []
    answers: List[str] = []
    valid_text = "א" * 300

    for _ in range(30):
        sources.append("pgp_edition_pages")
        tasks.append("fragment_transcribe")
        answers.append(valid_text)
    for _ in range(20):
        sources.append("ktiv_transcription")
        tasks.append("fragment_transcribe")
        answers.append(valid_text)
    for _ in range(15):
        sources.append("arabic_genizah")
        tasks.append("fragment_transcribe")
        answers.append(valid_text)
    # Rows that must be excluded:
    sources += ["arabic_muharaf", "ktiv_transcription", "pgp_edition", "pgp_edition"]
    tasks += ["fragment_transcribe", "line_transcribe", "fragment_transcribe", "fragment_transcribe"]
    answers += [valid_text, valid_text, "short", "א" * 5000]

    assert classify_grpo_domain("arabic_muharaf") is None
    assert classify_grpo_domain("pgp_edition") == "documentary"
    assert classify_grpo_domain("ktiv_transcription") == "ktiv"
    assert classify_grpo_domain("arabic_genizah") == "arabic_genizah"

    stream, stats = build_grpo_page_order(
        sources,
        tasks,
        answers,
        domain_shares={"documentary": 0.60, "ktiv": 0.25, "arabic_genizah": 0.15},
        seed=3407,
        target_stream_len=1000,
    )
    assert len(stream) == 1000
    assert all(idx < 65 for idx in stream)  # none of the 4 excluded rows ever sampled
    assert stats["excluded"]["non_genizah_domain"] == 1
    assert stats["excluded"]["non_full_page_task"] == 1
    assert stats["excluded"]["too_short"] == 1
    assert stats["excluded"]["too_long"] == 1
    # Shares over 1,000 draws should track 60 / 25 / 15 closely.
    assert 550 <= stats["drawn_by_domain"]["documentary"] <= 650
    assert 200 <= stats["drawn_by_domain"]["ktiv"] <= 300
    assert 110 <= stats["drawn_by_domain"]["arabic_genizah"] <= 190


def test_lm_only_gate_disable_adapter_ref_and_rollout_helpers(tmp_path: Path) -> None:
    """LM-only PEFT gate, disable_adapter() reference parity, EOS trimming, and checkpoint discovery."""

    class _MiniVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = nn.ModuleDict({"proj": nn.Linear(4, 4)})
            self.language_model = nn.ModuleDict({"q_proj": nn.Linear(4, 4)})

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.language_model["q_proj"](self.visual["proj"](x))

    torch.manual_seed(0)
    base = _MiniVLM()
    x = torch.randn(2, 4)
    with torch.no_grad():
        base_out = base(x).clone()

    peft_m = get_peft_model(base, LoraConfig(r=2, lora_alpha=2, target_modules=r".*language_model\.q_proj"))
    gate = verify_lm_only_lora_gate(peft_m)
    assert gate["lm_lora_pairs"] == 1

    # Perturb LoRA B so policy diverges from base, then verify disable_adapter() recovers exact base_out.
    with torch.no_grad():
        for name, param in peft_m.named_parameters():
            if "lora_B" in name:
                param.fill_(0.5)
        pol_out = peft_m(x)
        with peft_m.disable_adapter():
            ref_out = peft_m(x)
    assert not torch.allclose(pol_out, base_out)
    assert torch.allclose(ref_out, base_out, atol=1e-6)

    # EOS trimming & adaptive token cap helpers.
    trimmed, found = trim_rollout_token_ids(torch.tensor([10, 11, 2, 99, 99]), eos_token_ids=[2], pad_token_id=0)
    assert found is True and trimmed.tolist() == [10, 11, 2]
    trimmed2, found2 = trim_rollout_token_ids(torch.tensor([10, 11, 0, 0]), eos_token_ids=[2], pad_token_id=0)
    assert found2 is False and trimmed2.tolist() == [10, 11]
    assert adaptive_max_new_tokens(300, 600) == 728
    assert adaptive_max_new_tokens(2000, 4000, cap=2400) == 2400

    # Local checkpoint discovery picks highest complete step and ignores incomplete dirs.
    (tmp_path / "checkpoint-50").mkdir()
    for fn in ("optimizer.pt", "scheduler.pt", "adapter_model.safetensors"):
        (tmp_path / "checkpoint-50" / fn).write_bytes(b"ok")
    (tmp_path / "checkpoint-50" / "grpo_state.json").write_text(json.dumps({"global_step": 50}))
    (tmp_path / "checkpoint-100").mkdir()  # incomplete
    (tmp_path / "checkpoint-100" / "grpo_state.json").write_text(json.dumps({"global_step": 100}))
    found_ckpt = find_latest_local_grpo_checkpoint(tmp_path)
    assert found_ckpt == (tmp_path / "checkpoint-50", 50)
