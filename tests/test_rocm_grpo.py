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
    get_arm4b_grpo_config,
    get_arm4c_grpo_config,
    get_grpo_preset,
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
    build_grpo_param_groups,
    collect_visual_modules_to_save,
    find_latest_local_grpo_checkpoint,
    full_weight_rel_deltas,
    generate_group_rollouts,
    lora_b_median_norm,
    parse_args,
    trim_rollout_token_ids,
    verify_grpo_trainable_gate,
    verify_lm_only_lora_gate,
)
from src.finetuning.qwen_hebrew.rocm.vision_ablation.trainer import (
    cast_full_weights_to_float32,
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


def test_arm4b_preset_config_cli_and_validation() -> None:
    """Arm 4b preset must configure dosed LR/alpha/KL/PPO-2 and isolated HF repos."""
    cfg = get_arm4b_grpo_config()
    assert cfg.run_id == "arm4b_grpo_dosed"
    assert cfg.base_repo == ARM3_MERGED_REPO
    assert cfg.base_revision == ARM3_MERGED_REVISION
    assert cfg.lora_r == 16
    assert cfg.lora_alpha == 32
    assert cfg.learning_rate == pytest.approx(5e-5)
    assert cfg.kl_beta == pytest.approx(0.01)
    assert cfg.ppo_epochs == 2
    assert cfg.max_steps == 250
    assert cfg.batch_generate_group is True
    assert cfg.max_kl_guard == pytest.approx(0.15)
    assert cfg.ckpt_repo.endswith("arm4b-grpo-rocm-ckpt")
    assert cfg.merged_repo.endswith("arm4b-grpo-rocm")
    assert cfg.output_dir == "outputs_arm4b_grpo_rocm"

    args = parse_args(["--preset", "arm4b", "--ppo-epochs", "3", "--no-batch-generate"])
    resolved = get_grpo_preset(
        args.preset,
        max_steps=args.max_steps,
        group_size=args.group_size,
        pages_per_step=args.pages_per_step,
        vram_cap_gb=args.vram_cap_gb,
        ppo_epochs=args.ppo_epochs,
        learning_rate=args.learning_rate,
        kl_beta=args.kl_beta,
        batch_generate_group=not args.no_batch_generate,
    )
    assert resolved.max_steps == 250
    assert resolved.ppo_epochs == 3
    assert resolved.batch_generate_group is False

    with pytest.raises(ValueError):
        get_grpo_preset("unknown")
    with pytest.raises(ValueError):
        get_arm4b_grpo_config(ppo_epochs=0)
    with pytest.raises(ValueError):
        get_arm4b_grpo_config(kl_beta=-0.01)


def test_generate_group_rollouts_batched_and_oom_chunk_fallback() -> None:
    """Batched rollout generator must call generate once when healthy and halve chunks on OOM."""

    class _DummyTok:
        def decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
            return "א" * int(ids.numel())

    class _DummyModel:
        def __init__(self, fail_batch_gt: int) -> None:
            self.fail_batch_gt = fail_batch_gt
            self.call_batches: List[int] = []

        def generate(self, **kwargs: object) -> torch.Tensor:
            n_seq = int(kwargs["num_return_sequences"])  # type: ignore[arg-type]
            self.call_batches.append(n_seq)
            if n_seq > self.fail_batch_gt:
                raise torch.cuda.OutOfMemoryError("simulated OOM")
            prompt_ids = kwargs["input_ids"]
            assert isinstance(prompt_ids, torch.Tensor)
            # Prompt len 3 + 4 generated tokens ending in EOS=2.
            gen = torch.tensor([[10, 11, 12, 2]], dtype=torch.long).repeat(n_seq, 1)
            return torch.cat([prompt_ids.repeat(n_seq, 1), gen], dim=1)

    prompt_inputs = {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long)}
    tok = _DummyTok()
    dev = torch.device("cpu")

    # Healthy batched path: single call with num_return_sequences=4.
    m_fast = _DummyModel(fail_batch_gt=4)
    ids_fast, scores_fast, n_toks, gen_s = generate_group_rollouts(
        m_fast,
        tok,
        prompt_inputs,
        prompt_len=3,
        answer="אאאא",
        group_size=4,
        max_new_tokens=16,
        temperature=0.7,
        top_p=0.95,
        repetition_penalty=1.05,
        eos_ids=[2],
        pad_id=0,
        device=dev,
        batch_generate=True,
    )
    assert m_fast.call_batches == [4]
    assert len(ids_fast) == 4 and len(scores_fast) == 4
    assert n_toks == 16 and gen_s >= 0.0

    # OOM fallback path: fails at batch=4, halves to 2+2 and succeeds cleanly.
    m_oom = _DummyModel(fail_batch_gt=2)
    ids_oom, scores_oom, n_toks_oom, _ = generate_group_rollouts(
        m_oom,
        tok,
        prompt_inputs,
        prompt_len=3,
        answer="אאאא",
        group_size=4,
        max_new_tokens=16,
        temperature=0.7,
        top_p=0.95,
        repetition_penalty=1.05,
        eos_ids=[2],
        pad_id=0,
        device=dev,
        batch_generate=True,
    )
    assert m_oom.call_batches == [4, 2, 2]
    assert len(ids_oom) == 4 and len(scores_oom) == 4 and n_toks_oom == 16


def test_lora_b_median_norm_and_ppo_second_epoch_movement() -> None:
    """PPO epoch 2 must activate non-unit policy ratios and grow lora_B norm cleanly."""

    class _MiniLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = nn.ModuleDict({"q_proj": nn.Linear(6, 8)})

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.language_model["q_proj"](x)

    torch.manual_seed(7)
    base = _MiniLM()
    peft_m = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=r".*q_proj"))
    assert lora_b_median_norm(peft_m) == pytest.approx(0.0)

    x = torch.randn(1, 5, 6)
    labels = torch.tensor([[-100, -100, 1, 3, 5]])
    with torch.no_grad(), peft_m.disable_adapter():
        lp_ref, mask = sequence_token_logprobs(peft_m(x), labels)

    opt = torch.optim.AdamW([p for p in peft_m.parameters() if p.requires_grad], lr=5e-2)

    # Epoch 0: ratio == 1.0, KL == 0.0.
    lp0, _ = sequence_token_logprobs(peft_m(x), labels)
    lp_old = lp0.detach()
    loss0, diag0 = grpo_rollout_loss(lp0, lp_old, lp_ref, mask, advantage=1.2, kl_beta=0.01)
    assert diag0["mean_ratio"] == pytest.approx(1.0, abs=1e-6)
    loss0.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    assert lora_b_median_norm(peft_m) > 0.0

    # Epoch 1: policy moved relative to lp_old -> non-unit ratio and strictly positive KL.
    lp1, _ = sequence_token_logprobs(peft_m(x), labels)
    loss1, diag1 = grpo_rollout_loss(lp1, lp_old, lp_ref, mask, advantage=1.2, kl_beta=0.01)
    assert diag1["mean_ratio"] != pytest.approx(1.0, abs=1e-4)
    assert diag1["kl"] > 0.0
    assert math.isfinite(loss1.item())


def test_arm4c_multimodal_config_selection_diff_lr_and_disable_adapter_parity() -> None:
    """Arm 4c must select merger + top-K ViT blocks, apply 3 differential LRs, and keep disable_adapter exact."""
    cfg = get_arm4c_grpo_config()
    assert cfg.run_id == "arm4c_grpo_multimodal"
    assert cfg.lora_r == 64 and cfg.lora_alpha == 64
    assert cfg.learning_rate == pytest.approx(3e-5)
    assert cfg.merger_lr == pytest.approx(5e-6)
    assert cfg.vision_lr == pytest.approx(3e-6)
    assert cfg.kl_beta == pytest.approx(0.025)
    assert cfg.max_kl_guard == pytest.approx(0.06)
    assert cfg.min_reward_std == pytest.approx(0.02)
    assert cfg.max_steps == 75 and cfg.save_steps == 15
    assert cfg.unfreeze_merger is True and cfg.unfreeze_top_vit_blocks == 6
    assert cfg.has_visual_unfreeze() is True
    assert get_grpo_preset("arm4c") == cfg

    args = parse_args(["--preset", "arm4c"])
    assert args.preset == "arm4c"

    # Synthetic Qwen3-VL-like hierarchy: patch_embed, 8 ViT blocks (0..7), deepstack_merger_list, merger, LM.
    class _MiniBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(4)
            self.proj = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.proj(self.norm1(x))

    class _MiniMerger(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(4)
            self.linear_fc1 = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.linear_fc1(self.norm(x))

    class _MiniQwenVL(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = nn.Module()
            self.visual.patch_embed = nn.Module()
            self.visual.patch_embed.proj = nn.Linear(4, 4)
            self.visual.blocks = nn.ModuleList([_MiniBlock() for _ in range(8)])
            self.visual.deepstack_merger_list = nn.ModuleList([_MiniMerger()])
            self.visual.merger = _MiniMerger()
            self.language_model = nn.ModuleDict({"q_proj": nn.Linear(4, 6)})

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.visual.patch_embed.proj(x)
            for blk in self.visual.blocks:
                h = blk(h)
            h = self.visual.merger(h) + self.visual.deepstack_merger_list[0](h)
            return self.language_model["q_proj"](h)

    torch.manual_seed(11)
    base = _MiniQwenVL()
    x = torch.randn(1, 5, 4)
    with torch.no_grad():
        arm3_ref_out = base(x).clone()

    # Unfreeze merger + top 2 ViT blocks (blocks.6 and blocks.7 of 0..7).
    small_cfg = get_arm4c_grpo_config(unfreeze_top_vit_blocks=2)
    vis_mods, min_blk = collect_visual_modules_to_save(
        base,
        unfreeze_merger=small_cfg.unfreeze_merger,
        unfreeze_top_vit_blocks=small_cfg.unfreeze_top_vit_blocks,
    )
    assert min_blk == 6
    assert "visual.merger.linear_fc1" in vis_mods
    assert "visual.deepstack_merger_list.0.linear_fc1" in vis_mods
    assert "visual.blocks.6.proj" in vis_mods
    assert "visual.blocks.7.proj" in vis_mods
    assert not any("patch_embed" in m or "blocks.5" in m or "blocks.0" in m for m in vis_mods)

    peft_m = get_peft_model(
        base,
        LoraConfig(
            r=2,
            lora_alpha=2,
            target_modules=r".*language_model\.q_proj",
            modules_to_save=vis_mods,
        ),
    )
    n_fp32 = cast_full_weights_to_float32(peft_m)
    assert n_fp32 > 0

    gate = verify_grpo_trainable_gate(peft_m, small_cfg, min_unfrozen_block=min_blk)
    assert gate["lm_lora_pairs"] == 1
    assert gate["merger_trainable_tensors"] > 0
    assert gate["vision_top_trainable_tensors"] > 0

    groups = build_grpo_param_groups(peft_m, small_cfg, min_unfrozen_block=min_blk)
    assert groups[0]["lr_bucket"] == "lm_lora"
    lrs_by_bucket = {g["lr_bucket"]: g["lr"] for g in groups}
    assert lrs_by_bucket == {
        "lm_lora": pytest.approx(3e-5),
        "merger_full": pytest.approx(5e-6),
        "vision_top": pytest.approx(3e-6),
    }
    # Biases and LayerNorms must land in no_decay groups with weight_decay == 0.0.
    no_decay_groups = [g for g in groups if g["group_name"].endswith("_no_decay")]
    assert no_decay_groups and all(g["weight_decay"] == 0.0 for g in no_decay_groups)

    # Run a GRPO backward + optimizer step and verify gradients + movement + disable_adapter() parity.
    labels = torch.tensor([[-100, -100, 1, 3, 4]])
    with torch.no_grad(), peft_m.disable_adapter():
        lp_ref, mask = sequence_token_logprobs(peft_m(x), labels)

    opt = torch.optim.AdamW(groups)
    lp_pol, _ = sequence_token_logprobs(peft_m(x), labels)
    loss, _ = grpo_rollout_loss(lp_pol, lp_pol.detach(), lp_ref, mask, advantage=1.5, kl_beta=0.025)
    loss.backward()

    # Frozen lower ViT block (blocks.0) and patch_embed must have zero gradients; unfrozen top block & merger nonzero.
    for n, p in peft_m.named_parameters():
        if "patch_embed" in n or "blocks.0." in n:
            assert p.grad is None or p.grad.abs().max().item() == 0.0
    assert any(p.grad is not None and p.grad.abs().max().item() > 0 for n, p in peft_m.named_parameters() if "merger" in n and p.requires_grad)
    assert any(p.grad is not None and p.grad.abs().max().item() > 0 for n, p in peft_m.named_parameters() if "blocks.7." in n and p.requires_grad)

    # Boost LR slightly for one synthetic step so movement is clearly measurable.
    for g in opt.param_groups:
        g["lr"] = 1e-2
    opt.step()
    opt.zero_grad(set_to_none=True)

    deltas = full_weight_rel_deltas(peft_m)
    assert deltas["merger_rel_delta"] > 0.0
    assert deltas["vision_top_rel_delta"] > 0.0

    with torch.no_grad():
        pol_after = peft_m(x)
        with peft_m.disable_adapter():
            ref_after = peft_m(x)
    assert not torch.allclose(pol_after, arm3_ref_out)
    assert torch.allclose(ref_after, arm3_ref_out, atol=1e-6)
