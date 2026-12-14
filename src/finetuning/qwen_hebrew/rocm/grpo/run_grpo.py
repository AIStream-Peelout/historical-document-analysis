"""End-to-end ROCm runner for Arm 4 verifiable -CER GRPO on top of Arm 3 step 1222.

Design highlights for the headless 32 GB Radeon AI PRO R9700:

* Loads Arm 3 step 1222 merged 16-bit in 4-bit LM + bf16 vision, freezes the 576M vision
  tower completely, and attaches a fresh ``r=16`` LM LoRA policy.
* Uses ``model.disable_adapter()`` for exact frozen-Arm-3 reference log-probabilities
  with zero second-model VRAM overhead.
* Generates ``G=4`` rollouts per page under KV-cached inference, filters out suspect
  targets (``best_cer > 0.45``) and zero-variance groups, then backpropagates one rollout
  at a time with gradient checkpointing (~15–17 GB peak VRAM).
* Supports exact step + stream-cursor checkpoint resume, W&B telemetry, and private HF
  checkpoint + ``merged_16bit`` publishing.
"""

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")

import torch
from huggingface_hub import HfApi, login
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoImageProcessor, get_cosine_schedule_with_warmup

from src.finetuning.qwen_hebrew.rocm.grpo.config import GrpoConfig, get_arm4_grpo_config
from src.finetuning.qwen_hebrew.rocm.grpo.loss import (
    grpo_rollout_loss,
    sequence_token_logprobs,
)
from src.finetuning.qwen_hebrew.rocm.grpo.pool import build_grpo_page_order
from src.finetuning.qwen_hebrew.rocm.grpo.rewards import (
    RolloutScore,
    compute_group_advantages,
    score_rollout,
)
from src.finetuning.qwen_hebrew.rocm.vision_ablation.param_groups import is_visual_param
from src.finetuning.qwen_hebrew.rocm.vision_ablation.union_dataset import (
    prepare_full_union_dataset,
)


def adaptive_max_new_tokens(
    target_tokens: int,
    answer_chars: int,
    *,
    cap: int = 2400,
    floor: int = 512,
) -> int:
    """Compute a per-page generation cap large enough for clean reads yet tight on loops.

    :param target_tokens: Precomputed reference token count from the dataset row.
    :type target_tokens: int
    :param answer_chars: Reference character length fallback when ``target_tokens`` is 0.
    :type answer_chars: int
    :param cap: Hard upper ceiling on generated tokens.
    :type cap: int
    :param floor: Minimum generation budget for short pages.
    :type floor: int
    :return: Maximum new tokens to allow during rollout generation.
    :rtype: int
    """
    est_tokens = max(int(target_tokens or 0), max(1, int(answer_chars) // 2))
    return min(int(cap), max(int(floor), int(2.0 * est_tokens) + 128))


def trim_rollout_token_ids(
    gen_ids: torch.Tensor,
    eos_token_ids: Sequence[int],
    pad_token_id: Optional[int],
) -> Tuple[torch.Tensor, bool]:
    """Keep generated tokens up through the first EOS token and report whether EOS appeared.

    Keeping the terminating EOS token inside the GRPO response sequence teaches the policy
    when to stop cleanly instead of looping to ``max_new_tokens``.

    :param gen_ids: 1-D tensor of newly generated token IDs (excluding prompt tokens).
    :type gen_ids: torch.Tensor
    :param eos_token_ids: Valid end-of-sequence token IDs for the tokenizer.
    :type eos_token_ids: Sequence[int]
    :param pad_token_id: Optional padding token ID to strip if trailing.
    :type pad_token_id: Optional[int]
    :return: Tuple ``(trimmed_1d_ids, found_eos)``.
    :rtype: Tuple[torch.Tensor, bool]
    """
    eos_set = {int(t) for t in eos_token_ids if t is not None}
    ids_list = gen_ids.tolist()
    for pos, tok_id in enumerate(ids_list):
        if int(tok_id) in eos_set:
            return gen_ids[: pos + 1], True
    if pad_token_id is not None:
        end = len(ids_list)
        while end > 0 and int(ids_list[end - 1]) == int(pad_token_id):
            end -= 1
        return gen_ids[:end], False
    return gen_ids, False


def verify_lm_only_lora_gate(model: torch.nn.Module) -> Dict[str, int]:
    """Assert that ONLY language-model LoRA weights are trainable and vision is 100% frozen.

    :param model: PEFT-wrapped GRPO policy model.
    :type model: torch.nn.Module
    :return: Dictionary with trainable LM LoRA tensor counts and parameter totals.
    :rtype: Dict[str, int]
    :raises AssertionError: If any vision parameter is trainable or LM LoRA is missing.
    """
    vis_trainable = [
        name for name, p in model.named_parameters()
        if p.requires_grad and is_visual_param(name)
    ]
    lm_lora_a = [
        name for name, p in model.named_parameters()
        if p.requires_grad and not is_visual_param(name) and "lora_A" in name
    ]
    lm_non_lora = [
        name for name, p in model.named_parameters()
        if p.requires_grad and not is_visual_param(name) and "lora_" not in name
    ]
    assert not vis_trainable, f"GRPO gate failed: vision params must stay frozen ({vis_trainable[:5]})"
    assert not lm_non_lora, f"GRPO gate failed: unexpected non-LoRA LM params ({lm_non_lora[:5]})"
    assert len(lm_lora_a) > 0, "GRPO gate failed: zero trainable LM LoRA tensors"
    return {
        "lm_lora_pairs": len(lm_lora_a),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def _resolve_eos_ids(tokenizer: Any) -> Tuple[List[int], Optional[int]]:
    """Extract all valid EOS token IDs and pad token ID from a Qwen3-VL processor/tokenizer.

    :param tokenizer: Processor or tokenizer returned by Unsloth.
    :return: Tuple ``(eos_ids, pad_id)``.
    :rtype: Tuple[List[int], Optional[int]]
    """
    tok = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer
    eos_ids: List[int] = []
    raw_eos = getattr(tok, "eos_token_id", None)
    if isinstance(raw_eos, int):
        eos_ids.append(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        eos_ids.extend(int(x) for x in raw_eos)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
        eos_ids.append(im_end)
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None and eos_ids:
        pad_id = eos_ids[0]
    return eos_ids, pad_id


def build_prompt_inputs(
    processor: Any,
    row: Dict[str, Any],
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Tokenize one image + transcription prompt using the canonical Qwen3-VL chat template.

    :param processor: ``Qwen3VLProcessor`` with 6.5–7 MP image policy configured.
    :param row: Dataset row containing ``image`` and ``question``.
    :type row: Dict[str, Any]
    :param device: Target accelerator device.
    :type device: torch.device
    :return: Tuple ``(inputs_dict_on_device, prompt_token_length)``.
    :rtype: Tuple[Dict[str, torch.Tensor], int]
    """
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": row["image"]},
                {"type": "text", "text": row["question"]},
            ],
        }
    ]
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    encoded = processor(
        text=[prompt_text],
        images=[row["image"]],
        return_tensors="pt",
        padding=False,
    )
    on_device = {
        k: (v.to(device) if torch.is_tensor(v) else v)
        for k, v in encoded.items()
    }
    prompt_len = int(on_device["input_ids"].shape[1])
    return on_device, prompt_len


def build_grpo_model_and_optimizer(
    config: GrpoConfig,
) -> Tuple[Any, Any, torch.optim.Optimizer, Any, Dict[str, Any]]:
    """Load merged Arm 3 step 1222, attach LM-only GRPO LoRA, and construct AdamW-8bit + cosine LR.

    :param config: Frozen GRPO configuration.
    :type config: GrpoConfig
    :return: Tuple ``(model, processor, optimizer, scheduler, setup_info)``.
    :rtype: Tuple[Any, Any, torch.optim.Optimizer, Any, Dict[str, Any]]
    """
    import bitsandbytes as bnb
    from unsloth import FastVisionModel

    model, processor = FastVisionModel.from_pretrained(
        config.base_repo,
        revision=config.base_revision,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
        max_seq_length=config.max_seq_length,
    )
    resolved_rev = getattr(model.config, "_commit_hash", None)
    if resolved_rev is not None:
        assert resolved_rev == config.base_revision, (
            f"Arm 3 base revision mismatch: {resolved_rev} != {config.base_revision}"
        )

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        random_state=config.seed,
    )

    processor.image_processor = AutoImageProcessor.from_pretrained(
        config.processor_repo,
        min_pixels=config.min_pixels,
        max_pixels=config.max_pixels,
    )

    gate_info = verify_lm_only_lora_gate(model)
    decay_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and not n.endswith(".bias")
    ]
    no_decay_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and n.endswith(".bias")
    ]
    param_groups = [{"params": decay_params, "weight_decay": config.weight_decay}]
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "weight_decay": 0.0})

    optimizer = bnb.optim.AdamW8bit(param_groups, lr=config.learning_rate)
    warmup_steps = max(1, int(math.ceil(config.max_steps * config.warmup_ratio)))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=config.max_steps,
    )
    setup_info = {
        "resolved_base_revision": resolved_rev,
        "warmup_steps": warmup_steps,
        **gate_info,
    }
    print(
        f"GRPO model ready: base={config.base_repo}@{config.base_revision[:8]} "
        f"trainable={gate_info['trainable_params'] / 1e6:.2f}M (LM LoRA only, vision frozen)",
        flush=True,
    )
    return model, processor, optimizer, scheduler, setup_info


def save_grpo_checkpoint(
    model: Any,
    processor: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    out_dir: Path,
    state: Dict[str, Any],
    *,
    ckpt_repo: str,
    push_to_hub: bool,
) -> Path:
    """Save a complete resumable GRPO checkpoint locally and optionally push to HF Hub.

    :param model: Active PEFT GRPO model.
    :param processor: Qwen3-VL processor.
    :param optimizer: Optimizer instance.
    :param scheduler: LR scheduler instance.
    :param out_dir: Run output directory.
    :type out_dir: Path
    :param state: Resumable step/cursor/stats state dictionary.
    :type state: Dict[str, Any]
    :param ckpt_repo: Private Hugging Face checkpoint repo ID.
    :type ckpt_repo: str
    :param push_to_hub: Whether to upload ``last-checkpoint`` to ``ckpt_repo``.
    :type push_to_hub: bool
    :return: Path to the saved checkpoint directory.
    :rtype: Path
    """
    step = int(state["global_step"])
    ckpt_dir = out_dir / f"checkpoint-{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    processor.save_pretrained(str(ckpt_dir))
    torch.save(optimizer.state_dict(), ckpt_dir / "optimizer.pt")
    torch.save(scheduler.state_dict(), ckpt_dir / "scheduler.pt")
    (ckpt_dir / "grpo_state.json").write_text(
        json.dumps(state, indent=2) + "\n", encoding="utf-8"
    )

    if push_to_hub:
        api = HfApi()
        api.create_repo(ckpt_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            repo_id=ckpt_repo,
            repo_type="model",
            folder_path=str(ckpt_dir),
            path_in_repo="last-checkpoint",
            commit_message=f"GRPO checkpoint step {step}",
        )
        print(f"pushed checkpoint step {step} -> {ckpt_repo}/last-checkpoint", flush=True)
    return ckpt_dir


def find_latest_local_grpo_checkpoint(out_dir: Path) -> Optional[Tuple[Path, int]]:
    """Locate the highest-step complete local GRPO checkpoint directory under ``out_dir``.

    :param out_dir: Run output directory.
    :type out_dir: Path
    :return: Tuple ``(checkpoint_dir, global_step)`` or ``None`` if none exist.
    :rtype: Optional[Tuple[Path, int]]
    """
    if not out_dir.is_dir():
        return None
    best: Optional[Tuple[Path, int]] = None
    required = ("grpo_state.json", "optimizer.pt", "scheduler.pt", "adapter_model.safetensors")
    for cand in sorted(out_dir.glob("checkpoint-*")):
        if not cand.is_dir():
            continue
        if not all((cand / fname).is_file() for fname in required):
            continue
        st = json.loads((cand / "grpo_state.json").read_text(encoding="utf-8"))
        step = int(st["global_step"])
        if best is None or step > best[1]:
            best = (cand, step)
    return best


def run_grpo(
    config: GrpoConfig,
    *,
    work_root: Path,
    smoke_only: bool = False,
    skip_push: bool = False,
    allow_non_rocm: bool = False,
) -> Dict[str, Any]:
    """Execute the Arm 4 verifiable ``-CER`` GRPO run end-to-end on ROCm.

    :param config: Frozen GRPO configuration.
    :type config: GrpoConfig
    :param work_root: Local working root (reuses unpacked ``full_union`` datasets when present).
    :type work_root: Path
    :param smoke_only: When ``True``, run 2 fast steps (1 page/step, ``G=2``) with no Hub push.
    :type smoke_only: bool
    :param skip_push: Disable Hugging Face checkpoint and merged-model uploads.
    :type skip_push: bool
    :param allow_non_rocm: Permit non-ROCm CUDA execution for testing.
    :type allow_non_rocm: bool
    :return: Summary dictionary persisted to ``ROCM_GRPO_STATE.json``.
    :rtype: Dict[str, Any]
    """
    import wandb
    from unsloth import FastVisionModel

    assert torch.cuda.is_available(), "No GPU detected"
    if not allow_non_rocm:
        assert bool(torch.version.hip), (
            f"Expected ROCm/HIP PyTorch build, got hip={torch.version.hip!r} cuda={torch.version.cuda!r}"
        )

    if os.environ.get("HF_TOKEN"):
        login(token=os.environ["HF_TOKEN"])

    eff_max_steps = 2 if smoke_only else config.max_steps
    eff_group_size = 2 if smoke_only else config.group_size
    eff_pages_per_step = 1 if smoke_only else config.pages_per_step
    eff_save_steps = 2 if smoke_only else config.save_steps
    eff_push = not (skip_push or smoke_only)

    work_root = work_root.expanduser().resolve()
    out_dir = work_root / (f"smoke_{config.output_dir}" if smoke_only else config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(
        f"=== Starting {config.run_id} (smoke={smoke_only}, steps={eff_max_steps}, "
        f"G={eff_group_size}, pages/step={eff_pages_per_step}) ===\n"
        f"GPU={gpu_name} VRAM={total_vram_gb:.2f} GB cap={config.vram_cap_gb:.1f} GB",
        flush=True,
    )

    _, train_ds, _, union_summary = prepare_full_union_dataset(work_root)
    page_stream, pool_stats = build_grpo_page_order(
        train_ds.column("source"),
        train_ds.column("task"),
        train_ds.column("answer"),
        domain_shares=config.domain_shares(),
        min_target_chars=config.min_target_chars,
        max_target_chars=config.max_target_chars,
        seed=config.seed,
        target_stream_len=max(2400, eff_max_steps * eff_pages_per_step * 4),
    )
    print(f"GRPO pool ready: {pool_stats}", flush=True)

    eff_cfg = get_arm4_grpo_config(
        max_steps=eff_max_steps,
        group_size=eff_group_size,
        pages_per_step=eff_pages_per_step,
        vram_cap_gb=config.vram_cap_gb,
    )
    model, processor, optimizer, scheduler, setup_info = build_grpo_model_and_optimizer(eff_cfg)
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    eos_ids, pad_id = _resolve_eos_ids(processor)
    device = next(model.parameters()).device

    # Resume cleanly if a local checkpoint exists.
    global_step = 0
    stream_cursor = 0
    total_skipped_noisy = 0
    total_skipped_zero_var = 0
    resume_hit = find_latest_local_grpo_checkpoint(out_dir)
    if resume_hit is not None:
        ckpt_dir, saved_step = resume_hit
        sd = load_file(str(ckpt_dir / "adapter_model.safetensors"))
        set_peft_model_state_dict(model, sd)
        optimizer.load_state_dict(torch.load(ckpt_dir / "optimizer.pt", map_location="cpu"))
        scheduler.load_state_dict(torch.load(ckpt_dir / "scheduler.pt", map_location="cpu"))
        saved_state = json.loads((ckpt_dir / "grpo_state.json").read_text(encoding="utf-8"))
        global_step = int(saved_state["global_step"])
        stream_cursor = int(saved_state["stream_cursor"])
        total_skipped_noisy = int(saved_state.get("total_skipped_noisy", 0))
        total_skipped_zero_var = int(saved_state.get("total_skipped_zero_var", 0))
        print(f"resumed GRPO from {ckpt_dir} at step {global_step}, cursor {stream_cursor}", flush=True)

    run_name = f"{config.wandb_run_name}_smoke" if smoke_only else config.wandb_run_name
    wandb.init(
        project=config.wandb_project,
        name=run_name,
        tags=list(config.wandb_tags) + (["smoke"] if smoke_only else []),
        config={
            "run_id": config.run_id,
            "base_repo": config.base_repo,
            "base_revision": config.base_revision,
            "max_steps": eff_max_steps,
            "group_size": eff_group_size,
            "pages_per_step": eff_pages_per_step,
            "learning_rate": config.learning_rate,
            "kl_beta": config.kl_beta,
            "clip_eps": config.clip_eps,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "repetition_penalty": config.repetition_penalty,
            "max_best_rollout_cer": config.max_best_rollout_cer,
            "vram_cap_gb": config.vram_cap_gb,
            "gpu": gpu_name,
            "vram_total_gb": round(total_vram_gb, 2),
            "pool_stats": pool_stats,
            "setup_info": setup_info,
            "union_train_rows": union_summary["train"]["unique_rows"],
        },
        allow_val_change=True,
    )

    # Pre-training reference-policy + LM-only gradient gate on page 0.
    gate_row = train_ds[page_stream[0]]
    gate_inputs, gate_prompt_len = build_prompt_inputs(processor, gate_row, device)
    assert gate_inputs["pixel_values"].shape[0] > 20_000, (
        f"GRPO gate failed: pixel rows={gate_inputs['pixel_values'].shape[0]} (< 20k for full page)"
    )
    fake_resp = torch.tensor([[eos_ids[0], eos_ids[0]]], dtype=torch.long, device=device)
    gate_full_ids = torch.cat([gate_inputs["input_ids"], fake_resp], dim=1)
    gate_labels = gate_full_ids.clone()
    gate_labels[:, :gate_prompt_len] = -100
    gate_attn = torch.ones_like(gate_full_ids)
    model.eval()
    with torch.no_grad(), model.disable_adapter():
        ref_logits = model(
            input_ids=gate_full_ids,
            attention_mask=gate_attn,
            pixel_values=gate_inputs["pixel_values"],
            image_grid_thw=gate_inputs["image_grid_thw"],
            use_cache=False,
        ).logits
        ref_lp, gate_mask = sequence_token_logprobs(ref_logits, gate_labels)
        assert torch.isfinite(ref_lp).all(), "Reference logprobs contain non-finite values"
    FastVisionModel.for_training(model)
    pol_logits = model(
        input_ids=gate_full_ids,
        attention_mask=gate_attn,
        pixel_values=gate_inputs["pixel_values"],
        image_grid_thw=gate_inputs["image_grid_thw"],
        use_cache=False,
    ).logits
    pol_lp, _ = sequence_token_logprobs(pol_logits, gate_labels)
    gate_loss, _ = grpo_rollout_loss(
        pol_lp, pol_lp.detach(), ref_lp, gate_mask, advantage=1.0, kl_beta=config.kl_beta
    )
    gate_loss.backward()
    lm_grads = [
        p.grad.abs().max().item()
        for n, p in model.named_parameters()
        if p.requires_grad and "lora_B" in n and p.grad is not None
    ]
    vis_grads = [
        n for n, p in model.named_parameters()
        if is_visual_param(n) and p.grad is not None and p.grad.abs().max().item() > 0
    ]
    assert lm_grads and max(lm_grads) > 0, "GRPO grad gate failed: LM LoRA received zero gradients"
    assert not vis_grads, f"GRPO grad gate failed: vision received gradients ({vis_grads[:3]})"
    model.zero_grad(set_to_none=True)
    del gate_inputs, gate_full_ids, gate_labels, gate_attn, ref_logits, pol_logits, gate_loss
    gc.collect()
    torch.cuda.empty_cache()
    print(f"GRPO pre-training gate OK: LM max|g|={max(lm_grads):.2e}, vision grads=0", flush=True)

    metrics_jsonl = out_dir / "grpo_metrics.jsonl"
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    torch.cuda.reset_peak_memory_stats()
    vram_breached = False

    while global_step < eff_max_steps:
        step_t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        active_pages = 0
        step_skipped_noisy = 0
        step_skipped_zero_var = 0
        step_scores: List[RolloutScore] = []
        step_best_cers: List[float] = []
        step_worst_cers: List[float] = []
        step_diags: List[Dict[str, float]] = []

        while active_pages < eff_pages_per_step:
            if stream_cursor >= len(page_stream):
                stream_cursor = 0
            row_idx = page_stream[stream_cursor]
            stream_cursor += 1
            row = train_ds[row_idx]

            prompt_inputs, prompt_len = build_prompt_inputs(processor, row, device)
            max_new = adaptive_max_new_tokens(
                row.get("target_tokens", 0),
                len(row["answer"]),
                cap=128 if smoke_only else config.max_new_tokens_cap,
                floor=64 if smoke_only else 512,
            )

            # 1. Generate G stochastic rollouts with KV cache.
            FastVisionModel.for_inference(model)
            rollout_ids_list: List[torch.Tensor] = []
            rollout_scores: List[RolloutScore] = []
            for _ in range(eff_group_size):
                with torch.no_grad():
                    out_ids = model.generate(
                        **prompt_inputs,
                        max_new_tokens=max_new,
                        do_sample=True,
                        temperature=config.temperature,
                        top_p=config.top_p,
                        repetition_penalty=config.repetition_penalty,
                        eos_token_id=eos_ids,
                        pad_token_id=pad_id,
                        use_cache=True,
                    )
                raw_gen = out_ids[0, prompt_len:].detach()
                trimmed_ids, found_eos = trim_rollout_token_ids(raw_gen, eos_ids, pad_id)
                if trimmed_ids.numel() == 0:
                    trimmed_ids = torch.tensor([eos_ids[0]], dtype=torch.long, device=device)
                hit_limit = (not found_eos) and (raw_gen.numel() >= max_new)
                pred_text = tok.decode(trimmed_ids, skip_special_tokens=True)
                sc = score_rollout(pred_text, row["answer"], hit_token_limit=hit_limit)
                rollout_ids_list.append(trimmed_ids)
                rollout_scores.append(sc)
                del out_ids, raw_gen

            advantages, status = compute_group_advantages(
                rollout_scores,
                max_best_cer=1.5 if smoke_only else config.max_best_rollout_cer,
                min_reward_std=0.0 if smoke_only else config.min_reward_std,
            )
            if advantages is None:
                if status == "noisy_target":
                    step_skipped_noisy += 1
                    total_skipped_noisy += 1
                else:
                    step_skipped_zero_var += 1
                    total_skipped_zero_var += 1
                del prompt_inputs, rollout_ids_list
                gc.collect()
                torch.cuda.empty_cache()
                continue

            # 2. Micro-batched GRPO + frozen-Arm-3 KL backward (1 rollout at a time).
            active_pages += 1
            step_scores.extend(rollout_scores)
            step_best_cers.append(min(s.cer for s in rollout_scores))
            step_worst_cers.append(max(s.cer for s in rollout_scores))
            loss_scale = 1.0 / float(eff_pages_per_step * eff_group_size)

            for r_ids, adv in zip(rollout_ids_list, advantages):
                max_resp = max(1, config.max_seq_length - prompt_len)
                r_ids_clamped = r_ids[:max_resp].unsqueeze(0)
                full_ids = torch.cat([prompt_inputs["input_ids"], r_ids_clamped], dim=1)
                full_attn = torch.ones_like(full_ids)
                labels = full_ids.clone()
                labels[:, :prompt_len] = -100

                # Exact frozen Arm 3 reference logprobs (zero extra model in VRAM).
                model.eval()
                with torch.no_grad(), model.disable_adapter():
                    ref_logits = model(
                        input_ids=full_ids,
                        attention_mask=full_attn,
                        pixel_values=prompt_inputs["pixel_values"],
                        image_grid_thw=prompt_inputs["image_grid_thw"],
                        use_cache=False,
                    ).logits
                    logp_ref, resp_mask = sequence_token_logprobs(ref_logits, labels)
                del ref_logits

                FastVisionModel.for_training(model)
                pol_logits = model(
                    input_ids=full_ids,
                    attention_mask=full_attn,
                    pixel_values=prompt_inputs["pixel_values"],
                    image_grid_thw=prompt_inputs["image_grid_thw"],
                    use_cache=False,
                ).logits
                logp_pol, _ = sequence_token_logprobs(pol_logits, labels)
                r_loss, diag = grpo_rollout_loss(
                    logp_pol,
                    logp_pol.detach(),
                    logp_ref,
                    resp_mask,
                    advantage=adv,
                    kl_beta=config.kl_beta,
                    clip_eps=config.clip_eps,
                )
                (r_loss * loss_scale).backward()
                step_diags.append(diag)
                del pol_logits, logp_pol, logp_ref, resp_mask, full_ids, full_attn, labels, r_loss

            del prompt_inputs, rollout_ids_list
            gc.collect()
            torch.cuda.empty_cache()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, config.max_grad_norm).item())
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1

        step_sec = time.perf_counter() - step_t0
        alloc_gb = torch.cuda.memory_allocated() / 1e9
        peak_alloc_gb = torch.cuda.max_memory_allocated() / 1e9
        peak_reserved_gb = torch.cuda.max_memory_reserved() / 1e9
        if alloc_gb == 0.0 and hasattr(torch.cuda, "mem_get_info"):
            free_b, total_b = torch.cuda.mem_get_info()
            alloc_gb = (total_b - free_b) / 1e9
            peak_alloc_gb = max(peak_alloc_gb, alloc_gb)

        mean_cer = sum(s.cer for s in step_scores) / len(step_scores)
        mean_rew = sum(s.reward for s in step_scores) / len(step_scores)
        rew_std = math.sqrt(sum((s.reward - mean_rew) ** 2 for s in step_scores) / len(step_scores))
        loop_rate = sum(1 for s in step_scores if s.has_loop) / len(step_scores)
        limit_rate = sum(1 for s in step_scores if s.hit_token_limit) / len(step_scores)
        collapse_rate = sum(1 for s in step_scores if s.collapsed) / len(step_scores)
        mean_kl = sum(d["kl"] for d in step_diags) / len(step_diags)
        mean_pg = sum(d["pg_loss"] for d in step_diags) / len(step_diags)
        mean_loss = sum(d["loss"] for d in step_diags) / len(step_diags)
        cur_lr = float(optimizer.param_groups[0]["lr"])

        payload = {
            "grpo/mean_cer": mean_cer,
            "grpo/best_of_g_cer": sum(step_best_cers) / len(step_best_cers),
            "grpo/worst_of_g_cer": sum(step_worst_cers) / len(step_worst_cers),
            "grpo/reward_mean": mean_rew,
            "grpo/reward_std": rew_std,
            "grpo/loop_rate": loop_rate,
            "grpo/token_limit_rate": limit_rate,
            "grpo/collapse_rate": collapse_rate,
            "grpo/kl": mean_kl,
            "grpo/pg_loss": mean_pg,
            "grpo/loss": mean_loss,
            "grpo/grad_norm": grad_norm,
            "grpo/lr": cur_lr,
            "grpo/skipped_noisy_step": float(step_skipped_noisy),
            "grpo/skipped_zero_var_step": float(step_skipped_zero_var),
            "grpo/step_sec": step_sec,
            "grpo/vram_alloc_gb": alloc_gb,
            "grpo/vram_peak_alloc_gb": peak_alloc_gb,
            "grpo/vram_peak_reserved_gb": peak_reserved_gb,
        }
        with metrics_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"unix_time": time.time(), "step": global_step, "metrics": payload}) + "\n")
        wandb.log(payload, step=global_step)
        print(
            f"step {global_step:3d}/{eff_max_steps} | cer={mean_cer:.4f} "
            f"(best={payload['grpo/best_of_g_cer']:.4f}) | rew={mean_rew:.3f} | "
            f"kl={mean_kl:.4f} | loops={loop_rate:.2f} | lr={cur_lr:.2e} | "
            f"{step_sec:.1f}s | vram_peak={peak_alloc_gb:.2f}GB",
            flush=True,
        )

        # VRAM safety guard.
        if alloc_gb > config.vram_cap_gb:
            vram_breached = True
            print(f"VRAM GUARD: allocated {alloc_gb:.2f} GB > cap {config.vram_cap_gb:.2f} GB; saving and stopping", flush=True)

        should_save = (global_step % eff_save_steps == 0) or (global_step >= eff_max_steps) or vram_breached
        if should_save:
            ckpt_state = {
                "global_step": global_step,
                "max_steps": eff_max_steps,
                "stream_cursor": stream_cursor,
                "total_skipped_noisy": total_skipped_noisy,
                "total_skipped_zero_var": total_skipped_zero_var,
                "peak_alloc_gb": round(peak_alloc_gb, 3),
                "peak_reserved_gb": round(peak_reserved_gb, 3),
            }
            save_grpo_checkpoint(
                model,
                processor,
                optimizer,
                scheduler,
                out_dir,
                ckpt_state,
                ckpt_repo=config.ckpt_repo,
                push_to_hub=eff_push,
            )
            gc.collect()
            torch.cuda.empty_cache()

        if vram_breached:
            break

    # Final merged 16-bit export (all 351 Arm 3 vision/merger tensors stay bit-identical).
    merged_revision: Optional[str] = None
    if global_step >= eff_max_steps and not smoke_only:
        gc.collect()
        torch.cuda.empty_cache()
        merged_dir = work_root / f"{config.run_id}_merged_16bit"
        model.save_pretrained_merged(str(merged_dir), processor, save_method="merged_16bit")
        processor.image_processor.save_pretrained(str(merged_dir))
        if eff_push:
            model.push_to_hub_merged(
                config.merged_repo, processor, save_method="merged_16bit", private=True
            )
            merged_revision = HfApi().model_info(config.merged_repo).sha
            print(f"pushed merged GRPO model: {config.merged_repo}@{merged_revision}", flush=True)

    final_state = {
        "recorded_at_unix": time.time(),
        "run_id": config.run_id,
        "smoke_only": smoke_only,
        "completed_step": global_step,
        "max_steps": eff_max_steps,
        "stream_cursor": stream_cursor,
        "total_skipped_noisy": total_skipped_noisy,
        "total_skipped_zero_var": total_skipped_zero_var,
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
        "vram_cap_gb": config.vram_cap_gb,
        "vram_guard_breached": vram_breached,
        "ckpt_repo": config.ckpt_repo,
        "merged_repo": config.merged_repo,
        "merged_revision": merged_revision,
        "output_dir": str(out_dir),
    }
    (out_dir / "ROCM_GRPO_STATE.json").write_text(
        json.dumps(final_state, indent=2) + "\n", encoding="utf-8"
    )
    wandb.summary.update(
        {
            "completed_step": global_step,
            "peak_alloc_gb": final_state["peak_alloc_gb"],
            "merged_revision": merged_revision,
            "vram_guard_breached": vram_breached,
        }
    )
    wandb.finish()
    return final_state


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the Arm 4 ROCm GRPO runner.

    :param argv: Optional CLI argument list.
    :type argv: Optional[List[str]]
    :return: Parsed argparse namespace.
    :rtype: argparse.Namespace
    """
    parser = argparse.ArgumentParser(
        description="Run Arm 4 verifiable -CER GRPO on top of Arm 3 step 1222 (ROCm)."
    )
    parser.add_argument(
        "--work-root",
        type=Path,
        default=Path("~/genizah_work/vision_ablation"),
        help="Working root directory (reuses unpacked full_union datasets from Arm 3).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=150,
        help="Total GRPO optimizer steps (default 150).",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=4,
        help="Rollouts sampled per page (default 4).",
    )
    parser.add_argument(
        "--pages-per-step",
        type=int,
        default=4,
        help="Active pages accumulated per optimizer step (default 4).",
    )
    parser.add_argument(
        "--vram-cap-gb",
        type=float,
        default=29.0,
        help="Safe allocated VRAM ceiling in GB (default 29.0 for headless 32 GB R9700).",
    )
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="Run a 2-step smoke gate (G=2, 1 page/step, no Hub push) before the 150-step pilot.",
    )
    parser.add_argument(
        "--skip-push",
        action="store_true",
        help="Disable Hugging Face checkpoint and merged-model uploads.",
    )
    parser.add_argument(
        "--allow-non-rocm",
        action="store_true",
        help="Allow execution on non-ROCm CUDA GPUs.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entry point for Arm 4 GRPO training.

    :param argv: Optional CLI argument list.
    :type argv: Optional[List[str]]
    """
    args = parse_args(argv)
    config = get_arm4_grpo_config(
        max_steps=args.max_steps,
        group_size=args.group_size,
        pages_per_step=args.pages_per_step,
        vram_cap_gb=args.vram_cap_gb,
    )
    state = run_grpo(
        config,
        work_root=args.work_root,
        smoke_only=args.smoke_only,
        skip_push=args.skip_push,
        allow_non_rocm=args.allow_non_rocm,
    )
    print(json.dumps(state, indent=2), flush=True)


if __name__ == "__main__":
    main()
