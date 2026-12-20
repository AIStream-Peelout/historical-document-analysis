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
import contextlib
import dataclasses
import gc
import json
import math
import os
import re
import statistics
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")

import torch
from huggingface_hub import HfApi, login
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoImageProcessor, get_cosine_schedule_with_warmup

from src.finetuning.qwen_hebrew.rocm.grpo.config import (
    GrpoConfig,
    get_grpo_preset,
)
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
from src.finetuning.qwen_hebrew.rocm.vision_ablation.param_groups import (
    is_merger_param,
    is_no_decay_param,
    is_visual_param,
)
from src.finetuning.qwen_hebrew.rocm.vision_ablation.trainer import (
    cast_full_weights_to_float32,
    full_weight_dtype_problems,
    iter_full_weight_modules,
    sync_full_weights_to_merged,
)
from src.finetuning.qwen_hebrew.rocm.vision_ablation.union_dataset import (
    prepare_full_union_dataset,
)

_VIT_BLOCK_RE = re.compile(r"\.visual\.blocks\.(\d+)\.")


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


def grpo_autocast(device: torch.device) -> Any:
    """Return BF16 CUDA/HIP autocast on GPU or a no-op context on CPU.

    Ensures float32 ``modules_to_save`` weights (Arm 4c merger + top ViT blocks) compute
    cleanly in BF16 alongside frozen BF16 layers during generation, reference, and training.

    :param device: Active model device.
    :type device: torch.device
    :return: Context manager.
    :rtype: Any
    """
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _vit_block_index(name: str) -> Optional[int]:
    """Extract the integer ViT block index from a module or parameter name, if present.

    :param name: Qualified module or parameter name.
    :type name: str
    :return: Block index or ``None`` if not under ``visual.blocks.<idx>``.
    :rtype: Optional[int]
    """
    m = _VIT_BLOCK_RE.search(f".{name}.")
    return int(m.group(1)) if m is not None else None


def collect_visual_modules_to_save(
    model: torch.nn.Module,
    *,
    unfreeze_merger: bool,
    unfreeze_top_vit_blocks: int,
) -> Tuple[List[str], int]:
    """Collect sorted leaf module paths under ``visual.`` to unfreeze via PEFT ``modules_to_save``.

    :param model: Unwrapped Qwen3-VL base model.
    :type model: torch.nn.Module
    :param unfreeze_merger: Include all visual merger and deepstack merger leaf modules.
    :type unfreeze_merger: bool
    :param unfreeze_top_vit_blocks: Number of highest-index ViT blocks to include (0 = none).
    :type unfreeze_top_vit_blocks: int
    :return: Tuple ``(sorted_leaf_module_names, min_unfrozen_block_idx)`` where
        ``min_unfrozen_block_idx`` is ``-1`` when ``unfreeze_top_vit_blocks == 0``.
    :rtype: Tuple[List[str], int]
    :raises ValueError: If requested visual/merger modules cannot be found or block count exceeds model depth.
    """
    if not unfreeze_merger and unfreeze_top_vit_blocks <= 0:
        return [], -1

    block_indices: set[int] = set()
    leaf_candidates: List[Tuple[str, Optional[int], bool]] = []
    for mod_name, mod in model.named_modules():
        if not is_visual_param(f"{mod_name}.weight"):
            continue
        if any(True for _ in mod.children()):
            continue
        if not any(True for _ in mod.parameters(recurse=False)):
            continue
        idx = mod_name.find("visual.")
        if idx < 0:
            continue
        rel = mod_name[idx:]
        blk = _vit_block_index(rel)
        if blk is not None:
            block_indices.add(blk)
        leaf_candidates.append((rel, blk, is_merger_param(f"{rel}.weight")))

    min_unfrozen_block = -1
    if unfreeze_top_vit_blocks > 0:
        if not block_indices:
            raise ValueError("No visual.blocks.<idx> leaf modules found on model")
        max_blk = max(block_indices)
        min_unfrozen_block = max_blk + 1 - unfreeze_top_vit_blocks
        if min_unfrozen_block < min(block_indices):
            raise ValueError(
                f"Requested top {unfreeze_top_vit_blocks} ViT blocks exceeds available blocks {sorted(block_indices)}"
            )

    selected: List[str] = []
    for rel, blk, is_mrg in leaf_candidates:
        if unfreeze_merger and is_mrg:
            selected.append(rel)
        elif unfreeze_top_vit_blocks > 0 and blk is not None and blk >= min_unfrozen_block:
            selected.append(rel)

    unique_sorted = sorted(set(selected))
    if not unique_sorted:
        raise ValueError("collect_visual_modules_to_save matched zero leaf modules")
    return unique_sorted, min_unfrozen_block


def verify_grpo_trainable_gate(
    model: torch.nn.Module,
    config: GrpoConfig,
    *,
    min_unfrozen_block: int = -1,
) -> Dict[str, int]:
    """Assert trainable parameter sets match ``config`` exactly (LM-only or Arm 4c multimodal).

    :param model: PEFT-wrapped GRPO policy model.
    :type model: torch.nn.Module
    :param config: Active GRPO configuration.
    :type config: GrpoConfig
    :param min_unfrozen_block: Lowest ViT block index allowed to be trainable (``-1`` if none).
    :type min_unfrozen_block: int
    :return: Dictionary of trainable tensor and parameter counts per family.
    :rtype: Dict[str, int]
    :raises AssertionError: If any forbidden tensor is trainable or expected family is missing.
    """
    if not config.has_visual_unfreeze():
        return verify_lm_only_lora_gate(model)

    lm_lora_a: List[str] = []
    lm_non_lora: List[str] = []
    merger_trainable: List[str] = []
    vit_top_trainable: List[str] = []
    vit_forbidden: List[str] = []
    lm_params = 0
    merger_params = 0
    vit_params = 0

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if not is_visual_param(name):
            if "lora_" not in name:
                lm_non_lora.append(name)
            else:
                lm_params += p.numel()
                if "lora_A" in name:
                    lm_lora_a.append(name)
            continue

        if is_merger_param(name):
            if config.unfreeze_merger:
                merger_trainable.append(name)
                merger_params += p.numel()
            else:
                vit_forbidden.append(name)
            continue

        blk = _vit_block_index(name)
        if config.unfreeze_top_vit_blocks > 0 and blk is not None and blk >= min_unfrozen_block:
            vit_top_trainable.append(name)
            vit_params += p.numel()
        else:
            vit_forbidden.append(name)

    assert not lm_non_lora, f"GRPO gate failed: unexpected non-LoRA LM params ({lm_non_lora[:5]})"
    assert not vit_forbidden, f"GRPO gate failed: frozen visual params are trainable ({vit_forbidden[:5]})"
    assert len(lm_lora_a) > 0, "GRPO gate failed: zero trainable LM LoRA tensors"
    if config.unfreeze_merger:
        assert len(merger_trainable) > 0, "GRPO gate failed: zero trainable merger tensors"
    if config.unfreeze_top_vit_blocks > 0:
        assert len(vit_top_trainable) > 0, "GRPO gate failed: zero trainable top-ViT tensors"

    return {
        "lm_lora_pairs": len(lm_lora_a),
        "lm_trainable_params": lm_params,
        "merger_trainable_tensors": len(merger_trainable),
        "merger_trainable_params": merger_params,
        "vision_top_trainable_tensors": len(vit_top_trainable),
        "vision_top_trainable_params": vit_params,
        "trainable_params": lm_params + merger_params + vit_params,
    }


def build_grpo_param_groups(
    model: torch.nn.Module,
    config: GrpoConfig,
    *,
    min_unfrozen_block: int = -1,
) -> List[Dict[str, Any]]:
    """Build deterministic differential-LR optimizer parameter groups for GRPO.

    Group 0 is always ``lm_lora`` (at ``config.learning_rate``); unfrozen merger modules
    receive ``config.merger_lr`` and unfrozen top ViT blocks receive ``config.vision_lr``,
    with weight decay disabled on biases and norms.

    :param model: PEFT-wrapped GRPO policy model.
    :type model: torch.nn.Module
    :param config: Active GRPO configuration.
    :type config: GrpoConfig
    :param min_unfrozen_block: Lowest unfrozen ViT block index (``-1`` if none).
    :type min_unfrozen_block: int
    :return: Ordered list of PyTorch optimizer parameter group dictionaries.
    :rtype: List[Dict[str, Any]]
    :raises ValueError: If any trainable parameter cannot be mapped cleanly.
    """
    lr_by_bucket = {
        "lm_lora": float(config.learning_rate),
        "merger_full": float(config.merger_lr),
        "vision_top": float(config.vision_lr),
    }
    ordered_keys = [
        ("lm_lora", True),
        ("lm_lora", False),
        ("merger_full", True),
        ("merger_full", False),
        ("vision_top", True),
        ("vision_top", False),
    ]
    buckets: "OrderedDict[Tuple[str, bool], List[torch.nn.Parameter]]" = OrderedDict(
        (k, []) for k in ordered_keys
    )
    seen_ids: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        if not is_visual_param(name):
            if "lora_" not in name:
                raise ValueError(f"Unexpected trainable non-LoRA LM parameter: {name}")
            bucket = "lm_lora"
        elif is_merger_param(name):
            if not config.unfreeze_merger:
                raise ValueError(f"Unexpected trainable merger parameter: {name}")
            bucket = "merger_full"
        else:
            blk = _vit_block_index(name)
            if config.unfreeze_top_vit_blocks <= 0 or blk is None or blk < min_unfrozen_block:
                raise ValueError(f"Unexpected trainable visual parameter: {name}")
            bucket = "vision_top"
        use_decay = not is_no_decay_param(name)
        buckets[(bucket, use_decay)].append(p)

    groups: List[Dict[str, Any]] = []
    for (bucket, use_decay), params in buckets.items():
        if not params:
            continue
        groups.append(
            {
                "params": params,
                "lr": lr_by_bucket[bucket],
                "weight_decay": float(config.weight_decay if use_decay else 0.0),
                "lr_bucket": bucket,
                "group_name": f"{bucket}_{'decay' if use_decay else 'no_decay'}",
            }
        )
    if not groups or groups[0]["lr_bucket"] != "lm_lora":
        raise ValueError("Expected optimizer group 0 to be lm_lora")
    return groups


def full_weight_rel_deltas(model: torch.nn.Module) -> Dict[str, float]:
    """Compute live median relative Frobenius delta vs. frozen Arm 3 for unfrozen visual modules.

    :param model: PEFT-wrapped GRPO policy model.
    :type model: torch.nn.Module
    :return: Dictionary with ``merger_rel_delta`` and ``vision_top_rel_delta``.
    :rtype: Dict[str, float]
    """
    merger_deltas: List[float] = []
    vit_deltas: List[float] = []
    with torch.no_grad():
        for mod_name, trained, orig in iter_full_weight_modules(model):
            t_w = getattr(trained, "weight", None)
            o_w = getattr(orig, "weight", None)
            if t_w is None or o_w is None:
                continue
            tf = t_w.detach().float()
            of = o_w.detach().float()
            rel = float((tf - of).norm().item() / max(float(of.norm().item()), 1e-12))
            if is_merger_param(f"{mod_name}.weight"):
                merger_deltas.append(rel)
            else:
                vit_deltas.append(rel)
    return {
        "merger_rel_delta": float(statistics.median(merger_deltas)) if merger_deltas else 0.0,
        "vision_top_rel_delta": float(statistics.median(vit_deltas)) if vit_deltas else 0.0,
    }


def lora_b_median_norm(model: torch.nn.Module) -> float:
    """Compute the median Frobenius norm of trainable ``lora_B`` tensors for live dosing telemetry.

    :param model: PEFT-wrapped GRPO policy model.
    :type model: torch.nn.Module
    :return: Median Frobenius norm across all trainable ``lora_B`` parameters (0.0 if none).
    :rtype: float
    """
    norms = [
        float(p.detach().float().norm().item())
        for name, p in model.named_parameters()
        if p.requires_grad and "lora_B" in name
    ]
    return float(statistics.median(norms)) if norms else 0.0


def generate_group_rollouts(
    model: Any,
    tok: Any,
    prompt_inputs: Dict[str, Any],
    prompt_len: int,
    answer: str,
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    eos_ids: Sequence[int],
    pad_id: Optional[int],
    device: torch.device,
    batch_generate: bool = True,
) -> Tuple[List[torch.Tensor], List[RolloutScore], int, float]:
    """Generate ``group_size`` stochastic rollouts for one page, batching when VRAM allows.

    When ``batch_generate`` is ``True``, attempts ``num_return_sequences=group_size`` so the
    vision encoder and decoding run in parallel. On ``torch.cuda.OutOfMemoryError``, halves
    the generation chunk size cleanly down to sequential ``1`` so large pages never crash.

    :param model: Vision-language policy model already switched to inference mode.
    :param tok: Tokenizer used to decode generated token IDs.
    :param prompt_inputs: Single-page tokenized inputs on ``device``.
    :type prompt_inputs: Dict[str, Any]
    :param prompt_len: Number of prompt tokens preceding generated output.
    :type prompt_len: int
    :param answer: Ground-truth page transcription for exact ``-CER`` scoring.
    :type answer: str
    :param group_size: Total number of rollouts to generate.
    :type group_size: int
    :param max_new_tokens: Per-rollout token generation ceiling.
    :type max_new_tokens: int
    :param temperature: Sampling temperature.
    :type temperature: float
    :param top_p: Nucleus sampling probability threshold.
    :type top_p: float
    :param repetition_penalty: Mild repetition penalty during rollout generation.
    :type repetition_penalty: float
    :param eos_ids: Valid end-of-sequence token IDs.
    :type eos_ids: Sequence[int]
    :param pad_id: Optional pad token ID.
    :type pad_id: Optional[int]
    :param device: Target accelerator device.
    :type device: torch.device
    :param batch_generate: Enable batched ``num_return_sequences`` generation.
    :type batch_generate: bool
    :return: Tuple ``(rollout_ids_list, rollout_scores, total_generated_tokens, gen_seconds)``.
    :rtype: Tuple[List[torch.Tensor], List[RolloutScore], int, float]
    """
    t0 = time.perf_counter()
    rollout_ids_list: List[torch.Tensor] = []
    rollout_scores: List[RolloutScore] = []
    total_gen_tokens = 0

    chunk_size = group_size if (batch_generate and group_size > 1) else 1
    remaining = group_size
    while remaining > 0:
        cur = min(chunk_size, remaining)
        try:
            with torch.inference_mode(), grpo_autocast(device):
                out_ids = model.generate(
                    **prompt_inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    num_return_sequences=cur,
                    eos_token_id=list(eos_ids),
                    pad_token_id=pad_id,
                    use_cache=True,
                )
        except torch.cuda.OutOfMemoryError:
            if cur == 1:
                raise
            chunk_size = max(1, cur // 2)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(
                f"GRPO generate OOM at batch={cur}; falling back to chunk_size={chunk_size}",
                flush=True,
            )
            continue

        for seq_idx in range(out_ids.shape[0]):
            raw_gen = out_ids[seq_idx, prompt_len:].detach().clone()
            trimmed_ids, found_eos = trim_rollout_token_ids(raw_gen, eos_ids, pad_id)
            if trimmed_ids.numel() == 0:
                trimmed_ids = torch.tensor([eos_ids[0]], dtype=torch.long, device=device)
            hit_limit = (not found_eos) and (raw_gen.numel() >= max_new_tokens)
            total_gen_tokens += int(trimmed_ids.numel())
            pred_text = tok.decode(trimmed_ids, skip_special_tokens=True)
            sc = score_rollout(pred_text, answer, hit_token_limit=hit_limit)
            rollout_ids_list.append(trimmed_ids)
            rollout_scores.append(sc)
            del raw_gen
        del out_ids
        remaining -= cur

    return rollout_ids_list, rollout_scores, total_gen_tokens, time.perf_counter() - t0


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
    """Load merged Arm 3 step 1222, attach GRPO adapters (and optional Arm 4c visual modules), and build AdamW-8bit.

    :param config: Frozen GRPO configuration.
    :type config: GrpoConfig
    :return: Tuple ``(model, processor, optimizer, scheduler, setup_info)``.
    :rtype: Tuple[Any, Any, torch.optim.Optimizer, Any, Dict[str, Any]]
    """
    import bitsandbytes as bnb
    from unsloth import FastVisionModel
    from unsloth_zoo.peft_utils import get_peft_regex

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

    vis_modules: List[str] = []
    min_unfrozen_block = -1
    fp32_full_tensors = 0

    if config.has_visual_unfreeze():
        vis_modules, min_unfrozen_block = collect_visual_modules_to_save(
            model,
            unfreeze_merger=config.unfreeze_merger,
            unfreeze_top_vit_blocks=config.unfreeze_top_vit_blocks,
        )
        # Verify selected visual modules are unquantized floating tensors before wrapping.
        vis_set = set(vis_modules)
        for mod_name, mod in model.named_modules():
            idx = mod_name.find("visual.")
            if idx >= 0 and mod_name[idx:] in vis_set:
                w = getattr(mod, "weight", None)
                if w is not None:
                    assert w.is_floating_point(), f"Visual module {mod_name} is quantized ({w.dtype})"

        lm_regex = get_peft_regex(
            model,
            finetune_vision_layers=False,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
        )
        model = FastVisionModel.get_peft_model(
            model,
            target_modules=lm_regex,
            modules_to_save=vis_modules,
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
        # Verify exact step-0 identity on every modules_to_save wrapper vs. frozen Arm 3.
        for mod_name, trained, orig in iter_full_weight_modules(model):
            tw, ow = getattr(trained, "weight", None), getattr(orig, "weight", None)
            if tw is not None and ow is not None:
                assert torch.allclose(tw.detach().float(), ow.detach().float()), (
                    f"modules_to_save clone {mod_name} drifted from step-0 Arm 3 identity"
                )
        # Train full-weight copies in float32 (bf16 rounds 3e-6 / 5e-6 updates to zero).
        fp32_full_tensors = cast_full_weights_to_float32(model)

        # Ensure vision hidden states carry requires_grad under gradient checkpointing.
        def _vision_embeds_require_grad(module: Any, inputs: Any, output: Any) -> Any:
            if torch.is_grad_enabled() and isinstance(output, torch.Tensor) and not output.requires_grad:
                output.requires_grad_(True)
            return output

        patch_embed = next(
            mod for name, mod in model.named_modules() if name.endswith("visual.patch_embed")
        )
        patch_embed.register_forward_hook(_vision_embeds_require_grad)
    else:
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

    gate_info = verify_grpo_trainable_gate(model, config, min_unfrozen_block=min_unfrozen_block)
    param_groups = build_grpo_param_groups(model, config, min_unfrozen_block=min_unfrozen_block)

    optimizer = bnb.optim.AdamW8bit(param_groups, lr=config.learning_rate)
    total_opt_steps = config.max_steps * config.ppo_epochs
    warmup_steps = max(1, int(math.ceil(total_opt_steps * config.warmup_ratio)))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_opt_steps,
    )
    setup_info = {
        "resolved_base_revision": resolved_rev,
        "warmup_steps": warmup_steps,
        "total_optimizer_steps": total_opt_steps,
        "lora_r": config.lora_r,
        "lora_alpha": config.lora_alpha,
        "ppo_epochs": config.ppo_epochs,
        "modules_to_save_count": len(vis_modules),
        "min_unfrozen_vit_block": min_unfrozen_block,
        "fp32_full_weight_tensors": fp32_full_tensors,
        **gate_info,
    }
    print(
        f"GRPO model ready: base={config.base_repo}@{config.base_revision[:8]} "
        f"trainable={gate_info['trainable_params'] / 1e6:.2f}M "
        f"(r={config.lora_r}, alpha={config.lora_alpha}, lm_lr={config.learning_rate:.1e}, "
        f"merger_lr={config.merger_lr:.1e}, vision_lr={config.vision_lr:.1e}, "
        f"modules_to_save={len(vis_modules)}, min_vit_blk={min_unfrozen_block}, "
        f"kl_beta={config.kl_beta}, ppo_epochs={config.ppo_epochs}, opt_steps={total_opt_steps})",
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
    eff_ppo_epochs = min(2, config.ppo_epochs) if smoke_only else config.ppo_epochs
    eff_save_steps = 2 if smoke_only else config.save_steps
    eff_push = not (skip_push or smoke_only)

    work_root = work_root.expanduser().resolve()
    out_dir = work_root / (f"smoke_{config.output_dir}" if smoke_only else config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(
        f"=== Starting {config.run_id} (smoke={smoke_only}, steps={eff_max_steps}, "
        f"G={eff_group_size}, pages/step={eff_pages_per_step}, ppo_epochs={eff_ppo_epochs}, "
        f"lr={config.learning_rate:.1e}, kl_beta={config.kl_beta}, alpha={config.lora_alpha}) ===\n"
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

    eff_cfg = dataclasses.replace(
        config,
        max_steps=eff_max_steps,
        group_size=eff_group_size,
        pages_per_step=eff_pages_per_step,
        ppo_epochs=eff_ppo_epochs,
    )
    model, processor, optimizer, scheduler, setup_info = build_grpo_model_and_optimizer(eff_cfg)
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    eos_ids, pad_id = _resolve_eos_ids(processor)
    device = next(model.parameters()).device

    # Resume cleanly if a local checkpoint exists.
    global_step = 0
    optimizer_step = 0
    stream_cursor = 0
    total_skipped_noisy = 0
    total_skipped_zero_var = 0
    resume_hit = find_latest_local_grpo_checkpoint(out_dir)
    if resume_hit is not None:
        ckpt_dir, saved_step = resume_hit
        sd = load_file(str(ckpt_dir / "adapter_model.safetensors"))
        set_peft_model_state_dict(model, sd)
        if config.has_visual_unfreeze():
            cast_full_weights_to_float32(model)
            dtype_probs = full_weight_dtype_problems(model)
            assert not dtype_probs, f"Resumed full-weight dtype check failed: {dtype_probs[:4]}"
        optimizer.load_state_dict(torch.load(ckpt_dir / "optimizer.pt", map_location="cpu"))
        scheduler.load_state_dict(torch.load(ckpt_dir / "scheduler.pt", map_location="cpu"))
        saved_state = json.loads((ckpt_dir / "grpo_state.json").read_text(encoding="utf-8"))
        global_step = int(saved_state["global_step"])
        optimizer_step = int(saved_state.get("optimizer_step", global_step * eff_ppo_epochs))
        stream_cursor = int(saved_state["stream_cursor"])
        total_skipped_noisy = int(saved_state.get("total_skipped_noisy", 0))
        total_skipped_zero_var = int(saved_state.get("total_skipped_zero_var", 0))
        print(
            f"resumed GRPO from {ckpt_dir} at step {global_step} "
            f"(opt_step {optimizer_step}), cursor {stream_cursor}",
            flush=True,
        )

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
            "ppo_epochs": eff_ppo_epochs,
            "total_optimizer_steps": eff_max_steps * eff_ppo_epochs,
            "group_size": eff_group_size,
            "pages_per_step": eff_pages_per_step,
            "lora_r": config.lora_r,
            "lora_alpha": config.lora_alpha,
            "learning_rate": config.learning_rate,
            "merger_lr": config.merger_lr,
            "vision_lr": config.vision_lr,
            "unfreeze_merger": config.unfreeze_merger,
            "unfreeze_top_vit_blocks": config.unfreeze_top_vit_blocks,
            "min_reward_std": config.min_reward_std,
            "warmup_ratio": config.warmup_ratio,
            "kl_beta": config.kl_beta,
            "clip_eps": config.clip_eps,
            "batch_generate_group": config.batch_generate_group,
            "max_kl_guard": config.max_kl_guard,
            "kl_guard_patience": config.kl_guard_patience,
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

    # Pre-training reference-policy + gradient flow gate on page 0.
    min_unfrozen_block = int(setup_info.get("min_unfrozen_vit_block", -1))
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
    with torch.no_grad(), model.disable_adapter(), grpo_autocast(device):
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
    with grpo_autocast(device):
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
    merger_grads = [
        p.grad.abs().max().item()
        for n, p in model.named_parameters()
        if p.requires_grad and is_merger_param(n) and p.grad is not None
    ]
    vit_top_grads = [
        p.grad.abs().max().item()
        for n, p in model.named_parameters()
        if p.requires_grad and is_visual_param(n) and not is_merger_param(n) and p.grad is not None
    ]
    frozen_vis_grads = [
        n for n, p in model.named_parameters()
        if is_visual_param(n) and not p.requires_grad and p.grad is not None and p.grad.abs().max().item() > 0
    ]
    assert lm_grads and max(lm_grads) > 0, "GRPO grad gate failed: LM LoRA received zero gradients"
    assert not frozen_vis_grads, f"GRPO grad gate failed: frozen vision received grads ({frozen_vis_grads[:3]})"
    if config.unfreeze_merger:
        assert merger_grads and max(merger_grads) > 0, "GRPO grad gate failed: unfrozen merger received zero gradients"
    if config.unfreeze_top_vit_blocks > 0:
        assert vit_top_grads and max(vit_top_grads) > 0, "GRPO grad gate failed: unfrozen top ViT received zero gradients"
    if not config.has_visual_unfreeze():
        assert not merger_grads and not vit_top_grads, "GRPO grad gate failed: unexpected visual gradients"
    model.zero_grad(set_to_none=True)
    del gate_inputs, gate_full_ids, gate_labels, gate_attn, ref_logits, pol_logits, gate_loss
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"GRPO pre-training gate OK: LM max|g|={max(lm_grads):.2e}, "
        f"merger max|g|={(max(merger_grads) if merger_grads else 0.0):.2e}, "
        f"top_vit max|g|={(max(vit_top_grads) if vit_top_grads else 0.0):.2e}, frozen_vis grads=0",
        flush=True,
    )

    metrics_jsonl = out_dir / "grpo_metrics.jsonl"
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    torch.cuda.reset_peak_memory_stats()
    vram_breached = False
    kl_breached = False
    consecutive_high_kl = 0

    while global_step < eff_max_steps:
        step_t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        active_pages = 0
        step_skipped_noisy = 0
        step_skipped_zero_var = 0
        step_gen_tokens = 0
        step_gen_sec = 0.0
        step_scores: List[RolloutScore] = []
        step_best_cers: List[float] = []
        step_worst_cers: List[float] = []
        epoch0_diags: List[Dict[str, float]] = []
        final_epoch_diags: List[Dict[str, float]] = []
        # CPU cache for PPO epochs 1..ppo_epochs-1 (zero extra GPU VRAM).
        step_cpu_cache: List[Dict[str, Any]] = []
        loss_scale = 1.0 / float(eff_pages_per_step * eff_group_size)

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

            # 1. Generate G stochastic rollouts with KV cache (batched when VRAM allows).
            FastVisionModel.for_inference(model)
            rollout_ids_list, rollout_scores, page_gen_toks, page_gen_sec = generate_group_rollouts(
                model,
                tok,
                prompt_inputs,
                prompt_len,
                row["answer"],
                group_size=eff_group_size,
                max_new_tokens=max_new,
                temperature=config.temperature,
                top_p=config.top_p,
                repetition_penalty=config.repetition_penalty,
                eos_ids=eos_ids,
                pad_id=pad_id,
                device=device,
                batch_generate=config.batch_generate_group,
            )
            step_gen_tokens += page_gen_toks
            step_gen_sec += page_gen_sec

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

            # 2. Epoch 0: micro-batched GRPO + exact frozen-Arm-3 KL backward (1 rollout at a time).
            active_pages += 1
            step_scores.extend(rollout_scores)
            step_best_cers.append(min(s.cer for s in rollout_scores))
            step_worst_cers.append(max(s.cer for s in rollout_scores))
            cached_rollouts: List[Dict[str, Any]] = []

            for r_ids, adv in zip(rollout_ids_list, advantages):
                max_resp = max(1, config.max_seq_length - prompt_len)
                r_ids_clamped = r_ids[:max_resp].unsqueeze(0)
                full_ids = torch.cat([prompt_inputs["input_ids"], r_ids_clamped], dim=1)
                full_attn = torch.ones_like(full_ids)
                labels = full_ids.clone()
                labels[:, :prompt_len] = -100

                # Exact frozen Arm 3 reference logprobs (zero extra model in VRAM).
                model.eval()
                with torch.no_grad(), model.disable_adapter(), grpo_autocast(device):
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
                with grpo_autocast(device):
                    pol_logits = model(
                        input_ids=full_ids,
                        attention_mask=full_attn,
                        pixel_values=prompt_inputs["pixel_values"],
                        image_grid_thw=prompt_inputs["image_grid_thw"],
                        use_cache=False,
                    ).logits
                    logp_pol, _ = sequence_token_logprobs(pol_logits, labels)
                    logp_old = logp_pol.detach()
                    r_loss, diag = grpo_rollout_loss(
                        logp_pol,
                        logp_old,
                        logp_ref,
                        resp_mask,
                        advantage=adv,
                        kl_beta=config.kl_beta,
                        clip_eps=config.clip_eps,
                    )
                (r_loss * loss_scale).backward()
                epoch0_diags.append(diag)

                if eff_ppo_epochs > 1:
                    cached_rollouts.append(
                        {
                            "r_ids": r_ids_clamped.detach().cpu(),
                            "adv": float(adv),
                            "logp_old": logp_old.cpu(),
                            "logp_ref": logp_ref.detach().cpu(),
                            "resp_mask": resp_mask.detach().cpu(),
                        }
                    )
                del pol_logits, logp_pol, logp_old, logp_ref, resp_mask, full_ids, full_attn, labels, r_loss

            if eff_ppo_epochs > 1:
                step_cpu_cache.append(
                    {
                        "prompt_len": prompt_len,
                        "input_ids": prompt_inputs["input_ids"].detach().cpu(),
                        "pixel_values": prompt_inputs["pixel_values"].detach().cpu(),
                        "image_grid_thw": prompt_inputs["image_grid_thw"].detach().cpu(),
                        "rollouts": cached_rollouts,
                    }
                )
            del prompt_inputs, rollout_ids_list
            gc.collect()
            torch.cuda.empty_cache()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, config.max_grad_norm).item())
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_step += 1
        final_epoch_diags = epoch0_diags

        # 3. Additional PPO epochs reusing cached CPU rollouts + exact logp_old / logp_ref.
        for _ppo_ep in range(1, eff_ppo_epochs):
            cur_epoch_diags: List[Dict[str, float]] = []
            FastVisionModel.for_training(model)
            for page_rec in step_cpu_cache:
                p_len = int(page_rec["prompt_len"])
                p_ids = page_rec["input_ids"].to(device)
                p_pix = page_rec["pixel_values"].to(device)
                p_grid = page_rec["image_grid_thw"].to(device)
                for r_rec in page_rec["rollouts"]:
                    r_ids_dev = r_rec["r_ids"].to(device)
                    full_ids = torch.cat([p_ids, r_ids_dev], dim=1)
                    full_attn = torch.ones_like(full_ids)
                    labels = full_ids.clone()
                    labels[:, :p_len] = -100
                    with grpo_autocast(device):
                        pol_logits = model(
                            input_ids=full_ids,
                            attention_mask=full_attn,
                            pixel_values=p_pix,
                            image_grid_thw=p_grid,
                            use_cache=False,
                        ).logits
                        logp_pol, _ = sequence_token_logprobs(pol_logits, labels)
                        r_loss, diag = grpo_rollout_loss(
                            logp_pol,
                            r_rec["logp_old"].to(device),
                            r_rec["logp_ref"].to(device),
                            r_rec["resp_mask"].to(device),
                            advantage=r_rec["adv"],
                            kl_beta=config.kl_beta,
                            clip_eps=config.clip_eps,
                        )
                    (r_loss * loss_scale).backward()
                    cur_epoch_diags.append(diag)
                    del pol_logits, logp_pol, full_ids, full_attn, labels, r_ids_dev, r_loss
                del p_ids, p_pix, p_grid
                torch.cuda.empty_cache()

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, config.max_grad_norm).item())
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_step += 1
            final_epoch_diags = cur_epoch_diags

        step_cpu_cache.clear()
        gc.collect()
        torch.cuda.empty_cache()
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
        epoch0_kl = sum(d["kl"] for d in epoch0_diags) / len(epoch0_diags)
        mean_kl = sum(d["kl"] for d in final_epoch_diags) / len(final_epoch_diags)
        mean_pg = sum(d["pg_loss"] for d in final_epoch_diags) / len(final_epoch_diags)
        mean_loss = sum(d["loss"] for d in final_epoch_diags) / len(final_epoch_diags)
        mean_clip_frac = sum(d["clip_frac"] for d in final_epoch_diags) / len(final_epoch_diags)
        mean_ratio = sum(d["mean_ratio"] for d in final_epoch_diags) / len(final_epoch_diags)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        bucket_lrs = {g["lr_bucket"]: float(g["lr"]) for g in optimizer.param_groups if "lr_bucket" in g}
        lora_b_norm = lora_b_median_norm(model)
        vis_deltas = full_weight_rel_deltas(model)
        tokens_per_sec = float(step_gen_tokens) / max(step_gen_sec, 1e-6)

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
            "grpo/epoch0_kl": epoch0_kl,
            "grpo/pg_loss": mean_pg,
            "grpo/loss": mean_loss,
            "grpo/clip_frac": mean_clip_frac,
            "grpo/mean_ratio": mean_ratio,
            "grpo/lora_b_median_norm": lora_b_norm,
            "grpo/merger_rel_delta": vis_deltas["merger_rel_delta"],
            "grpo/vision_top_rel_delta": vis_deltas["vision_top_rel_delta"],
            "grpo/grad_norm": grad_norm,
            "grpo/lr": cur_lr,
            "grpo/lr_merger": bucket_lrs.get("merger_full", 0.0),
            "grpo/lr_vision": bucket_lrs.get("vision_top", 0.0),
            "grpo/optimizer_step": float(optimizer_step),
            "grpo/generated_tokens": float(step_gen_tokens),
            "grpo/tokens_per_sec": tokens_per_sec,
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
            f"step {global_step:3d}/{eff_max_steps} (opt {optimizer_step}) | cer={mean_cer:.4f} "
            f"(best={payload['grpo/best_of_g_cer']:.4f}) | rew={mean_rew:.3f} | "
            f"kl={mean_kl:.4f} | clip={mean_clip_frac:.2f} | loraB={lora_b_norm:.3f} | "
            f"mrgΔ={vis_deltas['merger_rel_delta']:.4f} | vitΔ={vis_deltas['vision_top_rel_delta']:.4f} | "
            f"loops={loop_rate:.2f} | lr={cur_lr:.2e} | {tokens_per_sec:.1f} tok/s | "
            f"{step_sec:.1f}s | vram_peak={peak_alloc_gb:.2f}GB",
            flush=True,
        )

        # VRAM and KL safety guards.
        if alloc_gb > config.vram_cap_gb:
            vram_breached = True
            print(f"VRAM GUARD: allocated {alloc_gb:.2f} GB > cap {config.vram_cap_gb:.2f} GB; saving and stopping", flush=True)

        if mean_kl > config.max_kl_guard:
            consecutive_high_kl += 1
            if consecutive_high_kl >= config.kl_guard_patience:
                kl_breached = True
                print(
                    f"KL GUARD: mean_kl={mean_kl:.4f} > {config.max_kl_guard:.4f} for "
                    f"{consecutive_high_kl} consecutive steps; saving and stopping",
                    flush=True,
                )
        else:
            consecutive_high_kl = 0

        should_save = (
            (global_step % eff_save_steps == 0)
            or (global_step >= eff_max_steps)
            or vram_breached
            or kl_breached
        )
        if should_save:
            ckpt_state = {
                "global_step": global_step,
                "optimizer_step": optimizer_step,
                "max_steps": eff_max_steps,
                "ppo_epochs": eff_ppo_epochs,
                "stream_cursor": stream_cursor,
                "total_skipped_noisy": total_skipped_noisy,
                "total_skipped_zero_var": total_skipped_zero_var,
                "lora_b_median_norm": round(lora_b_norm, 6),
                "mean_kl": round(mean_kl, 6),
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

        if vram_breached or kl_breached:
            break

    # Final merged 16-bit export (syncing trained modules_to_save weights + biases when unfrozen).
    merged_revision: Optional[str] = None
    if global_step >= eff_max_steps and not smoke_only:
        gc.collect()
        torch.cuda.empty_cache()
        merged_dir = work_root / f"{config.run_id}_merged_16bit"
        model.save_pretrained_merged(str(merged_dir), processor, save_method="merged_16bit")
        processor.image_processor.save_pretrained(str(merged_dir))
        if config.has_visual_unfreeze():
            sync_counts = sync_full_weights_to_merged(model, merged_dir)
            print(f"merged export synced (modules_to_save): {sync_counts}", flush=True)
        if eff_push:
            api = HfApi()
            api.create_repo(config.merged_repo, repo_type="model", private=True, exist_ok=True)
            assert api.model_info(config.merged_repo).private, (
                f"Refusing to upload: {config.merged_repo} is public"
            )
            # Upload the verified local folder directly so trained modules_to_save biases are preserved.
            api.upload_folder(
                repo_id=config.merged_repo,
                repo_type="model",
                folder_path=str(merged_dir),
                commit_message=f"Merged 16-bit {config.run_id} step {global_step}",
            )
            merged_revision = api.model_info(config.merged_repo).sha
            print(f"pushed merged GRPO model: {config.merged_repo}@{merged_revision}", flush=True)

    final_state = {
        "recorded_at_unix": time.time(),
        "run_id": config.run_id,
        "smoke_only": smoke_only,
        "completed_step": global_step,
        "optimizer_step": optimizer_step,
        "max_steps": eff_max_steps,
        "ppo_epochs": eff_ppo_epochs,
        "stream_cursor": stream_cursor,
        "total_skipped_noisy": total_skipped_noisy,
        "total_skipped_zero_var": total_skipped_zero_var,
        "lora_b_median_norm": round(lora_b_median_norm(model), 6),
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
        "vram_cap_gb": config.vram_cap_gb,
        "vram_guard_breached": vram_breached,
        "kl_guard_breached": kl_breached,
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
            "optimizer_step": optimizer_step,
            "lora_b_median_norm": final_state["lora_b_median_norm"],
            "peak_alloc_gb": final_state["peak_alloc_gb"],
            "merged_revision": merged_revision,
            "vram_guard_breached": vram_breached,
            "kl_guard_breached": kl_breached,
        }
    )
    wandb.finish()
    return final_state


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the Arm 4 / Arm 4b ROCm GRPO runner.

    :param argv: Optional CLI argument list.
    :type argv: Optional[List[str]]
    :return: Parsed argparse namespace.
    :rtype: argparse.Namespace
    """
    parser = argparse.ArgumentParser(
        description="Run Arm 4 / Arm 4b verifiable -CER GRPO on top of Arm 3 step 1222 (ROCm)."
    )
    parser.add_argument(
        "--preset",
        choices=("arm4", "arm4b", "arm4c"),
        default="arm4",
        help="Named preset ('arm4' pilot, 'arm4b' LM PPO-2, 'arm4c' multimodal merger+top6-ViT+r64).",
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
        default=None,
        help="Override total GRPO rollout steps (default: 150 for arm4, 250 for arm4b).",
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
        help="Active pages accumulated per rollout step (default 4).",
    )
    parser.add_argument(
        "--ppo-epochs",
        type=int,
        default=None,
        help="Override PPO policy epochs per rollout batch (default: 1 for arm4, 2 for arm4b).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override peak LM LoRA learning rate (default: 1e-5 for arm4, 5e-5 for arm4b).",
    )
    parser.add_argument(
        "--kl-beta",
        type=float,
        default=None,
        help="Override Schulman k3 KL penalty weight (default: 0.04 for arm4, 0.01 for arm4b).",
    )
    parser.add_argument(
        "--no-batch-generate",
        action="store_true",
        help="Disable batched num_return_sequences rollout generation and decode sequentially.",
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
        help="Run a 2-step smoke gate (G=2, 1 page/step, no Hub push) before the full run.",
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
    """CLI entry point for Arm 4 / Arm 4b GRPO training.

    :param argv: Optional CLI argument list.
    :type argv: Optional[List[str]]
    """
    args = parse_args(argv)
    config = get_grpo_preset(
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
