"""Parameter classification, differential-LR optimizer groups, and v2.5a vision LoRA folding."""

import re
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import torch
from torch import nn

from src.finetuning.qwen_hebrew.rocm.vision_ablation.config import (
    CANONICAL_LORA_ALPHA,
    CANONICAL_LORA_R,
    AblationArmConfig,
)
from src.finetuning.qwen_hebrew.train_session import cosine_warmup_lr

_VIT_BLOCK_RE = re.compile(r"\.visual\.blocks\.(\d+)\.")
_DEEPSTACK_RE = re.compile(r"\.visual\.deepstack_merger_list\.(\d+)\.")
_NO_DECAY_TOKENS: Tuple[str, ...] = (
    ".bias",
    "layernorm",
    "layer_norm",
    "rmsnorm",
    ".norm.",
    ".norm1.",
    ".norm2.",
    ".pos_embed.",
)


def is_visual_param(name: str) -> bool:
    """Return whether a parameter belongs to the vision encoder or cross-modal mergers.

    :param name: Fully qualified parameter name.
    :type name: str
    :return: ``True`` if under ``visual.``; ``False`` otherwise.
    :rtype: bool
    """
    return name.startswith("visual.") or ".visual." in name


def is_merger_param(name: str) -> bool:
    """Return whether a parameter belongs to ``visual.merger`` or ``visual.deepstack_merger_list``.

    :param name: Fully qualified parameter name.
    :type name: str
    :return: ``True`` if the parameter is in a merger or deepstack merger module.
    :rtype: bool
    """
    return (
        ".visual.merger." in name
        or name.startswith("visual.merger.")
        or ".visual.deepstack_merger_list." in name
        or name.startswith("visual.deepstack_merger_list.")
    )


def is_no_decay_param(name: str) -> bool:
    """Return whether weight decay should be disabled for a parameter (biases, norms, embeddings).

    :param name: Fully qualified parameter name.
    :type name: str
    :return: ``True`` when weight decay should be ``0.0``.
    :rtype: bool
    """
    lowered = name.lower()
    if lowered.endswith("bias"):
        return True
    return any(tok in lowered for tok in _NO_DECAY_TOKENS)


def classify_lr_bucket(name: str, vision_mode: str) -> str:
    """Assign a trainable parameter name to its differential-LR bucket.

    :param name: Fully qualified parameter name.
    :type name: str
    :param vision_mode: Active arm vision mode (``lora``, ``merger_full``, ``full_vision``).
    :type vision_mode: str
    :return: One of ``lm_lora``, ``vision_lora``, ``vision_full``, ``merger_full``.
    :rtype: str
    :raises ValueError: If a trainable parameter is unexpected for ``vision_mode``.
    """
    is_lora = ".lora_" in name or "lora_A" in name or "lora_B" in name
    if not is_visual_param(name):
        if is_lora:
            return "lm_lora"
        raise ValueError(f"Unexpected non-LoRA language parameter trainable: {name}")

    if is_merger_param(name):
        if vision_mode == "lora":
            raise ValueError(f"Merger parameter should be frozen in lora mode: {name}")
        return "merger_full"

    if is_lora:
        if vision_mode in ("full_vision", "lm_highcap_merger"):
            raise ValueError(
                f"Vision LoRA parameter should not exist in {vision_mode} mode: {name}"
            )
        return "vision_lora"

    if vision_mode != "full_vision":
        raise ValueError(
            f"Full-weight vision encoder parameter {name!r} is only allowed in full_vision mode"
        )
    return "vision_full"


def classify_vision_bucket(name: str) -> str:
    """Map a parameter name to a fine-grained research telemetry bucket for W&B logging.

    :param name: Fully qualified parameter name.
    :type name: str
    :return: Telemetry bucket (``patch_embed``, ``vit_early``, ``vit_mid``, ``vit_late``,
        ``deepstack_0``, ``deepstack_1``, ``deepstack_2``, ``final_merger``, ``vision_other``,
        or ``lm_lora``).
    :rtype: str
    """
    if not is_visual_param(name):
        return "lm_lora"
    if ".patch_embed." in name or name.startswith("visual.patch_embed.") or ".pos_embed" in name or name.startswith("visual.pos_embed"):
        return "patch_embed"
    ds_match = _DEEPSTACK_RE.search(f".{name}")
    if ds_match is not None:
        return f"deepstack_{ds_match.group(1)}"
    if ".visual.merger." in f".{name}":
        return "final_merger"
    blk_match = _VIT_BLOCK_RE.search(f".{name}")
    if blk_match is not None:
        idx = int(blk_match.group(1))
        if idx < 9:
            return "vit_early"
        if idx < 18:
            return "vit_mid"
        return "vit_late"
    return "vision_other"


def collect_leaf_visual_module_names(model: nn.Module) -> List[str]:
    """Return sorted relative names of all leaf trainable-weight modules under ``visual``.

    Passing leaf modules (such as ``visual.patch_embed.proj``, ``visual.pos_embed``,
    ``visual.blocks.0.attn.qkv``, ``visual.merger.linear_fc1``) to PEFT's
    ``modules_to_save`` preserves all container attributes on ``model.visual`` while
    allowing standard PEFT checkpoint saving, exact resume, and ``merged_16bit`` export.

    :param model: Base (unwrapped) Qwen3-VL model.
    :type model: nn.Module
    :return: Sorted list of module names suitable for PEFT ``modules_to_save``.
    :rtype: List[str]
    :raises ValueError: If no visual leaf modules are found.
    """
    leaf_names: List[str] = []
    for mod_name, mod in model.named_modules():
        if not is_visual_param(f"{mod_name}.weight"):
            continue
        has_children = any(True for _ in mod.children())
        if has_children:
            continue
        has_direct_params = any(True for _ in mod.parameters(recurse=False))
        if not has_direct_params:
            continue
        # Strip any outer wrapper prefixes (e.g. "model." or "base_model.model.") cleanly
        # while retaining exact path suffix anchored at "visual.".
        idx = mod_name.find("visual.")
        if idx == -1:
            continue
        leaf_names.append(mod_name[idx:])
    unique_sorted = sorted(set(leaf_names))
    if not unique_sorted:
        raise ValueError("No leaf visual modules with parameters were found on the model")
    return unique_sorted


def build_optimizer_param_groups(
    named_parameters: Iterable[Tuple[str, nn.Parameter]],
    config: AblationArmConfig,
) -> List[Dict[str, Any]]:
    """Build deterministic optimizer parameter groups with differential learning rates.

    Language-model LoRA decay parameters are guaranteed to be group 0 (matching
    ``args.learning_rate == config.lm_lora_lr``) so ``train_session.resume_problems``
    remains directly compatible while every additional group carries its own base LR
    and explicit ``group_name``.

    :param named_parameters: Iterable of ``(name, parameter)`` from ``model.named_parameters()``.
    :type named_parameters: Iterable[Tuple[str, nn.Parameter]]
    :param config: Active ablation arm configuration.
    :type config: AblationArmConfig
    :return: Ordered list of PyTorch optimizer parameter group dicts.
    :rtype: List[Dict[str, Any]]
    :raises ValueError: If a parameter cannot be assigned, has no configured LR, or no
        trainable parameters exist.
    """
    lr_by_bucket = config.lr_map()
    ordered_keys: List[Tuple[str, bool]] = [
        ("lm_lora", True),
        ("lm_lora", False),
        ("vision_lora", True),
        ("vision_lora", False),
        ("vision_full", True),
        ("vision_full", False),
        ("merger_full", True),
        ("merger_full", False),
    ]
    buckets: "OrderedDict[Tuple[str, bool], List[nn.Parameter]]" = OrderedDict(
        (key, []) for key in ordered_keys
    )
    seen_ids: set[int] = set()
    trainable_count = 0

    for name, param in named_parameters:
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        trainable_count += 1

        bucket = classify_lr_bucket(name, config.vision_mode)
        if bucket not in lr_by_bucket:
            raise ValueError(
                f"Trainable parameter {name!r} mapped to {bucket!r}, which has no LR in {config.arm_id}"
            )
        use_decay = not is_no_decay_param(name)
        buckets[(bucket, use_decay)].append(param)

    if trainable_count == 0:
        raise ValueError("Model has zero trainable parameters")

    groups: List[Dict[str, Any]] = []
    for (bucket, use_decay), params in buckets.items():
        if not params:
            continue
        groups.append(
            {
                "params": params,
                "lr": float(lr_by_bucket[bucket]),
                "weight_decay": float(config.weight_decay if use_decay else 0.0),
                "group_name": f"{bucket}_{'decay' if use_decay else 'no_decay'}",
                "lr_bucket": bucket,
                "base_lr_configured": float(lr_by_bucket[bucket]),
            }
        )

    if not groups or groups[0]["lr_bucket"] != "lm_lora":
        raise ValueError(
            f"Expected group 0 to be lm_lora for resume-gate compatibility; got {groups[0]['lr_bucket'] if groups else None}"
        )
    return groups


def verify_param_group_lrs(
    optimizer: torch.optim.Optimizer,
    *,
    global_step: int,
    max_steps: int,
    warmup_steps: int,
    config: AblationArmConfig,
    rel_tol: float = 1e-3,
    abs_tol: float = 1e-9,
) -> List[str]:
    """Verify every optimizer parameter group's LR matches its differential cosine schedule.

    :param optimizer: Active or resumed optimizer instance.
    :type optimizer: torch.optim.Optimizer
    :param global_step: Current ``trainer_state.global_step``.
    :type global_step: int
    :param max_steps: Total planned optimizer steps.
    :type max_steps: int
    :param warmup_steps: Warmup steps for the cosine schedule.
    :type warmup_steps: int
    :param config: Active arm configuration.
    :type config: AblationArmConfig
    :param rel_tol: Relative tolerance for LR comparison.
    :type rel_tol: float
    :param abs_tol: Absolute floor tolerance near step 0 / final step.
    :type abs_tol: float
    :return: List of mismatch descriptions (empty list means all groups passed).
    :rtype: List[str]
    """
    problems: List[str] = []
    expected_lrs = config.lr_map()
    seen_buckets: set[str] = set()

    for idx, group in enumerate(optimizer.param_groups):
        bucket = group.get("lr_bucket")
        if bucket is None:
            problems.append(f"param_group[{idx}] is missing 'lr_bucket' metadata")
            continue
        seen_buckets.add(bucket)
        if bucket not in expected_lrs:
            problems.append(f"param_group[{idx}] has unexpected lr_bucket={bucket!r}")
            continue
        base_lr = expected_lrs[bucket]
        expected = cosine_warmup_lr(
            step=global_step,
            base_lr=base_lr,
            warmup_steps=warmup_steps,
            total_steps=max_steps,
        )
        actual = float(group["lr"])
        tol = max(abs_tol, rel_tol * max(abs(expected), abs(base_lr)))
        if abs(actual - expected) > tol:
            problems.append(
                f"param_group[{idx}] ({group.get('group_name', bucket)}): "
                f"lr={actual:.3e} != expected {expected:.3e} at step {global_step}"
            )

    missing_buckets = sorted(set(expected_lrs) - seen_buckets)
    if missing_buckets:
        problems.append(f"Missing optimizer LR buckets: {missing_buckets}")
    return problems


def partition_warm_adapter_state_dict(
    adapter_state_dict: Mapping[str, torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Split a warm-start PEFT adapter state dict into visual and language LoRA dictionaries.

    :param adapter_state_dict: Raw ``adapter_model.safetensors`` state dictionary.
    :type adapter_state_dict: Mapping[str, torch.Tensor]
    :return: Tuple ``(visual_lora_sd, language_lora_sd)``.
    :rtype: Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]
    """
    visual_sd: Dict[str, torch.Tensor] = {}
    language_sd: Dict[str, torch.Tensor] = {}
    for key, tensor in adapter_state_dict.items():
        if is_visual_param(key):
            visual_sd[key] = tensor
        else:
            language_sd[key] = tensor
    return visual_sd, language_sd


def _strip_peft_prefix(key: str) -> str:
    """Normalize a PEFT adapter key to its underlying module path anchored at ``visual.``.

    :param key: Key from ``adapter_model.safetensors``.
    :type key: str
    :return: Normalized key anchored at ``visual.``.
    :rtype: str
    """
    idx = key.find("visual.")
    return key[idx:] if idx >= 0 else key


def fold_vision_lora_into_base(
    base_model: nn.Module,
    visual_lora_sd: Mapping[str, torch.Tensor],
    *,
    lora_r: int = CANONICAL_LORA_R,
    lora_alpha: int = CANONICAL_LORA_ALPHA,
    expected_pairs: int = 108,
) -> Dict[str, float]:
    """Fold warm-start vision LoRA weights directly into the bf16 base vision tower in-place.

    Computes ``W <- W + (lora_alpha / lora_r) * (B @ A)`` in float32 and writes back in
    ``W.dtype`` so Arm 2 (``full_vision``) starts at exact weight identity with ``v2.5a``
    before unfreezing the full vision stack.

    :param base_model: Unwrapped base model whose visual linears are unquantized floating tensors.
    :type base_model: nn.Module
    :param visual_lora_sd: Visual subset of ``adapter_model.safetensors``.
    :type visual_lora_sd: Mapping[str, torch.Tensor]
    :param lora_r: Rank of the incoming warm-start LoRA adapter.
    :type lora_r: int
    :param lora_alpha: Alpha scaling of the incoming warm-start LoRA adapter.
    :type lora_alpha: int
    :param expected_pairs: Expected number of visual LoRA ``(A, B)`` pairs (108 for Qwen3-VL-8B).
    :type expected_pairs: int
    :return: Mapping from normalized module path to relative Frobenius delta applied.
    :rtype: Dict[str, float]
    :raises ValueError: If any visual LoRA pair is unmatched, malformed, or targets a quantized weight.
    """
    scale = float(lora_alpha) / float(lora_r)
    pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    for key, tensor in visual_lora_sd.items():
        norm = _strip_peft_prefix(key)
        if ".lora_A." in norm:
            mod_key = norm.split(".lora_A.")[0]
            pairs.setdefault(mod_key, {})["A"] = tensor
        elif ".lora_B." in norm:
            mod_key = norm.split(".lora_B.")[0]
            pairs.setdefault(mod_key, {})["B"] = tensor

    incomplete = [k for k, v in pairs.items() if "A" not in v or "B" not in v]
    if incomplete:
        raise ValueError(f"Incomplete vision LoRA pairs: {incomplete[:5]}")
    if expected_pairs > 0 and len(pairs) != expected_pairs:
        raise ValueError(
            f"Expected {expected_pairs} vision LoRA pairs to fold, found {len(pairs)}"
        )

    # Index visual modules by their path anchored at "visual."
    module_index: Dict[str, nn.Module] = {}
    for mod_name, mod in base_model.named_modules():
        idx = mod_name.find("visual.")
        if idx >= 0:
            module_index[mod_name[idx:]] = mod

    applied_rel_deltas: Dict[str, float] = {}
    with torch.no_grad():
        for mod_key, ab in sorted(pairs.items()):
            if mod_key not in module_index:
                raise ValueError(f"Vision LoRA target {mod_key!r} not found in base model")
            mod = module_index[mod_key]
            weight = getattr(mod, "weight", None)
            if not isinstance(weight, torch.Tensor) or not weight.is_floating_point():
                raise ValueError(
                    f"Vision target {mod_key!r} weight is missing or quantized (dtype={getattr(weight, 'dtype', None)})"
                )
            a_t = ab["A"].to(device=weight.device, dtype=torch.float32)
            b_t = ab["B"].to(device=weight.device, dtype=torch.float32)
            delta = (b_t @ a_t) * scale
            if tuple(delta.shape) != tuple(weight.shape):
                raise ValueError(
                    f"Shape mismatch folding {mod_key!r}: delta {tuple(delta.shape)} vs weight {tuple(weight.shape)}"
                )
            orig_f32 = weight.detach().to(torch.float32)
            orig_norm = float(orig_f32.norm().item())
            delta_norm = float(delta.norm().item())
            weight.copy_((orig_f32 + delta).to(dtype=weight.dtype))
            applied_rel_deltas[mod_key] = delta_norm / max(orig_norm, 1e-12)

    nonzero = sum(1 for v in applied_rel_deltas.values() if v > 0.0)
    if nonzero != len(pairs):
        raise ValueError(f"Only {nonzero}/{len(pairs)} folded vision LoRAs had nonzero delta")
    return applied_rel_deltas
