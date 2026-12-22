"""Differential-LR trainer, safety callbacks, and pre/post-training verification gates."""

import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import Trainer, TrainerCallback

from src.finetuning.qwen_hebrew.rocm.vision_ablation.config import (
    MERGER_MODULE_SUFFIXES,
    AblationArmConfig,
)
from src.finetuning.qwen_hebrew.rocm.vision_ablation.param_groups import (
    build_optimizer_param_groups,
    is_merger_param,
    is_visual_param,
)


class LossAlarmError(AssertionError):
    """Raised when a logged training loss is non-finite or crosses the alarm ceiling."""


def is_loss_alarm(value: float, threshold: float) -> bool:
    """Return whether a logged loss should immediately halt the run.

    :param value: Logged scalar training loss.
    :type value: float
    :param threshold: Maximum permitted loss value.
    :type threshold: float
    :return: ``True`` if non-finite or greater than ``threshold``.
    :rtype: bool
    """
    return not math.isfinite(value) or value > threshold


class LossAlarmCallback(TrainerCallback):
    """Halt training immediately if a logged loss is non-finite or exceeds ``threshold``.

    :param threshold: Maximum acceptable logged training loss.
    :type threshold: float
    :param rule_description: Human-readable rule string included in alerts.
    :type rule_description: str
    :param run_label: W&B alert title prefix.
    :type run_label: str
    """

    def __init__(self, threshold: float, rule_description: str, run_label: str) -> None:
        super().__init__()
        self.threshold = float(threshold)
        self.rule_description = rule_description
        self.run_label = run_label

    def on_log(
        self, args: Any, state: Any, control: Any, logs: Optional[Dict[str, Any]] = None, **kwargs: Any
    ) -> Any:
        """Inspect logged loss and raise :class:`LossAlarmError` on violation.

        :param args: Trainer arguments.
        :param state: Trainer state.
        :param control: Trainer control.
        :param logs: Dictionary of newly logged metrics.
        :return: Unmodified ``control`` when healthy.
        :raises LossAlarmError: If loss is non-finite or above ``threshold``.
        """
        value = (logs or {}).get("loss")
        if value is not None and is_loss_alarm(float(value), self.threshold):
            text = (
                f"step {state.global_step}: train loss {float(value):.3f} > threshold "
                f"{self.threshold:.2f} ({self.rule_description}); stopping run"
            )
            print(f"LOSS ALARM: {text}", flush=True)
            import wandb

            if wandb.run is not None:
                wandb.alert(title=f"{self.run_label}: loss alarm", text=text)
            raise LossAlarmError(text)
        return control


class WarmStartWatchCallback(TrainerCallback):
    """Track validation loss relative to step-0 warm-start eval loss and alert on regression.

    :param step0_loss: Step-0 validation loss measured before the first optimizer update.
    :type step0_loss: float
    :param run_label: W&B alert title prefix.
    :type run_label: str
    """

    def __init__(self, step0_loss: float, run_label: str) -> None:
        super().__init__()
        self.step0_loss = float(step0_loss)
        self.run_label = run_label
        self.consecutive_above: int = 0
        self.alerted: bool = False

    def on_evaluate(
        self,
        args: Any,
        state: Any,
        control: Any,
        metrics: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """Compare eval loss against step-0 baseline and alert after two consecutive regressions.

        :param args: Trainer arguments.
        :param state: Trainer state.
        :param control: Trainer control.
        :param metrics: Evaluation metric dictionary.
        :return: Unmodified ``control``.
        """
        value = (metrics or {}).get("eval_loss")
        if value is None or int(state.global_step) == 0:
            return control
        self.consecutive_above = (
            self.consecutive_above + 1 if float(value) > self.step0_loss else 0
        )
        print(
            f"eval loss {float(value):.4f} at step {state.global_step} "
            f"(warm start {self.step0_loss:.4f}; {self.consecutive_above} consecutive above)",
            flush=True,
        )
        if self.consecutive_above >= 2 and not self.alerted:
            self.alerted = True
            text = (
                f"eval loss stayed above warm-start step-0 ({self.step0_loss:.4f}) "
                f"for two consecutive evals at step {state.global_step}"
            )
            print(f"WARM-START WATCH: {text}", flush=True)
            import wandb

            if wandb.run is not None:
                wandb.alert(title=f"{self.run_label}: warm-start eval watch", text=text)
        return control


def make_differential_lr_trainer_class(base_trainer_cls: type = Trainer) -> type:
    """Create a ``Trainer``/``SFTTrainer`` subclass that builds differential-LR parameter groups.

    Using a class factory lets CPU unit tests bind to ``transformers.Trainer`` without
    requiring ``trl`` or ``unsloth`` at import time, while ROCm training binds to ``SFTTrainer``.

    :param base_trainer_cls: Base Trainer class (``SFTTrainer`` in production, ``Trainer`` in tests).
    :type base_trainer_cls: type
    :return: Subclass accepting ``arm_config: AblationArmConfig`` in ``__init__``.
    :rtype: type
    """

    class DifferentialLRTrainer(base_trainer_cls):
        """Trainer subclass enforcing per-component differential learning rates."""

        def __init__(self, *args: Any, arm_config: AblationArmConfig, **kwargs: Any) -> None:
            self.arm_config = arm_config
            super().__init__(*args, **kwargs)

        def create_optimizer(self) -> torch.optim.Optimizer:
            """Instantiate the configured optimizer with differential LR parameter groups.

            :return: Initialized optimizer instance.
            :rtype: torch.optim.Optimizer
            """
            if self.optimizer is not None:
                return self.optimizer

            opt_model = self.model
            param_groups = build_optimizer_param_groups(
                opt_model.named_parameters(), self.arm_config
            )
            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(
                self.args, opt_model
            )
            # Remove global lr so each parameter group retains its explicit configured lr.
            optimizer_kwargs.pop("lr", None)
            self.optimizer = optimizer_cls(param_groups, **optimizer_kwargs)
            return self.optimizer

    return DifferentialLRTrainer


def verify_creation_gate(
    model: nn.Module,
    config: AblationArmConfig,
    *,
    expected_vision_lora_pairs: int = 108,
    expected_merger_modules: int = 8,
    min_full_vision_modules: int = 160,
) -> Dict[str, int]:
    """Assert that trainable parameter structure matches ``config.vision_mode`` exactly.

    :param model: PEFT-wrapped training model before training starts.
    :type model: nn.Module
    :param config: Active arm configuration.
    :type config: AblationArmConfig
    :param expected_vision_lora_pairs: Expected vision LoRA ``lora_A`` tensor count in LoRA modes.
    :type expected_vision_lora_pairs: int
    :param expected_merger_modules: Expected merger ``modules_to_save`` weight tensor count.
    :type expected_merger_modules: int
    :param min_full_vision_modules: Minimum visual ``modules_to_save`` weight count in ``full_vision``.
    :type min_full_vision_modules: int
    :return: Summary dictionary of trainable parameter tensor counts by component.
    :rtype: Dict[str, int]
    :raises AssertionError: If any component disagrees with ``config.vision_mode``.
    """
    lm_lora = [
        n for n, p in model.named_parameters()
        if p.requires_grad and not is_visual_param(n) and "lora_A" in n
    ]
    vis_lora = [
        n for n, p in model.named_parameters()
        if p.requires_grad and is_visual_param(n) and not is_merger_param(n) and "lora_A" in n
    ]
    merger_lora = [
        n for n, p in model.named_parameters()
        if p.requires_grad and is_merger_param(n) and "lora_A" in n
    ]
    merger_full = [
        n for n, p in model.named_parameters()
        if p.requires_grad and is_merger_param(n) and ".modules_to_save." in n and n.endswith(".weight")
    ]
    vis_full = [
        n for n, p in model.named_parameters()
        if p.requires_grad
        and is_visual_param(n)
        and not is_merger_param(n)
        and ".modules_to_save." in n
        and n.endswith(".weight")
    ]
    patch_embed_full = [
        n for n in vis_full if ".patch_embed." in n or ".pos_embed." in n
    ]

    assert lm_lora, "Creation gate failed: language LoRA has zero trainable tensors"
    assert not merger_lora, f"Creation gate failed: unexpected merger LoRA tensors ({len(merger_lora)})"

    if config.vision_mode == "lora":
        assert len(vis_lora) == expected_vision_lora_pairs, (
            f"lora mode expected {expected_vision_lora_pairs} vision LoRA pairs, got {len(vis_lora)}"
        )
        assert not merger_full, f"lora mode must keep merger frozen, got {len(merger_full)}"
        assert not vis_full, f"lora mode must not have full vision modules, got {len(vis_full)}"
    elif config.vision_mode == "merger_full":
        assert len(vis_lora) == expected_vision_lora_pairs, (
            f"merger_full expected {expected_vision_lora_pairs} vision LoRA pairs, got {len(vis_lora)}"
        )
        assert len(merger_full) == expected_merger_modules, (
            f"merger_full expected {expected_merger_modules} merger full weights, got {len(merger_full)}"
        )
        assert not vis_full, f"merger_full must keep non-merger vision in LoRA, got {len(vis_full)}"
    elif config.vision_mode == "lm_highcap_merger":
        assert not vis_lora, f"lm_highcap_merger must have 0 vision LoRAs, got {len(vis_lora)}"
        assert len(merger_full) == expected_merger_modules, (
            f"lm_highcap_merger expected {expected_merger_modules} merger full weights, got {len(merger_full)}"
        )
        assert not vis_full, f"lm_highcap_merger must keep non-merger ViT frozen, got {len(vis_full)}"
    elif config.vision_mode == "full_vision":
        assert not vis_lora, f"full_vision must have 0 vision LoRAs, got {len(vis_lora)}"
        assert len(merger_full) >= expected_merger_modules, (
            f"full_vision expected >= {expected_merger_modules} merger weights, got {len(merger_full)}"
        )
        assert len(vis_full) >= min_full_vision_modules, (
            f"full_vision expected >= {min_full_vision_modules} vision weights, got {len(vis_full)}"
        )
        assert patch_embed_full, "full_vision expected patch_embed/pos_embed to be trainable"

    return {
        "lm_lora": len(lm_lora),
        "vision_lora": len(vis_lora),
        "merger_full": len(merger_full),
        "vision_full": len(vis_full),
        "patch_embed_full": len(patch_embed_full),
    }


def verify_grad_flow_gate(
    model: nn.Module,
    config: AblationArmConfig,
    *,
    expected_vision_lora_pairs: int = 108,
    expected_merger_modules: int = 8,
    min_full_vision_modules: int = 160,
) -> Dict[str, float]:
    """Assert nonzero gradients reached every intended trainable component after a backward pass.

    :param model: Model immediately after ``loss.backward()`` and before ``zero_grad()``.
    :type model: nn.Module
    :param config: Active arm configuration.
    :type config: AblationArmConfig
    :param expected_vision_lora_pairs: Expected vision LoRA ``lora_B`` count with nonzero grads.
    :type expected_vision_lora_pairs: int
    :param expected_merger_modules: Expected merger full-weight count with nonzero grads.
    :type expected_merger_modules: int
    :param min_full_vision_modules: Minimum non-merger visual full-weight count with nonzero grads.
    :type min_full_vision_modules: int
    :return: Minimum max-abs gradient magnitude per active component.
    :rtype: Dict[str, float]
    :raises AssertionError: If any intended trainable tensor has ``None`` or zero gradient.
    """
    lm_g = [
        p.grad.abs().max().item()
        for n, p in model.named_parameters()
        if p.requires_grad and not is_visual_param(n) and "lora_B" in n and p.grad is not None
    ]
    vis_lora_g = [
        p.grad.abs().max().item()
        for n, p in model.named_parameters()
        if p.requires_grad
        and is_visual_param(n)
        and not is_merger_param(n)
        and "lora_B" in n
        and p.grad is not None
    ]
    merger_g = [
        p.grad.abs().max().item()
        for n, p in model.named_parameters()
        if p.requires_grad
        and is_merger_param(n)
        and ".modules_to_save." in n
        and n.endswith(".weight")
        and p.grad is not None
    ]
    vis_full_g = [
        p.grad.abs().max().item()
        for n, p in model.named_parameters()
        if p.requires_grad
        and is_visual_param(n)
        and not is_merger_param(n)
        and ".modules_to_save." in n
        and n.endswith(".weight")
        and p.grad is not None
    ]
    patch_g = [
        p.grad.abs().max().item()
        for n, p in model.named_parameters()
        if p.requires_grad
        and (".patch_embed." in n or ".pos_embed." in n)
        and ".modules_to_save." in n
        and n.endswith(".weight")
        and p.grad is not None
    ]

    assert lm_g and max(lm_g) > 0, "Grad gate failed: language LoRA got no nonzero gradients"
    summary: Dict[str, float] = {"lm_lora_max": float(max(lm_g))}

    if config.vision_mode in ("lora", "merger_full"):
        assert len(vis_lora_g) == expected_vision_lora_pairs and min(vis_lora_g) > 0, (
            f"Grad gate failed: vision LoRA active={len(vis_lora_g)}/{expected_vision_lora_pairs}, "
            f"min={min(vis_lora_g) if vis_lora_g else 0.0:.2e}"
        )
        summary["vision_lora_min"] = float(min(vis_lora_g))

    if config.vision_mode == "lora":
        assert not merger_g, "Grad gate failed: merger received gradients in lora mode"
    elif config.vision_mode == "merger_full":
        assert len(merger_g) == expected_merger_modules and min(merger_g) > 0, (
            f"Grad gate failed: merger active={len(merger_g)}/{expected_merger_modules}"
        )
        summary["merger_full_min"] = float(min(merger_g))
    elif config.vision_mode == "lm_highcap_merger":
        assert not vis_lora_g, "Grad gate failed: vision LoRA received gradients in lm_highcap_merger mode"
        assert not vis_full_g, "Grad gate failed: non-merger ViT received gradients in lm_highcap_merger mode"
        assert len(merger_g) == expected_merger_modules and min(merger_g) > 0, (
            f"Grad gate failed: merger active={len(merger_g)}/{expected_merger_modules}"
        )
        summary["merger_full_min"] = float(min(merger_g))
    elif config.vision_mode == "full_vision":
        assert len(merger_g) >= expected_merger_modules and min(merger_g) > 0, (
            f"Grad gate failed: merger active={len(merger_g)}/{expected_merger_modules}"
        )
        assert len(vis_full_g) >= min_full_vision_modules and min(vis_full_g) > 0, (
            f"Grad gate failed: full vision active={len(vis_full_g)} (min expected {min_full_vision_modules})"
        )
        assert patch_g and min(patch_g) > 0, "Grad gate failed: patch_embed/pos_embed got zero gradient"
        summary["merger_full_min"] = float(min(merger_g))
        summary["vision_full_min"] = float(min(vis_full_g))
        summary["patch_embed_min"] = float(min(patch_g))

    return summary


def verify_shipped_movement_gate(
    model: nn.Module,
    config: AblationArmConfig,
    *,
    expected_vision_lora_pairs: int = 108,
    expected_merger_modules: int = 8,
    min_full_vision_modules: int = 160,
) -> Dict[str, int]:
    """Verify before merging/exporting that every intended full-weight module actually moved.

    :param model: Trained PEFT model after completing training steps.
    :type model: nn.Module
    :param config: Active arm configuration.
    :type config: AblationArmConfig
    :param expected_vision_lora_pairs: Expected nonzero vision LoRA ``lora_B`` count.
    :type expected_vision_lora_pairs: int
    :param expected_merger_modules: Expected moved merger module count.
    :type expected_merger_modules: int
    :param min_full_vision_modules: Minimum moved non-merger visual module count in ``full_vision``.
    :type min_full_vision_modules: int
    :return: Counts of verified moved tensors per component.
    :rtype: Dict[str, int]
    :raises AssertionError: If expected modules never moved from their step-0 weights.
    """
    lm_lora_nz = [
        n for n, p in model.named_parameters()
        if not is_visual_param(n) and "lora_B" in n
        and p.detach().abs().max().item() > 0
    ]
    vis_lora_nz = [
        n for n, p in model.named_parameters()
        if is_visual_param(n) and not is_merger_param(n) and "lora_B" in n
        and p.detach().abs().max().item() > 0
    ]

    moved_merger = 0
    moved_vision = 0
    for mod_name, mod in model.named_modules():
        if not (hasattr(mod, "modules_to_save") and hasattr(mod, "original_module")):
            continue
        if "default" not in mod.modules_to_save:
            continue
        cur_w = getattr(mod.modules_to_save["default"], "weight", None)
        orig_w = getattr(mod.original_module, "weight", None)
        if cur_w is None or orig_w is None:
            continue
        if not torch.allclose(cur_w.detach().float(), orig_w.detach().float()):
            if is_merger_param(f"{mod_name}.weight"):
                moved_merger += 1
            elif is_visual_param(f"{mod_name}.weight"):
                moved_vision += 1

    if config.vision_mode in ("lora", "merger_full"):
        assert len(vis_lora_nz) == expected_vision_lora_pairs, (
            f"Shipped gate failed: vision lora_B nonzero {len(vis_lora_nz)}/{expected_vision_lora_pairs}"
        )
    if config.vision_mode == "lm_highcap_merger":
        assert lm_lora_nz, "Shipped gate failed: LM lora_B has zero moved tensors"
        assert not vis_lora_nz, f"Shipped gate failed: unexpected vision lora_B moved ({len(vis_lora_nz)})"
        assert moved_merger == expected_merger_modules, (
            f"Shipped gate failed: merger moved {moved_merger}/{expected_merger_modules}"
        )
        assert moved_vision == 0, f"Shipped gate failed: frozen ViT moved ({moved_vision})"
    elif config.vision_mode == "merger_full":
        assert moved_merger == expected_merger_modules, (
            f"Shipped gate failed: merger moved {moved_merger}/{expected_merger_modules}"
        )
    elif config.vision_mode == "full_vision":
        assert moved_merger >= expected_merger_modules, (
            f"Shipped gate failed: merger moved {moved_merger}/{expected_merger_modules}"
        )
        assert moved_vision >= min_full_vision_modules, (
            f"Shipped gate failed: full vision moved {moved_vision} (min {min_full_vision_modules})"
        )

    return {
        "lm_lora_nonzero": len(lm_lora_nz),
        "vision_lora_nonzero": len(vis_lora_nz),
        "merger_full_moved": moved_merger,
        "vision_full_moved": moved_vision,
    }


def seed_modules_to_save_identity(
    model: nn.Module,
    state_dict: Dict[str, torch.Tensor],
) -> int:
    """Populate missing ``modules_to_save`` entries in a warm-start state dict from ``original_module``.

    PEFT's ``set_peft_model_state_dict`` expects keys for every ``modules_to_save`` module
    even when warm-starting from an older adapter that did not include them. Copying each
    module's ``original_module`` parameters guarantees an exact step-0 identity start.

    :param model: PEFT-wrapped model containing ``ModulesToSaveWrapper`` submodules.
    :type model: nn.Module
    :param state_dict: Mutable warm-start adapter state dictionary.
    :type state_dict: Dict[str, torch.Tensor]
    :return: Number of parameter entries seeded.
    :rtype: int
    """
    seeded = 0
    for mod_name, mod in model.named_modules():
        if not (hasattr(mod, "modules_to_save") and hasattr(mod, "original_module")):
            continue
        for pname, param in mod.original_module.named_parameters(recurse=False):
            key = f"{mod_name}.{pname}"
            if key not in state_dict:
                state_dict[key] = param.detach().clone()
                seeded += 1
    return seeded


def resolve_merger_module_names(model: nn.Module) -> List[str]:
    """Verify all 8 canonical Qwen3-VL merger linear modules exist on ``model`` and are unquantized.

    :param model: Base model prior to PEFT wrapping.
    :type model: nn.Module
    :return: Exact list of canonical merger module suffixes.
    :rtype: List[str]
    :raises AssertionError: If any merger module is missing or quantized.
    """
    found: Dict[str, nn.Module] = {
        name: mod
        for name, mod in model.named_modules()
        if any(name.endswith(sfx) for sfx in MERGER_MODULE_SUFFIXES)
    }
    assert len(found) == len(MERGER_MODULE_SUFFIXES), (
        f"Expected {len(MERGER_MODULE_SUFFIXES)} merger linears, found {len(found)}: {sorted(found)}"
    )
    for name, mod in found.items():
        weight = getattr(mod, "weight", None)
        assert isinstance(weight, torch.Tensor) and weight.is_floating_point(), (
            f"Merger module {name!r} is quantized or non-floating (dtype={getattr(weight, 'dtype', None)})"
        )
    return list(MERGER_MODULE_SUFFIXES)


def iter_full_weight_modules(model: nn.Module) -> Iterator[Tuple[str, nn.Module, nn.Module]]:
    """Yield every full-weight (``modules_to_save``) module with its frozen step-0 original.

    :param model: PEFT-wrapped model.
    :type model: nn.Module
    :return: Iterator of ``(module_name, trained_copy, frozen_original)``.
    :rtype: Iterator[Tuple[str, nn.Module, nn.Module]]
    """
    for mod_name, mod in model.named_modules():
        if hasattr(mod, "modules_to_save") and hasattr(mod, "original_module"):
            yield mod_name, mod.modules_to_save["default"], mod.original_module


def cast_full_weights_to_float32(model: nn.Module) -> int:
    """Store the trainable full-weight copies in float32; frozen originals keep their dtype.

    In bf16 most updates at these learning rates are smaller than half the gap between
    representable values and round away. Call this before the optimizer is created. The
    forward pass must then run under autocast, which still computes in bf16.

    :param model: PEFT-wrapped model.
    :type model: nn.Module
    :return: Number of parameter tensors now stored in float32.
    :rtype: int
    """
    count = 0
    for _, trained, _ in iter_full_weight_modules(model):
        trained.to(dtype=torch.float32)
        count += sum(1 for _ in trained.parameters())
    return count


def full_weight_dtype_problems(model: nn.Module) -> List[str]:
    """List trainable full-weight tensors that are not stored in float32.

    :param model: PEFT-wrapped model, for example right after a checkpoint was restored.
    :type model: nn.Module
    :return: One line per offending tensor; empty when all are float32.
    :rtype: List[str]
    """
    return [
        f"{mod_name}.{pname} is {param.dtype}, expected torch.float32"
        for mod_name, trained, _ in iter_full_weight_modules(model)
        for pname, param in trained.named_parameters()
        if param.dtype != torch.float32
    ]


def cast_hidden_states_to_autocast_dtype(module: nn.Module, args: Tuple[Any, ...]) -> Any:
    """Forward pre-hook casting the first positional input to the active autocast dtype.

    Registered on the first vision block: ``pos_embed`` is not an autocast op, so a float32
    ``pos_embed`` would otherwise turn the whole vision residual stream into float32.

    :param module: Module about to run (unused).
    :type module: nn.Module
    :param args: Positional forward inputs, hidden states first.
    :type args: Tuple[Any, ...]
    :return: Inputs with the hidden states cast, or ``None`` (unchanged) outside autocast.
    :rtype: Any
    """
    device_type = args[0].device.type
    if not torch.is_autocast_enabled(device_type):
        return None
    return (args[0].to(dtype=torch.get_autocast_dtype(device_type)), *args[1:])


def sync_full_weights_to_merged(model: nn.Module, merged_dir: Path) -> Dict[str, int]:
    """Make an exported 16-bit model match every trained full-weight tensor exactly.

    Unsloth's ``merged_16bit`` export only looks up ``.weight`` tensors for ``modules_to_save``
    modules, so trained biases are silently replaced by the base model's. This rewrites any
    tensor that differs from the trained one (cast to the exported dtype).

    :param model: Trained PEFT model the export was made from.
    :type model: nn.Module
    :param merged_dir: Directory holding the exported ``*.safetensors`` shards.
    :type merged_dir: Path
    :return: Counts of full-weight tensors checked and of weights and biases rewritten.
    :rtype: Dict[str, int]
    :raises AssertionError: If a trained tensor has no same-shaped counterpart in the export.
    """
    trained: Dict[str, torch.Tensor] = {
        f"{mod_name[mod_name.index('visual.'):]}.{pname}": param.detach()
        for mod_name, module, _ in iter_full_weight_modules(model)
        for pname, param in module.named_parameters()
    }
    counts = {"checked": 0, "weights_rewritten": 0, "biases_rewritten": 0}
    unseen = set(trained)
    for shard in sorted(Path(merged_dir).glob("*.safetensors")):
        with safe_open(str(shard), framework="pt") as reader:
            metadata = reader.metadata()
            matches = {
                key: key[key.index("visual."):]
                for key in reader.keys()
                if "visual." in key and key[key.index("visual."):] in trained
            }
        if not matches:
            continue
        tensors = load_file(str(shard))
        changed = False
        for key, name in matches.items():
            exported = tensors[key]
            assert exported.shape == trained[name].shape, (
                f"Exported {key} has shape {tuple(exported.shape)}, "
                f"trained {tuple(trained[name].shape)}"
            )
            expected = trained[name].to(device="cpu", dtype=exported.dtype).contiguous()
            unseen.discard(name)
            counts["checked"] += 1
            if not torch.equal(exported, expected):
                tensors[key] = expected
                changed = True
                counts["biases_rewritten" if name.endswith(".bias") else "weights_rewritten"] += 1
        if changed:
            tmp = shard.with_name(shard.name + ".tmp")
            save_file(tensors, str(tmp), metadata=metadata)
            tmp.replace(shard)
    assert not unseen, f"Export is missing {len(unseen)} trained tensors, e.g. {sorted(unseen)[:3]}"
    return counts
