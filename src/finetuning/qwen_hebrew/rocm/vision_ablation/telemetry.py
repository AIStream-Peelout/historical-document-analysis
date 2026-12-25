"""Research telemetry (per-layer grad norms, relative Frobenius drift, LRs) and VRAM guard."""

import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

import torch
from torch import nn
from transformers import TrainerCallback

from src.finetuning.qwen_hebrew.rocm.vision_ablation.param_groups import (
    classify_vision_bucket,
)


def compute_bucket_grad_norms(
    named_parameters: Iterable[Tuple[str, nn.Parameter]],
) -> Dict[str, float]:
    """Compute aggregate L2 gradient norm per fine-grained vision/fusion/LM telemetry bucket.

    :param named_parameters: Iterable of ``(name, parameter)`` from ``model.named_parameters()``.
    :type named_parameters: Iterable[Tuple[str, nn.Parameter]]
    :return: Mapping from telemetry bucket name to L2 gradient norm.
    :rtype: Dict[str, float]
    """
    sq_sums: Dict[str, float] = defaultdict(float)
    seen: set[int] = set()
    for name, param in named_parameters:
        if not param.requires_grad or param.grad is None:
            continue
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        bucket = classify_vision_bucket(name)
        g_norm = float(param.grad.detach().float().norm().item())
        if math.isfinite(g_norm):
            sq_sums[bucket] += g_norm * g_norm
    return {bucket: math.sqrt(val) for bucket, val in sorted(sq_sums.items())}


def snapshot_lora_initial_weights(
    named_parameters: Iterable[Tuple[str, nn.Parameter]],
) -> Dict[str, torch.Tensor]:
    """Snapshot step-0 LoRA weights on CPU (tiny memory footprint) for relative drift tracking.

    Full-weight ``modules_to_save`` tensors already retain their step-0 reference in
    ``original_module``, so only LoRA ``A`` and ``B`` tensors need an explicit CPU copy.

    :param named_parameters: Iterable of ``(name, parameter)`` from ``model.named_parameters()``.
    :type named_parameters: Iterable[Tuple[str, nn.Parameter]]
    :return: Mapping from LoRA parameter name to detached float32 CPU clone.
    :rtype: Dict[str, torch.Tensor]
    """
    snap: Dict[str, torch.Tensor] = {}
    for name, param in named_parameters:
        if param.requires_grad and ("lora_A" in name or "lora_B" in name):
            snap[name] = param.detach().to(device="cpu", dtype=torch.float32).clone()
    return snap


def compute_bucket_rel_frobenius(
    model: nn.Module,
    initial_lora_snapshot: Optional[Mapping[str, torch.Tensor]] = None,
) -> Dict[str, float]:
    """Compute relative Frobenius movement from step 0 per vision/fusion/LM telemetry bucket.

    For ``modules_to_save`` wrappers, computes ``||W_cur - W_orig||_F / ||W_orig||_F``
    directly against ``original_module`` with zero extra memory. For LoRA parameters,
    computes ``||P_cur - P_init||_F / (||P_init||_F + 1e-12)`` against ``initial_lora_snapshot``.

    :param model: Active training model (PEFT-wrapped or raw).
    :type model: nn.Module
    :param initial_lora_snapshot: Step-0 CPU snapshot from :func:`snapshot_lora_initial_weights`.
    :type initial_lora_snapshot: Optional[Mapping[str, torch.Tensor]]
    :return: Mapping from telemetry bucket name to aggregate relative Frobenius movement.
    :rtype: Dict[str, float]
    """
    delta_sq: Dict[str, float] = defaultdict(float)
    base_sq: Dict[str, float] = defaultdict(float)

    with torch.no_grad():
        # 1. Full-weight modules_to_save wrappers (merger, deepstack, full vision stack).
        for mod_name, mod in model.named_modules():
            if not (hasattr(mod, "modules_to_save") and hasattr(mod, "original_module")):
                continue
            active_adapters = getattr(mod, "active_adapters", ["default"])
            adapter_name = active_adapters[0] if active_adapters else "default"
            if adapter_name not in mod.modules_to_save:
                continue
            cur_mod = mod.modules_to_save[adapter_name]
            orig_mod = mod.original_module
            bucket = classify_vision_bucket(f"{mod_name}.weight")
            for pname, cur_p in cur_mod.named_parameters(recurse=False):
                orig_p = dict(orig_mod.named_parameters(recurse=False)).get(pname)
                if orig_p is None:
                    continue
                c_f32 = cur_p.detach().float()
                o_f32 = orig_p.detach().float()
                d_norm = float((c_f32 - o_f32).norm().item())
                b_norm = float(o_f32.norm().item())
                delta_sq[bucket] += d_norm * d_norm
                base_sq[bucket] += b_norm * b_norm

        # 2. LoRA adapters (relative delta from step-0 CPU snapshot).
        if initial_lora_snapshot:
            for name, param in model.named_parameters():
                if name not in initial_lora_snapshot:
                    continue
                bucket = classify_vision_bucket(name)
                cur_cpu = param.detach().to(device="cpu", dtype=torch.float32)
                init_cpu = initial_lora_snapshot[name]
                d_norm = float((cur_cpu - init_cpu).norm().item())
                b_norm = float(init_cpu.norm().item())
                delta_sq[bucket] += d_norm * d_norm
                base_sq[bucket] += b_norm * b_norm

    result: Dict[str, float] = {}
    for bucket in sorted(delta_sq):
        denom = math.sqrt(base_sq[bucket])
        result[bucket] = math.sqrt(delta_sq[bucket]) / max(denom, 1e-12)
    return result


class VisionAblationCallback(TrainerCallback):
    """Log differential LRs, per-bucket grad norms, and Frobenius drift to W&B and JSONL.

    :param output_jsonl: Local append-only JSONL telemetry file path.
    :type output_jsonl: Path
    :param frob_every_steps: Step cadence for relative Frobenius movement calculation.
    :type frob_every_steps: int
    :param wandb_log_fn: Optional callable accepting ``(metrics_dict, step)``; defaults to
        ``wandb.log`` when an active W&B run is present.
    :type wandb_log_fn: Optional[Callable[[Dict[str, float], int], None]]
    :param torch_module: PyTorch module (injectable for CPU unit tests).
    :type torch_module: Any
    """

    def __init__(
        self,
        output_jsonl: Path,
        *,
        frob_every_steps: int = 25,
        wandb_log_fn: Optional[Callable[[Dict[str, float], int], None]] = None,
        torch_module: Any = torch,
    ) -> None:
        super().__init__()
        self.output_jsonl = Path(output_jsonl)
        self.frob_every_steps = int(frob_every_steps)
        self._wandb_log_fn = wandb_log_fn
        self._torch = torch_module
        self._initial_lora_snap: Optional[Dict[str, torch.Tensor]] = None
        self._latest_grad_norms: Dict[str, float] = {}

    def _emit(self, step: int, payload: Dict[str, float]) -> None:
        """Write metrics to local JSONL and forward to W&B when active.

        :param step: Current optimizer step.
        :type step: int
        :param payload: Flat dictionary of scalar float metrics.
        :type payload: Dict[str, float]
        """
        if not payload:
            return
        self.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        record = {"unix_time": time.time(), "step": int(step), "metrics": payload}
        with self.output_jsonl.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")

        if self._wandb_log_fn is not None:
            self._wandb_log_fn(payload, int(step))
            return

        import wandb

        if wandb.run is not None:
            wandb.log(payload, step=int(step))

    def on_train_begin(
        self, args: Any, state: Any, control: Any, model: Optional[nn.Module] = None, **kwargs: Any
    ) -> Any:
        """Capture initial LoRA parameter snapshot for step-0 drift baseline.

        :param args: Trainer arguments.
        :param state: Trainer state.
        :param control: Trainer control.
        :param model: Active model instance.
        :return: Unmodified ``control``.
        """
        if model is not None and self._initial_lora_snap is None:
            self._initial_lora_snap = snapshot_lora_initial_weights(model.named_parameters())
        return control

    def on_pre_optimizer_step(
        self, args: Any, state: Any, control: Any, model: Optional[nn.Module] = None, **kwargs: Any
    ) -> Any:
        """Capture per-bucket gradient norms immediately before gradients are zeroed.

        :param args: Trainer arguments.
        :param state: Trainer state.
        :param control: Trainer control.
        :param model: Active model instance.
        :return: Unmodified ``control``.
        """
        if model is not None:
            self._latest_grad_norms = compute_bucket_grad_norms(model.named_parameters())
        return control

    def on_step_end(
        self,
        args: Any,
        state: Any,
        control: Any,
        model: Optional[nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        **kwargs: Any,
    ) -> Any:
        """Emit telemetry on ``logging_steps``, ``frob_every_steps``, and the final step.

        :param args: Trainer arguments.
        :param state: Trainer state.
        :param control: Trainer control.
        :param model: Active model instance.
        :param optimizer: Active optimizer instance.
        :return: Unmodified ``control``.
        """
        step = int(state.global_step)
        log_every = max(1, int(getattr(args, "logging_steps", 10)))
        max_steps = int(getattr(args, "max_steps", 0))
        is_log_step = (step > 0 and step % log_every == 0) or (max_steps > 0 and step >= max_steps)
        is_frob_step = (step > 0 and step % self.frob_every_steps == 0) or (
            max_steps > 0 and step >= max_steps
        )
        if not is_log_step and not is_frob_step:
            return control

        metrics: Dict[str, float] = {}
        if is_log_step:
            if optimizer is not None:
                seen_buckets: set[str] = set()
                for grp in optimizer.param_groups:
                    bucket = grp.get("lr_bucket")
                    if bucket and bucket not in seen_buckets:
                        seen_buckets.add(bucket)
                        metrics[f"vision_ablation/lr/{bucket}"] = float(grp["lr"])
            for bucket, g_norm in self._latest_grad_norms.items():
                metrics[f"vision_ablation/grad_norm/{bucket}"] = float(g_norm)
            if self._torch.cuda.is_available():
                metrics["vision_ablation/vram_alloc_gb"] = (
                    self._torch.cuda.memory_allocated() / 1e9
                )
                metrics["vision_ablation/vram_reserved_gb"] = (
                    self._torch.cuda.memory_reserved() / 1e9
                )
                metrics["vision_ablation/vram_peak_alloc_gb"] = (
                    self._torch.cuda.max_memory_allocated() / 1e9
                )
                metrics["vision_ablation/vram_peak_reserved_gb"] = (
                    self._torch.cuda.max_memory_reserved() / 1e9
                )

        if is_frob_step and model is not None:
            frob = compute_bucket_rel_frobenius(model, self._initial_lora_snap)
            for bucket, val in frob.items():
                metrics[f"vision_ablation/rel_frob/{bucket}"] = float(val)

        self._emit(step, metrics)
        return control


class VramGuardCallback(TrainerCallback):
    """Protect a monitor-attached GPU by flushing cache and halting cleanly if VRAM exceeds cap.

    :param vram_cap_gb: Maximum safe allocated VRAM in gigabytes (e.g. ``25.0`` on a 32 GB R9700).
    :type vram_cap_gb: float
    :param hard_stop: If ``True``, trigger clean save-and-stop when allocated memory stays
        above ``vram_cap_gb`` even after ``empty_cache()``.
    :type hard_stop: bool
    :param torch_module: PyTorch module (injectable for CPU unit tests).
    :type torch_module: Any
    """

    def __init__(
        self,
        vram_cap_gb: float = 25.0,
        *,
        hard_stop: bool = True,
        torch_module: Any = torch,
    ) -> None:
        super().__init__()
        self.vram_cap_gb = float(vram_cap_gb)
        self.hard_stop = bool(hard_stop)
        self._torch = torch_module
        self.breached: bool = False
        self.breach_step: Optional[int] = None
        self.peak_alloc_gb: float = 0.0
        self.peak_driver_used_gb: Optional[float] = None

    def _flush(self) -> None:
        """Release cached allocator blocks to keep display VRAM headroom safe."""
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        """Check allocated VRAM after each optimizer step; flush and cleanly halt on breach.

        :param args: Trainer arguments.
        :param state: Trainer state.
        :param control: Trainer control object.
        :return: Updated ``control``.
        """
        if not self._torch.cuda.is_available():
            return control
        alloc_gb = float(self._torch.cuda.memory_allocated()) / 1e9
        reserved_gb = float(self._torch.cuda.memory_reserved()) / 1e9
        self.peak_alloc_gb = max(self.peak_alloc_gb, alloc_gb)

        # Proactively flush if reserved cache nears cap even when allocated is safe.
        if reserved_gb >= self.vram_cap_gb:
            self._flush()
            alloc_gb = float(self._torch.cuda.memory_allocated()) / 1e9

        used_gb = alloc_gb
        source = "allocated"
        if alloc_gb == 0 and reserved_gb == 0:
            # With the ROCm caching allocator disabled both PyTorch counters stay zero.
            free, total = self._torch.cuda.mem_get_info()
            used_gb = (total - free) / 1e9
            source = "driver-reported usage"
            self.peak_driver_used_gb = max(self.peak_driver_used_gb or 0.0, used_gb)
        if used_gb > self.vram_cap_gb:
            self.breached = True
            self.breach_step = int(state.global_step)
            msg = (
                f"VRAM guard triggered at step {state.global_step}: "
                f"{source} {used_gb:.2f} GB > cap {self.vram_cap_gb:.2f} GB"
            )
            print(f"VRAM GUARD: {msg}", flush=True)
            if self.hard_stop:
                control.should_save = True
                control.should_training_stop = True
        return control

    def on_evaluate(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        """Flush cached GPU blocks right after evaluation completes.

        :param args: Trainer arguments.
        :param state: Trainer state.
        :param control: Trainer control object.
        :return: Unmodified ``control``.
        """
        self._flush()
        return control

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        """Flush cached GPU blocks right after checkpoint serialization.

        :param args: Trainer arguments.
        :param state: Trainer state.
        :param control: Trainer control object.
        :return: Unmodified ``control``.
        """
        self._flush()
        return control
