"""Controlled ROCm multimodal vision/merger ablation suite for Qwen3-VL-8B.

Implements a single-variable research harness on top of the immutable
``genizah_novel_v1`` workload (``v2.5a`` step-1200 warm start, 2,608 rows,
326 optimizer steps) to isolate the contribution of:

* **Arm 1 (``merger_full``)**: Unfreezing ``visual.merger`` and
  ``visual.deepstack_merger_list`` (160.5M parameters) with a decoupled
  differential learning rate (``1e-5`` vs. ``5e-5`` for LoRA).
* **Arm 2 (``full_vision``)**: Folding ``v2.5a``'s vision LoRA into the bf16
  vision encoder and unfreezing the entire 576M vision stack
  (``patch_embed``, ``pos_embed``, 27 ViT blocks, norms, and all mergers)
  under differential learning rates (``1.5e-5`` ViT, ``7.5e-6`` mergers,
  ``5e-5`` LM LoRA).
"""

from src.finetuning.qwen_hebrew.rocm.vision_ablation.config import (
    CANONICAL_DATASET_REPO,
    CANONICAL_DATASET_REVISION,
    CANONICAL_ORDER_SEED,
    CANONICAL_ORDER_SHA256,
    CANONICAL_TRAIN_PARQUET_SHA256,
    CANONICAL_VAL_PARQUET_SHA256,
    CANONICAL_WARM_REPO,
    CANONICAL_WARM_REVISION,
    CANONICAL_WARM_STEP,
    MERGER_MODULE_SUFFIXES,
    AblationArmConfig,
    DatasetProfile,
    VisionMode,
    get_arm_config,
    get_full_union_arm_config,
)
from src.finetuning.qwen_hebrew.rocm.vision_ablation.union_dataset import (
    CANONICAL_UNION_SOURCES,
    TRANSCRIPTION_TASK_PRIORITY,
    DatasetSourceSpec,
    UnionImagesOnceDataset,
    deduplicate_union_rows,
    prepare_full_union_dataset,
)
from src.finetuning.qwen_hebrew.rocm.vision_ablation.param_groups import (
    build_optimizer_param_groups,
    classify_lr_bucket,
    classify_vision_bucket,
    collect_leaf_visual_module_names,
    fold_vision_lora_into_base,
    partition_warm_adapter_state_dict,
    verify_param_group_lrs,
)
from src.finetuning.qwen_hebrew.rocm.vision_ablation.telemetry import (
    VisionAblationCallback,
    VramGuardCallback,
    compute_bucket_grad_norms,
    compute_bucket_rel_frobenius,
)

__all__ = [
    "CANONICAL_DATASET_REPO",
    "CANONICAL_DATASET_REVISION",
    "CANONICAL_ORDER_SEED",
    "CANONICAL_ORDER_SHA256",
    "CANONICAL_TRAIN_PARQUET_SHA256",
    "CANONICAL_VAL_PARQUET_SHA256",
    "CANONICAL_WARM_REPO",
    "CANONICAL_WARM_REVISION",
    "CANONICAL_WARM_STEP",
    "MERGER_MODULE_SUFFIXES",
    "AblationArmConfig",
    "VisionMode",
    "get_arm_config",
    "build_optimizer_param_groups",
    "classify_lr_bucket",
    "classify_vision_bucket",
    "collect_leaf_visual_module_names",
    "fold_vision_lora_into_base",
    "partition_warm_adapter_state_dict",
    "verify_param_group_lrs",
    "VisionAblationCallback",
    "VramGuardCallback",
    "compute_bucket_grad_norms",
    "compute_bucket_rel_frobenius",
]
