"""Verifiable -CER GRPO (RLVR) post-training suite for Qwen3-VL-8B on ROCm.

Starts from the verified merged Arm 3 step-1222 checkpoint, freezes its upgraded
576M full-vision tower, attaches a fresh ``r=16`` LM LoRA policy, and directly
optimizes strict CER minus loop/collapse penalties using ``model.disable_adapter()``
as a zero-VRAM reference policy.
"""

from src.finetuning.qwen_hebrew.rocm.grpo.config import (
    ARM3_MERGED_REPO,
    ARM3_MERGED_REVISION,
    GrpoConfig,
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
    RolloutScore,
    compute_group_advantages,
    detect_repetition_loop,
    score_rollout,
)

__all__ = [
    "ARM3_MERGED_REPO",
    "ARM3_MERGED_REVISION",
    "GrpoConfig",
    "get_arm4_grpo_config",
    "grpo_rollout_loss",
    "schulman_k3_kl",
    "sequence_token_logprobs",
    "build_grpo_page_order",
    "classify_grpo_domain",
    "RolloutScore",
    "compute_group_advantages",
    "detect_repetition_loop",
    "score_rollout",
]
