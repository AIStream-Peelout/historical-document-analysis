"""Immutable pins and hyperparameters for Arm 4 (-CER GRPO on Arm 3 step 1222)."""

from dataclasses import dataclass
from typing import Dict, Tuple

from src.finetuning.qwen_hebrew.rocm.vision_ablation.config import (
    CANONICAL_LORA_ALPHA,
    CANONICAL_LORA_R,
    CANONICAL_MAX_PIX,
    CANONICAL_MAX_SEQ,
    CANONICAL_MIN_PIX,
    CANONICAL_ORDER_SEED,
    CANONICAL_PROCESSOR_REPO,
    WANDB_PROJECT,
)

ARM3_MERGED_REPO: str = "isaacmg/qwen3-vl-8b-hebrew-full-union-arm3-fullvis-rocm"
ARM3_MERGED_REVISION: str = "4b44cb2a9bbbd3ce648fa20389c0ab5fe7731fbc"


@dataclass(frozen=True)
class GrpoConfig:
    """Configuration for a verifiable ``-CER`` GRPO post-training run on ROCm.

    :param run_id: Short identifier (e.g. ``arm4_grpo_pilot``).
    :type run_id: str
    :param base_repo: Private Hugging Face merged 16-bit starting checkpoint (Arm 3 step 1222).
    :type base_repo: str
    :param base_revision: Pinned 40-character commit SHA of ``base_repo``.
    :type base_revision: str
    :param processor_repo: Repository providing the Qwen3-VL image processor.
    :type processor_repo: str
    :param min_pixels: Minimum image pixel budget (6.5 MP contract).
    :type min_pixels: int
    :param max_pixels: Maximum image pixel budget (7.0 MP contract).
    :type max_pixels: int
    :param max_seq_length: Maximum combined prompt + response token length.
    :type max_seq_length: int
    :param lora_r: Rank of the fresh LM-only GRPO LoRA adapter.
    :type lora_r: int
    :param lora_alpha: Alpha scaling of the fresh LM-only GRPO LoRA adapter.
    :type lora_alpha: int
    :param learning_rate: Peak learning rate for LM LoRA under cosine decay.
    :type learning_rate: float
    :param warmup_ratio: Fraction of ``max_steps`` used for linear LR warmup.
    :type warmup_ratio: float
    :param weight_decay: Weight decay applied to non-bias LoRA parameters.
    :type weight_decay: float
    :param max_grad_norm: Gradient clipping L2 norm ceiling.
    :type max_grad_norm: float
    :param kl_beta: Coefficient on the non-negative Schulman k3 KL penalty vs. frozen Arm 3.
    :type kl_beta: float
    :param clip_eps: PPO/GRPO ratio clipping epsilon.
    :type clip_eps: float
    :param group_size: Number of stochastic rollouts $G$ sampled per page.
    :type group_size: int
    :param pages_per_step: Number of active (non-skipped) pages accumulated per optimizer step.
    :type pages_per_step: int
    :param max_steps: Total GRPO optimizer steps.
    :type max_steps: int
    :param save_steps: Checkpoint save and Hub push cadence (in optimizer steps).
    :type save_steps: int
    :param temperature: Sampling temperature during rollout generation.
    :type temperature: float
    :param top_p: Nucleus sampling threshold during rollout generation.
    :type top_p: float
    :param repetition_penalty: Mild repetition penalty during rollout generation.
    :type repetition_penalty: float
    :param max_new_tokens_cap: Hard ceiling on generated tokens per rollout.
    :type max_new_tokens_cap: int
    :param min_target_chars: Minimum reference character length for pool inclusion.
    :type min_target_chars: int
    :param max_target_chars: Maximum reference character length for pool inclusion.
    :type max_target_chars: int
    :param max_best_rollout_cer: Online target-defect guard; skip page if best rollout CER exceeds this.
    :type max_best_rollout_cer: float
    :param min_reward_std: Minimum group reward standard deviation required for a policy update.
    :type min_reward_std: float
    :param seed: Deterministic RNG seed for page ordering and sampling.
    :type seed: int
    :param vram_cap_gb: Allocated VRAM ceiling in GB for the headless 32 GB R9700.
    :type vram_cap_gb: float
    :param ckpt_repo: Private Hugging Face checkpoint repo for GRPO adapters.
    :type ckpt_repo: str
    :param merged_repo: Private Hugging Face merged 16-bit repo for the final GRPO model.
    :type merged_repo: str
    :param output_dir: Local output directory name under ``work_root``.
    :type output_dir: str
    :param wandb_project: Weights & Biases project name.
    :type wandb_project: str
    :param wandb_run_name: Weights & Biases run name.
    :type wandb_run_name: str
    :param wandb_tags: Tags attached to the W&B run.
    :type wandb_tags: Tuple[str, ...]
    """

    run_id: str = "arm4_grpo_pilot"
    base_repo: str = ARM3_MERGED_REPO
    base_revision: str = ARM3_MERGED_REVISION
    processor_repo: str = CANONICAL_PROCESSOR_REPO
    min_pixels: int = CANONICAL_MIN_PIX
    max_pixels: int = CANONICAL_MAX_PIX
    max_seq_length: int = CANONICAL_MAX_SEQ
    lora_r: int = CANONICAL_LORA_R
    lora_alpha: int = CANONICAL_LORA_ALPHA
    learning_rate: float = 1e-5
    warmup_ratio: float = 0.10
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    kl_beta: float = 0.04
    clip_eps: float = 0.20
    group_size: int = 4
    pages_per_step: int = 4
    max_steps: int = 150
    save_steps: int = 50
    temperature: float = 0.7
    top_p: float = 0.95
    repetition_penalty: float = 1.05
    max_new_tokens_cap: int = 2400
    min_target_chars: int = 150
    max_target_chars: int = 3500
    max_best_rollout_cer: float = 0.45
    min_reward_std: float = 1e-4
    seed: int = CANONICAL_ORDER_SEED
    vram_cap_gb: float = 29.0
    ckpt_repo: str = "isaacmg/qwen3-vl-8b-hebrew-arm4-grpo-rocm-ckpt"
    merged_repo: str = "isaacmg/qwen3-vl-8b-hebrew-arm4-grpo-rocm"
    output_dir: str = "outputs_arm4_grpo_rocm"
    wandb_project: str = WANDB_PROJECT
    wandb_run_name: str = "genizah_arm4_grpo_rocm"
    wandb_tags: Tuple[str, ...] = (
        "rocm",
        "r9700",
        "headless",
        "arm4-grpo",
        "rlvr",
        "cer-reward",
        "from-arm3-step1222",
    )

    def domain_shares(self) -> Dict[str, float]:
        """Return target sampling shares across the three Cairo Genizah domains.

        :return: Mapping from domain key to target share summing to 1.0.
        :rtype: Dict[str, float]
        """
        return {
            "documentary": 0.60,
            "ktiv": 0.25,
            "arabic_genizah": 0.15,
        }


def get_arm4_grpo_config(
    *,
    max_steps: int = 150,
    group_size: int = 4,
    pages_per_step: int = 4,
    vram_cap_gb: float = 29.0,
) -> GrpoConfig:
    """Build a validated :class:`GrpoConfig` for Arm 4 on the headless 32 GB R9700.

    :param max_steps: Total optimizer steps (default 150).
    :type max_steps: int
    :param group_size: Number of rollouts per page (default 4).
    :type group_size: int
    :param pages_per_step: Active pages per optimizer update (default 4).
    :type pages_per_step: int
    :param vram_cap_gb: Safe allocated VRAM ceiling in GB (default 29.0).
    :type vram_cap_gb: float
    :return: Frozen GRPO configuration.
    :rtype: GrpoConfig
    :raises ValueError: If any numeric parameter is invalid.
    """
    if max_steps <= 0:
        raise ValueError(f"max_steps must be positive, got {max_steps}")
    if group_size < 2:
        raise ValueError(f"group_size must be >= 2 for group-relative advantages, got {group_size}")
    if pages_per_step <= 0:
        raise ValueError(f"pages_per_step must be positive, got {pages_per_step}")
    if vram_cap_gb <= 0:
        raise ValueError(f"vram_cap_gb must be positive, got {vram_cap_gb}")
    return GrpoConfig(
        max_steps=max_steps,
        group_size=group_size,
        pages_per_step=pages_per_step,
        vram_cap_gb=vram_cap_gb,
    )
