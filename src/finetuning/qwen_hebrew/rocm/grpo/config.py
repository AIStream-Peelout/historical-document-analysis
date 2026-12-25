"""Immutable pins and hyperparameters for Arm 4 (-CER GRPO on Arm 3 step 1222)."""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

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

    :param run_id: Short identifier (e.g. ``arm4_grpo_pilot`` or ``arm4b_grpo_dosed``).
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
    :param warmup_ratio: Fraction of total optimizer updates used for linear LR warmup.
    :type warmup_ratio: float
    :param weight_decay: Weight decay applied to non-bias LoRA parameters.
    :type weight_decay: float
    :param max_grad_norm: Gradient clipping L2 norm ceiling.
    :type max_grad_norm: float
    :param kl_beta: Coefficient on the non-negative Schulman k3 KL penalty vs. frozen Arm 3.
    :type kl_beta: float
    :param clip_eps: PPO/GRPO ratio clipping epsilon.
    :type clip_eps: float
    :param ppo_epochs: Number of policy optimization epochs per generated rollout batch.
    :type ppo_epochs: int
    :param batch_generate_group: When ``True``, generate all ``G`` rollouts in one batched
        ``num_return_sequences`` call with automatic OOM chunk fallback.
    :type batch_generate_group: bool
    :param max_kl_guard: Circuit-breaker mean KL threshold above which training stops early.
    :type max_kl_guard: float
    :param kl_guard_patience: Consecutive steps above ``max_kl_guard`` before triggering stop.
    :type kl_guard_patience: int
    :param unfreeze_merger: When ``True``, unfreeze all visual merger & deepstack merger leaf modules
        via PEFT ``modules_to_save`` in float32.
    :type unfreeze_merger: bool
    :param unfreeze_top_vit_blocks: Number of highest-index ViT blocks (e.g. top 6 of 27 -> blocks 21..26)
        to unfreeze via PEFT ``modules_to_save`` in float32 (``0`` freezes the entire ViT).
    :type unfreeze_top_vit_blocks: int
    :param merger_lr: Peak differential learning rate for unfrozen merger modules.
    :type merger_lr: float
    :param vision_lr: Peak differential learning rate for unfrozen top ViT blocks.
    :type vision_lr: float
    :param group_size: Number of stochastic rollouts ``G`` sampled per page.
    :type group_size: int
    :param pages_per_step: Number of active (non-skipped) pages accumulated per rollout step.
    :type pages_per_step: int
    :param max_steps: Total GRPO rollout steps (optimizer updates = ``max_steps * ppo_epochs``).
    :type max_steps: int
    :param save_steps: Checkpoint save and Hub push cadence (in rollout steps).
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
    ppo_epochs: int = 1
    batch_generate_group: bool = True
    max_kl_guard: float = 0.15
    kl_guard_patience: int = 3
    unfreeze_merger: bool = False
    unfreeze_top_vit_blocks: int = 0
    merger_lr: float = 5e-6
    vision_lr: float = 3e-6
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

    def has_visual_unfreeze(self) -> bool:
        """Return whether any visual or merger parameters are unfrozen in this run.

        :return: ``True`` if ``unfreeze_merger`` or ``unfreeze_top_vit_blocks > 0``.
        :rtype: bool
        """
        return bool(self.unfreeze_merger or self.unfreeze_top_vit_blocks > 0)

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


def _validate_grpo_params(
    *,
    max_steps: int,
    group_size: int,
    pages_per_step: int,
    vram_cap_gb: float,
    ppo_epochs: int,
    learning_rate: float,
    kl_beta: float,
    unfreeze_top_vit_blocks: int = 0,
    merger_lr: float = 5e-6,
    vision_lr: float = 3e-6,
    min_reward_std: float = 1e-4,
) -> None:
    """Validate numeric bounds shared across GRPO preset builders.

    :param max_steps: Total rollout steps.
    :type max_steps: int
    :param group_size: Rollouts per page.
    :type group_size: int
    :param pages_per_step: Active pages per step.
    :type pages_per_step: int
    :param vram_cap_gb: Safe VRAM ceiling in GB.
    :type vram_cap_gb: float
    :param ppo_epochs: Optimizer epochs per rollout batch.
    :type ppo_epochs: int
    :param learning_rate: Peak LM LoRA learning rate.
    :type learning_rate: float
    :param kl_beta: KL regularization weight.
    :type kl_beta: float
    :param unfreeze_top_vit_blocks: Count of top ViT blocks to unfreeze (``>= 0``).
    :type unfreeze_top_vit_blocks: int
    :param merger_lr: Peak differential learning rate for unfrozen merger modules.
    :type merger_lr: float
    :param vision_lr: Peak differential learning rate for unfrozen top ViT blocks.
    :type vision_lr: float
    :param min_reward_std: Minimum group reward standard deviation required for an update.
    :type min_reward_std: float
    :raises ValueError: If any parameter is out of range.
    """
    if max_steps <= 0:
        raise ValueError(f"max_steps must be positive, got {max_steps}")
    if group_size < 2:
        raise ValueError(f"group_size must be >= 2 for group-relative advantages, got {group_size}")
    if pages_per_step <= 0:
        raise ValueError(f"pages_per_step must be positive, got {pages_per_step}")
    if vram_cap_gb <= 0:
        raise ValueError(f"vram_cap_gb must be positive, got {vram_cap_gb}")
    if ppo_epochs <= 0:
        raise ValueError(f"ppo_epochs must be positive, got {ppo_epochs}")
    if learning_rate <= 0:
        raise ValueError(f"learning_rate must be positive, got {learning_rate}")
    if kl_beta < 0:
        raise ValueError(f"kl_beta must be non-negative, got {kl_beta}")
    if unfreeze_top_vit_blocks < 0:
        raise ValueError(f"unfreeze_top_vit_blocks must be >= 0, got {unfreeze_top_vit_blocks}")
    if merger_lr <= 0 or vision_lr <= 0:
        raise ValueError(f"merger_lr and vision_lr must be positive, got {merger_lr}, {vision_lr}")
    if min_reward_std < 0:
        raise ValueError(f"min_reward_std must be non-negative, got {min_reward_std}")


def get_arm4_grpo_config(
    *,
    max_steps: int = 150,
    group_size: int = 4,
    pages_per_step: int = 4,
    vram_cap_gb: float = 29.0,
    ppo_epochs: int = 1,
    learning_rate: float = 1e-5,
    kl_beta: float = 0.04,
    batch_generate_group: bool = True,
) -> GrpoConfig:
    """Build a validated :class:`GrpoConfig` for Arm 4a on the headless 32 GB R9700.

    :param max_steps: Total rollout steps (default 150).
    :type max_steps: int
    :param group_size: Number of rollouts per page (default 4).
    :type group_size: int
    :param pages_per_step: Active pages per rollout step (default 4).
    :type pages_per_step: int
    :param vram_cap_gb: Safe allocated VRAM ceiling in GB (default 29.0).
    :type vram_cap_gb: float
    :param ppo_epochs: Policy epochs per rollout batch (default 1).
    :type ppo_epochs: int
    :param learning_rate: Peak LM LoRA learning rate (default ``1e-5``).
    :type learning_rate: float
    :param kl_beta: Schulman k3 KL penalty weight (default ``0.04``).
    :type kl_beta: float
    :param batch_generate_group: Use batched ``num_return_sequences`` rollout generation.
    :type batch_generate_group: bool
    :return: Frozen GRPO configuration.
    :rtype: GrpoConfig
    :raises ValueError: If any numeric parameter is invalid.
    """
    _validate_grpo_params(
        max_steps=max_steps,
        group_size=group_size,
        pages_per_step=pages_per_step,
        vram_cap_gb=vram_cap_gb,
        ppo_epochs=ppo_epochs,
        learning_rate=learning_rate,
        kl_beta=kl_beta,
    )
    return GrpoConfig(
        max_steps=max_steps,
        group_size=group_size,
        pages_per_step=pages_per_step,
        vram_cap_gb=vram_cap_gb,
        ppo_epochs=ppo_epochs,
        learning_rate=learning_rate,
        kl_beta=kl_beta,
        batch_generate_group=batch_generate_group,
    )


def get_arm4b_grpo_config(
    *,
    max_steps: int = 250,
    group_size: int = 4,
    pages_per_step: int = 4,
    vram_cap_gb: float = 29.0,
    ppo_epochs: int = 2,
    learning_rate: float = 5e-5,
    kl_beta: float = 0.01,
    batch_generate_group: bool = True,
) -> GrpoConfig:
    """Build a properly dosed :class:`GrpoConfig` for Arm 4b on top of Arm 3 step 1222.

    Calibrated directly from Arm 4a's empirical audit (where ``lr=1e-5``, ``lora_alpha=16``,
    ``kl_beta=0.04``, and 150 single-epoch steps moved ``KL`` to only ``0.00034`` yet still
    beat Arm 3 on Dev-124, PGP-131, and Religious-140). Targets healthy ``KL ~ 0.005–0.025``
    via ``lr=5e-5``, ``lora_alpha=32`` (2x scaling), ``kl_beta=0.01``, ``ppo_epochs=2``
    (500 optimizer updates with active PPO clipping), and a ``max_kl_guard=0.15`` circuit breaker.

    :param max_steps: Total rollout steps (default 250 -> 500 optimizer updates at ``ppo_epochs=2``).
    :type max_steps: int
    :param group_size: Number of rollouts per page (default 4).
    :type group_size: int
    :param pages_per_step: Active pages per rollout step (default 4).
    :type pages_per_step: int
    :param vram_cap_gb: Safe allocated VRAM ceiling in GB (default 29.0).
    :type vram_cap_gb: float
    :param ppo_epochs: Policy epochs per rollout batch (default 2).
    :type ppo_epochs: int
    :param learning_rate: Peak LM LoRA learning rate (default ``5e-5``).
    :type learning_rate: float
    :param kl_beta: Schulman k3 KL penalty weight (default ``0.01``).
    :type kl_beta: float
    :param batch_generate_group: Use batched ``num_return_sequences`` rollout generation.
    :type batch_generate_group: bool
    :return: Frozen Arm 4b GRPO configuration.
    :rtype: GrpoConfig
    :raises ValueError: If any numeric parameter is invalid.
    """
    _validate_grpo_params(
        max_steps=max_steps,
        group_size=group_size,
        pages_per_step=pages_per_step,
        vram_cap_gb=vram_cap_gb,
        ppo_epochs=ppo_epochs,
        learning_rate=learning_rate,
        kl_beta=kl_beta,
    )
    return GrpoConfig(
        run_id="arm4b_grpo_dosed",
        lora_r=CANONICAL_LORA_R,
        lora_alpha=CANONICAL_LORA_R * 2,
        learning_rate=learning_rate,
        warmup_ratio=0.08,
        kl_beta=kl_beta,
        clip_eps=0.20,
        ppo_epochs=ppo_epochs,
        batch_generate_group=batch_generate_group,
        max_kl_guard=0.15,
        kl_guard_patience=3,
        group_size=group_size,
        pages_per_step=pages_per_step,
        max_steps=max_steps,
        save_steps=50,
        vram_cap_gb=vram_cap_gb,
        ckpt_repo="isaacmg/qwen3-vl-8b-hebrew-arm4b-grpo-rocm-ckpt",
        merged_repo="isaacmg/qwen3-vl-8b-hebrew-arm4b-grpo-rocm",
        output_dir="outputs_arm4b_grpo_rocm",
        wandb_run_name="genizah_arm4b_grpo_rocm",
        wandb_tags=(
            "rocm",
            "r9700",
            "headless",
            "arm4b-grpo",
            "rlvr",
            "cer-reward",
            "ppo2",
            "from-arm3-step1222",
        ),
    )


def get_arm4c_grpo_config(
    *,
    max_steps: int = 75,
    group_size: int = 4,
    pages_per_step: int = 4,
    vram_cap_gb: float = 29.0,
    ppo_epochs: int = 2,
    learning_rate: float = 3e-5,
    merger_lr: float = 5e-6,
    vision_lr: float = 3e-6,
    kl_beta: float = 0.025,
    unfreeze_merger: bool = True,
    unfreeze_top_vit_blocks: int = 6,
    min_reward_std: float = 0.02,
    batch_generate_group: bool = True,
) -> GrpoConfig:
    """Build a multimodal :class:`GrpoConfig` for Arm 4c on top of Arm 3 step 1222.

    Unlocks ~428M trainable parameters (10x Arm 4b): full visual mergers (160.5M, ``5e-6``),
    top 6 ViT blocks ``blocks.21..26`` (~95M, ``3e-6``), and rank-64 LM LoRA (~172M, ``3e-5``).
    Applies every lesson from Arm 4b step 50 vs. step 102: a shorter 75-step (150-update) cosine
    schedule decaying cleanly to 0 through the ``KL ~ 0.02–0.03`` sweet spot, stronger KL anchor
    (``kl_beta=0.025``), tighter KL circuit breaker (``max_kl_guard=0.06``), advantage noise floor
    (``min_reward_std=0.02``), and 15-step checkpoint cadence.

    :param max_steps: Total rollout steps (default 75 -> 150 PPO-2 updates).
    :type max_steps: int
    :param group_size: Number of rollouts per page (default 4).
    :type group_size: int
    :param pages_per_step: Active pages per rollout step (default 4).
    :type pages_per_step: int
    :param vram_cap_gb: Safe allocated VRAM ceiling in GB (default 29.0).
    :type vram_cap_gb: float
    :param ppo_epochs: Policy epochs per rollout batch (default 2).
    :type ppo_epochs: int
    :param learning_rate: Peak LM LoRA learning rate (default ``3e-5``).
    :type learning_rate: float
    :param merger_lr: Peak differential LR for unfrozen merger modules (default ``5e-6``).
    :type merger_lr: float
    :param vision_lr: Peak differential LR for unfrozen top ViT blocks (default ``3e-6``).
    :type vision_lr: float
    :param kl_beta: Schulman k3 KL penalty weight (default ``0.025``).
    :type kl_beta: float
    :param unfreeze_merger: Unfreeze all 12 visual/deepstack merger leaf modules (default ``True``).
    :type unfreeze_merger: bool
    :param unfreeze_top_vit_blocks: Number of top ViT blocks to unfreeze (default 6 -> blocks 21..26).
    :type unfreeze_top_vit_blocks: int
    :param min_reward_std: Minimum group reward std required to update (default ``0.02``).
    :type min_reward_std: float
    :param batch_generate_group: Use batched ``num_return_sequences`` rollout generation.
    :type batch_generate_group: bool
    :return: Frozen Arm 4c GRPO configuration.
    :rtype: GrpoConfig
    :raises ValueError: If any numeric parameter is invalid.
    """
    _validate_grpo_params(
        max_steps=max_steps,
        group_size=group_size,
        pages_per_step=pages_per_step,
        vram_cap_gb=vram_cap_gb,
        ppo_epochs=ppo_epochs,
        learning_rate=learning_rate,
        kl_beta=kl_beta,
        unfreeze_top_vit_blocks=unfreeze_top_vit_blocks,
        merger_lr=merger_lr,
        vision_lr=vision_lr,
        min_reward_std=min_reward_std,
    )
    return GrpoConfig(
        run_id="arm4c_grpo_multimodal",
        lora_r=64,
        lora_alpha=64,
        learning_rate=learning_rate,
        warmup_ratio=0.10,
        kl_beta=kl_beta,
        clip_eps=0.20,
        ppo_epochs=ppo_epochs,
        batch_generate_group=batch_generate_group,
        max_kl_guard=0.06,
        kl_guard_patience=3,
        unfreeze_merger=unfreeze_merger,
        unfreeze_top_vit_blocks=unfreeze_top_vit_blocks,
        merger_lr=merger_lr,
        vision_lr=vision_lr,
        min_reward_std=min_reward_std,
        group_size=group_size,
        pages_per_step=pages_per_step,
        max_steps=max_steps,
        save_steps=15,
        vram_cap_gb=vram_cap_gb,
        ckpt_repo="isaacmg/qwen3-vl-8b-hebrew-arm4c-grpo-rocm-ckpt",
        merged_repo="isaacmg/qwen3-vl-8b-hebrew-arm4c-grpo-rocm",
        output_dir="outputs_arm4c_grpo_rocm",
        wandb_run_name="genizah_arm4c_grpo_rocm",
        wandb_tags=(
            "rocm",
            "r9700",
            "headless",
            "arm4c-grpo",
            "multimodal-rlvr",
            "merger-full",
            "top6-vit",
            "lora-r64",
            "cer-reward",
            "ppo2",
            "from-arm3-step1222",
        ),
    )


def get_grpo_preset(
    preset: str,
    *,
    max_steps: Optional[int] = None,
    group_size: int = 4,
    pages_per_step: int = 4,
    vram_cap_gb: float = 29.0,
    ppo_epochs: Optional[int] = None,
    learning_rate: Optional[float] = None,
    kl_beta: Optional[float] = None,
    batch_generate_group: bool = True,
) -> GrpoConfig:
    """Resolve a named GRPO preset (``arm4``, ``arm4b``, or ``arm4c``) with optional CLI overrides.

    :param preset: Preset name (``"arm4"``, ``"arm4b"``, or ``"arm4c"``).
    :type preset: str
    :param max_steps: Optional override for rollout steps.
    :type max_steps: Optional[int]
    :param group_size: Number of rollouts per page.
    :type group_size: int
    :param pages_per_step: Active pages per rollout step.
    :type pages_per_step: int
    :param vram_cap_gb: Safe allocated VRAM ceiling in GB.
    :type vram_cap_gb: float
    :param ppo_epochs: Optional override for policy epochs per rollout batch.
    :type ppo_epochs: Optional[int]
    :param learning_rate: Optional override for peak LM LoRA learning rate.
    :type learning_rate: Optional[float]
    :param kl_beta: Optional override for KL penalty weight.
    :type kl_beta: Optional[float]
    :param batch_generate_group: Enable batched ``num_return_sequences`` generation.
    :type batch_generate_group: bool
    :return: Frozen :class:`GrpoConfig`.
    :rtype: GrpoConfig
    :raises ValueError: If ``preset`` is unknown or any parameter is invalid.
    """
    if preset == "arm4":
        return get_arm4_grpo_config(
            max_steps=150 if max_steps is None else max_steps,
            group_size=group_size,
            pages_per_step=pages_per_step,
            vram_cap_gb=vram_cap_gb,
            ppo_epochs=1 if ppo_epochs is None else ppo_epochs,
            learning_rate=1e-5 if learning_rate is None else learning_rate,
            kl_beta=0.04 if kl_beta is None else kl_beta,
            batch_generate_group=batch_generate_group,
        )
    if preset == "arm4b":
        return get_arm4b_grpo_config(
            max_steps=250 if max_steps is None else max_steps,
            group_size=group_size,
            pages_per_step=pages_per_step,
            vram_cap_gb=vram_cap_gb,
            ppo_epochs=2 if ppo_epochs is None else ppo_epochs,
            learning_rate=5e-5 if learning_rate is None else learning_rate,
            kl_beta=0.01 if kl_beta is None else kl_beta,
            batch_generate_group=batch_generate_group,
        )
    if preset == "arm4c":
        return get_arm4c_grpo_config(
            max_steps=75 if max_steps is None else max_steps,
            group_size=group_size,
            pages_per_step=pages_per_step,
            vram_cap_gb=vram_cap_gb,
            ppo_epochs=2 if ppo_epochs is None else ppo_epochs,
            learning_rate=3e-5 if learning_rate is None else learning_rate,
            kl_beta=0.025 if kl_beta is None else kl_beta,
            batch_generate_group=batch_generate_group,
        )
    raise ValueError(f"Unknown GRPO preset {preset!r}; expected 'arm4', 'arm4b', or 'arm4c'")
