"""Immutable workload pins and arm configurations for the ROCm vision ablation."""

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

VisionMode = Literal["lora", "merger_full", "full_vision", "lm_highcap_merger"]
DatasetProfile = Literal["novel_v1", "full_union", "full_union_clean"]

# ── Immutable canonical novel-v1 pins (identical across all ablation arms) ────
CANONICAL_BASE_MODEL: str = "unsloth/qwen3-vl-8b-instruct-unsloth-bnb-4bit"
CANONICAL_BASE_REVISION: str = "b5b904c3fcdc7541adf2a2bb219b0ed95288c794"
CANONICAL_PROCESSOR_REPO: str = "unsloth/Qwen3-VL-8B-Instruct"

# Standalone merged BF16 Arm 3 step 1222 parent for Arm 5A high-capacity LM SFT.
ARM3_MERGED_REPO: str = "isaacmg/qwen3-vl-8b-hebrew-full-union-arm3-fullvis-rocm"
ARM3_MERGED_REVISION: str = "4b44cb2a9bbbd3ce648fa20389c0ab5fe7731fbc"

CANONICAL_DATASET_REPO: str = "isaacmg/genizah_novel_v1"
CANONICAL_DATASET_REVISION: str = "18fa0f8bb7eab4cea899a262de3647fe245ec4a7"
CANONICAL_TRAIN_PARQUET_SHA256: str = (
    "fe73dcbdfdb5e38a779b41bfb3e1c0bc7d513ad4e01046029840088e4573e9cf"
)
CANONICAL_VAL_PARQUET_SHA256: str = (
    "56b766a2205dfc04fb3051c0b541f74fbe9a15470f2ee609b37098f1defac0f6"
)
CANONICAL_ORDER_SHA256: str = (
    "cfb9a51ca43aea4b1f1eb3be5bfa8da0e303a96323164b7d8f06bacb06caead8"
)

CANONICAL_WARM_REPO: str = "isaacmg/qwen3-vl-8b-hebrew-v25a-ckpt"
CANONICAL_WARM_REVISION: str = "0a0e7e760f32ca19ea082a9266bfe54984d8c72d"
CANONICAL_WARM_STEP: int = 1200

CANONICAL_MAX_SEQ: int = 12288
CANONICAL_MIN_PIX: int = 6_500_000
CANONICAL_MAX_PIX: int = 7_000_000
CANONICAL_MAX_STEPS: int = 326
CANONICAL_BATCH_SIZE: int = 1
CANONICAL_GRAD_ACCUM: int = 8
CANONICAL_ORDER_SEED: int = 3407
CANONICAL_WARMUP_RATIO: float = 0.03
CANONICAL_WEIGHT_DECAY: float = 0.01
CANONICAL_LORA_R: int = 16
CANONICAL_LORA_ALPHA: int = 16
CANONICAL_MILESTONES: Tuple[int, ...] = (100, 200, 250, 326)

WANDB_PROJECT: str = "qwen-hebrew-finetune"

# Exact merger linear module suffixes in Qwen3-VL-8B (8 linear layers, 160.5M params).
MERGER_MODULE_SUFFIXES: Tuple[str, ...] = (
    "visual.merger.linear_fc1",
    "visual.merger.linear_fc2",
    "visual.deepstack_merger_list.0.linear_fc1",
    "visual.deepstack_merger_list.0.linear_fc2",
    "visual.deepstack_merger_list.1.linear_fc1",
    "visual.deepstack_merger_list.1.linear_fc2",
    "visual.deepstack_merger_list.2.linear_fc1",
    "visual.deepstack_merger_list.2.linear_fc2",
)


@dataclass(frozen=True)
class AblationArmConfig:
    """Configuration for a single controlled vision/merger ablation arm.

    :param arm_id: Short identifier (e.g. ``arm1_merger_full``).
    :type arm_id: str
    :param vision_mode: Vision tuning mode (``lora``, ``merger_full``, or ``full_vision``).
    :type vision_mode: VisionMode
    :param lm_lora_lr: Peak learning rate for language-model LoRA weights (also group 0 / trainer base LR).
    :type lm_lora_lr: float
    :param vision_lora_lr: Peak learning rate for vision-tower LoRA weights, or ``None`` when vision is full-weight.
    :type vision_lora_lr: Optional[float]
    :param vision_full_lr: Peak learning rate for full-weight vision encoder (``patch_embed``, ``pos_embed``, ViT blocks, norms), or ``None``.
    :type vision_full_lr: Optional[float]
    :param merger_lr: Peak learning rate for full-weight ``visual.merger`` and ``visual.deepstack_merger_list``, or ``None`` when frozen.
    :type merger_lr: Optional[float]
    :param weight_decay: Weight decay applied to non-bias, non-norm parameters.
    :type weight_decay: float
    :param lora_r: LoRA rank for adapted linear layers.
    :type lora_r: int
    :param lora_alpha: LoRA scaling alpha.
    :type lora_alpha: int
    :param ckpt_repo: Private Hugging Face checkpoint repository for this arm.
    :type ckpt_repo: str
    :param merged_repo: Private Hugging Face merged-model repository for this arm.
    :type merged_repo: str
    :param output_dir: Local trainer output directory name.
    :type output_dir: str
    :param wandb_run_name: Weights & Biases run name.
    :type wandb_run_name: str
    :param wandb_tags: Tags attached to the Weights & Biases run.
    :type wandb_tags: Tuple[str, ...]
    :param vram_cap_gb: Soft/hard VRAM safety cap in GB (default 25.0 GB for display-attached 32 GB R9700).
    :type vram_cap_gb: float
    :param frob_every_steps: Step cadence for logging relative Frobenius weight movement.
    :type frob_every_steps: int
    """

    arm_id: str
    vision_mode: VisionMode
    lm_lora_lr: float
    vision_lora_lr: Optional[float]
    vision_full_lr: Optional[float]
    merger_lr: Optional[float]
    weight_decay: float
    lora_r: int
    lora_alpha: int
    ckpt_repo: str
    merged_repo: str
    output_dir: str
    wandb_run_name: str
    wandb_tags: Tuple[str, ...]
    vram_cap_gb: float = 25.0
    frob_every_steps: int = 25
    dataset_profile: DatasetProfile = "novel_v1"
    max_steps: int = CANONICAL_MAX_STEPS
    warmup_ratio: float = CANONICAL_WARMUP_RATIO
    save_steps: int = 50
    eval_steps: int = 100
    milestones: Tuple[int, ...] = CANONICAL_MILESTONES
    base_model_repo: str = CANONICAL_BASE_MODEL
    base_model_revision: str = CANONICAL_BASE_REVISION
    use_warm_adapter: bool = True

    def lr_map(self) -> Dict[str, float]:
        """Return active LR bucket names mapped to their peak learning rates.

        :return: Mapping from bucket name to peak learning rate.
        :rtype: Dict[str, float]
        """
        mapping: Dict[str, float] = {"lm_lora": self.lm_lora_lr}
        if self.vision_lora_lr is not None:
            mapping["vision_lora"] = self.vision_lora_lr
        if self.vision_full_lr is not None:
            mapping["vision_full"] = self.vision_full_lr
        if self.merger_lr is not None:
            mapping["merger_full"] = self.merger_lr
        return mapping


def get_arm_config(
    vision_mode: VisionMode,
    *,
    vram_cap_gb: float = 25.0,
    frob_every_steps: int = 25,
) -> AblationArmConfig:
    """Build the canonical :class:`AblationArmConfig` for the requested vision mode.

    :param vision_mode: One of ``lora``, ``merger_full``, or ``full_vision``.
    :type vision_mode: VisionMode
    :param vram_cap_gb: VRAM safety ceiling in gigabytes for the monitor-attached GPU.
    :type vram_cap_gb: float
    :param frob_every_steps: Step cadence for relative Frobenius movement telemetry.
    :type frob_every_steps: int
    :return: Frozen arm configuration.
    :rtype: AblationArmConfig
    :raises ValueError: If ``vision_mode`` is unknown or ``vram_cap_gb`` is non-positive.
    """
    if vram_cap_gb <= 0:
        raise ValueError(f"vram_cap_gb must be positive, got {vram_cap_gb}")
    if frob_every_steps <= 0:
        raise ValueError(f"frob_every_steps must be positive, got {frob_every_steps}")

    if vision_mode == "lora":
        return AblationArmConfig(
            arm_id="arm0_lora_control",
            vision_mode="lora",
            lm_lora_lr=5e-5,
            vision_lora_lr=5e-5,
            vision_full_lr=None,
            merger_lr=None,
            weight_decay=CANONICAL_WEIGHT_DECAY,
            lora_r=CANONICAL_LORA_R,
            lora_alpha=CANONICAL_LORA_ALPHA,
            ckpt_repo="isaacmg/qwen3-vl-8b-hebrew-novel-v1-arm0-control-rocm-ckpt",
            merged_repo="isaacmg/qwen3-vl-8b-hebrew-novel-v1-arm0-control-rocm",
            output_dir="outputs_novel_v1_arm0_control_rocm",
            wandb_run_name="genizah_novel_v1_rocm_arm0_control",
            wandb_tags=("rocm", "r9700", "vision-ablation", "arm0-control", "novel-v1-data"),
            vram_cap_gb=vram_cap_gb,
            frob_every_steps=frob_every_steps,
        )

    if vision_mode == "merger_full":
        return AblationArmConfig(
            arm_id="arm1_merger_full",
            vision_mode="merger_full",
            lm_lora_lr=5e-5,
            vision_lora_lr=5e-5,
            vision_full_lr=None,
            merger_lr=1e-5,
            weight_decay=CANONICAL_WEIGHT_DECAY,
            lora_r=CANONICAL_LORA_R,
            lora_alpha=CANONICAL_LORA_ALPHA,
            ckpt_repo="isaacmg/qwen3-vl-8b-hebrew-novel-v1-arm1-merger-rocm-ckpt",
            merged_repo="isaacmg/qwen3-vl-8b-hebrew-novel-v1-arm1-merger-rocm",
            output_dir="outputs_novel_v1_arm1_merger_rocm",
            wandb_run_name="genizah_novel_v1_rocm_arm1_merger_full",
            wandb_tags=("rocm", "r9700", "vision-ablation", "arm1-merger-full", "diff-lr", "novel-v1-data"),
            vram_cap_gb=vram_cap_gb,
            frob_every_steps=frob_every_steps,
        )

    if vision_mode == "full_vision":
        return AblationArmConfig(
            arm_id="arm2_full_vision",
            vision_mode="full_vision",
            lm_lora_lr=5e-5,
            vision_lora_lr=None,
            vision_full_lr=1.5e-5,
            merger_lr=7.5e-6,
            weight_decay=CANONICAL_WEIGHT_DECAY,
            lora_r=CANONICAL_LORA_R,
            lora_alpha=CANONICAL_LORA_ALPHA,
            ckpt_repo="isaacmg/qwen3-vl-8b-hebrew-novel-v1-arm2-fullvis-rocm-ckpt",
            merged_repo="isaacmg/qwen3-vl-8b-hebrew-novel-v1-arm2-fullvis-rocm",
            output_dir="outputs_novel_v1_arm2_fullvis_rocm",
            wandb_run_name="genizah_novel_v1_rocm_arm2_full_vision",
            wandb_tags=("rocm", "r9700", "vision-ablation", "arm2-full-vision", "diff-lr", "novel-v1-data"),
            vram_cap_gb=vram_cap_gb,
            frob_every_steps=frob_every_steps,
        )

    raise ValueError(f"Unsupported vision_mode: {vision_mode!r}")


def get_full_union_arm_config(
    *,
    vram_cap_gb: float = 29.0,
    frob_every_steps: int = 25,
) -> AblationArmConfig:
    """Build Arm 3 (``full_vision`` on the 9,776-row deduplicated multi-domain union).

    Keeps the exact Arm-2 architecture (``v2.5a`` vision LoRA folded into bf16 + full 576M
    vision/merger stack + warm-started ``r=16`` LM LoRA) while applying the two schedule
    fixes learned from Arm 2's telemetry: 5% warmup (~62 steps) and a gentler ``1.0e-5``
    ViT peak LR over 1,222 exact single-pass steps (zero page repeats, full KTIV & Arabic
    coverage).

    :param vram_cap_gb: VRAM safety ceiling in GB (default ``29.0`` for headless 32 GB R9700).
    :type vram_cap_gb: float
    :param frob_every_steps: Step cadence for relative Frobenius movement telemetry.
    :type frob_every_steps: int
    :return: Frozen Arm 3 configuration.
    :rtype: AblationArmConfig
    :raises ValueError: If ``vram_cap_gb`` or ``frob_every_steps`` is non-positive.
    """
    if vram_cap_gb <= 0:
        raise ValueError(f"vram_cap_gb must be positive, got {vram_cap_gb}")
    if frob_every_steps <= 0:
        raise ValueError(f"frob_every_steps must be positive, got {frob_every_steps}")

    return AblationArmConfig(
        arm_id="arm3_full_vision_union",
        vision_mode="full_vision",
        lm_lora_lr=5e-5,
        vision_lora_lr=None,
        vision_full_lr=1.0e-5,
        merger_lr=7.5e-6,
        weight_decay=CANONICAL_WEIGHT_DECAY,
        lora_r=CANONICAL_LORA_R,
        lora_alpha=CANONICAL_LORA_ALPHA,
        ckpt_repo="isaacmg/qwen3-vl-8b-hebrew-full-union-arm3-fullvis-rocm-ckpt",
        merged_repo="isaacmg/qwen3-vl-8b-hebrew-full-union-arm3-fullvis-rocm",
        output_dir="outputs_full_union_arm3_fullvis_rocm",
        wandb_run_name="genizah_full_union_rocm_arm3_full_vision",
        wandb_tags=(
            "rocm",
            "r9700",
            "headless",
            "vision-ablation",
            "arm3-full-vision-union",
            "diff-lr",
            "full-union-9776",
        ),
        vram_cap_gb=vram_cap_gb,
        frob_every_steps=frob_every_steps,
        dataset_profile="full_union",
        max_steps=1222,
        warmup_ratio=0.05,
        save_steps=100,
        eval_steps=100,
        milestones=(400, 800, 1222),
    )


def get_arm5a_config(
    *,
    vram_cap_gb: float = 29.0,
    frob_every_steps: int = 25,
) -> AblationArmConfig:
    """Build Arm 5A (high-capacity ``r=128`` LM LoRA + full FP32 merger SFT from Arm 3 step 1222).

    Starts from standalone merged BF16 Arm 3 step 1222 (vision tower already full-union
    trained and held frozen), unlocks 8x more LM capacity (``r=128, alpha=128`` across all
    7 LM projections, ~344M params at ``3.0e-5``) plus all 8 cross-modal merger linears
    (160.5M params in FP32 at ``5.0e-6``), and trains one single pass (1,202 steps) over the
    hygiene-cleaned 9,618-row full union (``full_union_clean``).

    :param vram_cap_gb: VRAM safety ceiling in GB (default ``29.0`` for headless 32 GB R9700).
    :type vram_cap_gb: float
    :param frob_every_steps: Step cadence for relative Frobenius movement telemetry.
    :type frob_every_steps: int
    :return: Frozen Arm 5A configuration.
    :rtype: AblationArmConfig
    :raises ValueError: If ``vram_cap_gb`` or ``frob_every_steps`` is non-positive.
    """
    if vram_cap_gb <= 0:
        raise ValueError(f"vram_cap_gb must be positive, got {vram_cap_gb}")
    if frob_every_steps <= 0:
        raise ValueError(f"frob_every_steps must be positive, got {frob_every_steps}")

    return AblationArmConfig(
        arm_id="arm5a_highcap_lm_merger_union",
        vision_mode="lm_highcap_merger",
        lm_lora_lr=3.0e-5,
        vision_lora_lr=None,
        vision_full_lr=None,
        merger_lr=5.0e-6,
        weight_decay=CANONICAL_WEIGHT_DECAY,
        lora_r=128,
        lora_alpha=128,
        ckpt_repo="isaacmg/qwen3-vl-8b-hebrew-arm5a-highcap-lm-rocm-ckpt",
        merged_repo="isaacmg/qwen3-vl-8b-hebrew-arm5a-highcap-lm-rocm",
        output_dir="outputs_arm5a_highcap_lm_rocm",
        wandb_run_name="genizah_full_union_clean_rocm_arm5a_highcap_lm_merger",
        wandb_tags=(
            "rocm",
            "r9700",
            "headless",
            "arm5a-highcap-lm-sft",
            "lora-r128",
            "merger-full",
            "from-arm3-step1222",
            "full-union-clean",
        ),
        vram_cap_gb=vram_cap_gb,
        frob_every_steps=frob_every_steps,
        dataset_profile="full_union_clean",
        max_steps=1202,
        warmup_ratio=0.05,
        save_steps=100,
        eval_steps=100,
        milestones=(400, 800, 1202),
        base_model_repo=ARM3_MERGED_REPO,
        base_model_revision=ARM3_MERGED_REVISION,
        use_warm_adapter=False,
    )
