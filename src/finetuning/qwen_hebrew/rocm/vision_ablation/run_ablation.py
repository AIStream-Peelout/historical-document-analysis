"""End-to-end ROCm CLI runner for the controlled Qwen3-VL-8B vision/merger ablation.

Runs a single arm (``lora``, ``merger_full``, or ``full_vision``) on the immutable
``isaacmg/genizah_novel_v1`` workload starting from ``v2.5a`` step 1200, with:

* Differential learning rates per component (LM LoRA, ViT, and Merger/DeepStack)
* Live per-layer gradient-norm, relative Frobenius drift, and VRAM telemetry to W&B
* 25 GB VRAM safety guard for display-attached 32 GB Radeon AI PRO R9700
* Hard creation, gradient-flow, dataloader, resume, and post-merge weight-movement gates
* Exact deterministic row order and checkpoint resume via ``train_session.py``
"""

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import re
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Keep HIP allocator fragmentation low on the 32 GB monitor-attached R9700.
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from datasets import Image as HFImage
from huggingface_hub import HfApi, login, snapshot_download
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import SequentialSampler
from transformers import AutoImageProcessor, TrainerCallback

from src.finetuning.qwen_hebrew.rocm.novel_v1.benchmark_observer import (
    BenchmarkObserver,
    json_hash,
)
from src.finetuning.qwen_hebrew.rocm.vision_ablation.config import (
    CANONICAL_BASE_MODEL,
    CANONICAL_BASE_REVISION,
    CANONICAL_BATCH_SIZE,
    CANONICAL_DATASET_REPO,
    CANONICAL_DATASET_REVISION,
    CANONICAL_GRAD_ACCUM,
    CANONICAL_MAX_PIX,
    CANONICAL_MAX_SEQ,
    CANONICAL_MAX_STEPS,
    CANONICAL_MILESTONES,
    CANONICAL_MIN_PIX,
    CANONICAL_ORDER_SEED,
    CANONICAL_ORDER_SHA256,
    CANONICAL_PROCESSOR_REPO,
    CANONICAL_TRAIN_PARQUET_SHA256,
    CANONICAL_VAL_PARQUET_SHA256,
    CANONICAL_WARM_REPO,
    CANONICAL_WARM_REVISION,
    CANONICAL_WARM_STEP,
    CANONICAL_WARMUP_RATIO,
    WANDB_PROJECT,
    AblationArmConfig,
    DatasetProfile,
    VisionMode,
    get_arm_config,
    get_arm5a_config,
    get_full_union_arm_config,
)
from src.finetuning.qwen_hebrew.rocm.vision_ablation.union_dataset import (
    prepare_full_union_dataset,
)
from src.finetuning.qwen_hebrew.rocm.vision_ablation.param_groups import (
    collect_leaf_visual_module_names,
    fold_vision_lora_into_base,
    is_visual_param,
    partition_warm_adapter_state_dict,
    verify_param_group_lrs,
)
from src.finetuning.qwen_hebrew.rocm.vision_ablation.telemetry import (
    VisionAblationCallback,
    VramGuardCallback,
)
from src.finetuning.qwen_hebrew.rocm.vision_ablation.trainer import (
    LossAlarmCallback,
    WarmStartWatchCallback,
    cast_full_weights_to_float32,
    cast_hidden_states_to_autocast_dtype,
    full_weight_dtype_problems,
    make_differential_lr_trainer_class,
    resolve_merger_module_names,
    seed_modules_to_save_identity,
    sync_full_weights_to_merged,
    verify_creation_gate,
    verify_grad_flow_gate,
    verify_shipped_movement_gate,
)
from src.finetuning.qwen_hebrew.train_session import (
    TimeBudgetCallback,
    build_session_plan,
    checkpoint_step,
    cosine_warmup_lr,
    diff_session_plan,
    epochs_for,
    local_checkpoints,
    materialize_order,
    may_retry,
    newest_complete_checkpoint,
    remaining_rows,
    resume_problems,
)

META_KEY: bytes = b"images_once"
SHA_COLUMN: str = "image_sha1"
_HE_RE = re.compile(r"[\u05d0-\u05ea]")
_AR_RE = re.compile(r"[\u0621-\u064a]")
_AR_MARKS_RE = re.compile(r"[\u0640\u064b-\u065f\u0670]")


class ImagesOnceDataset(TorchDataset):
    """Map-style dataset storing each JPEG once on disk and decoding lazily on fetch.

    :param rows_parquet: Path to ``train.parquet`` or ``val.parquet``.
    :type rows_parquet: Path
    :param images_dir: Directory containing ``<image_sha1>.jpg`` files.
    :type images_dir: Path
    """

    def __init__(self, rows_parquet: Path, images_dir: Path) -> None:
        table = pq.read_table(rows_parquet)
        meta = json.loads(table.schema.metadata[META_KEY])
        self.images_dir = Path(images_dir)
        self.columns: List[str] = list(meta["columns"])
        self.image_column: str = str(meta["image_column"])
        self._decoder = HFImage(mode=meta["image_mode"])
        self._table = table.combine_chunks()
        missing = [
            s for s in pc.unique(table[SHA_COLUMN]).to_pylist()
            if not self.image_path(s).exists()
        ]
        assert not missing, f"{len(missing)} images missing under {images_dir}, e.g. {missing[0]}.jpg"

    def __len__(self) -> int:
        """Return total number of rows in the parquet split.

        :return: Row count.
        :rtype: int
        """
        return self._table.num_rows

    def image_path(self, sha1: str) -> Path:
        """Resolve a JPEG path from its SHA1 digest.

        :param sha1: Image SHA1 hex string.
        :type sha1: str
        :return: Path to the JPEG file.
        :rtype: Path
        """
        return self.images_dir / f"{sha1}.jpg"

    def load_image(self, sha1: str) -> Any:
        """Decode a single JPEG through Hugging Face's image decoder.

        :param sha1: Image SHA1 hex string.
        :type sha1: str
        :return: Decoded PIL image.
        """
        return self._decoder.decode_example(
            {"path": None, "bytes": self.image_path(sha1).read_bytes()}
        )

    def column(self, name: str) -> List[Any]:
        """Return an Arrow column as a Python list without decoding images.

        :param name: Column name.
        :type name: str
        :return: List of column values.
        :rtype: List[Any]
        """
        return self._table[name].to_pylist()

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Fetch and decode one dataset row.

        :param idx: Row index.
        :type idx: int
        :return: Dictionary matching the canonical ``genizah_novel_v1`` schema.
        :rtype: Dict[str, Any]
        """
        n = len(self)
        if not -n <= idx < n:
            raise IndexError(f"row {idx} out of range for {n} rows")
        row = self._table.slice(idx % n, 1).to_pylist()[0]
        return {
            c: (self.load_image(row[SHA_COLUMN]) if c == self.image_column else row[c])
            for c in self.columns
        }


class OrderedSubset(TorchDataset):
    """Dataset view exposing rows in an explicit deterministic index order.

    :param base: Underlying map-style dataset.
    :type base: TorchDataset
    :param indices: Ordered sequence of row indices.
    :type indices: List[int]
    """

    def __init__(self, base: TorchDataset, indices: List[int]) -> None:
        self.base = base
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Any:
        return self.base[self.indices[idx]]


class RecordingDataset(TorchDataset):
    """Wrapper recording fetched indices for the prepared-dataloader integrity gate.

    :param dataset: Underlying dataset.
    :type dataset: TorchDataset
    """

    def __init__(self, dataset: TorchDataset) -> None:
        self.dataset = dataset
        self.seen: List[int] = []

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Any:
        self.seen.append(int(idx))
        return self.dataset[idx]


def sha256_file(path: Path) -> str:
    """Compute hex SHA256 digest of a file on disk.

    :param path: File path.
    :type path: Path
    :return: Lowercase SHA256 hex digest.
    :rtype: str
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def detect_script(text: str) -> str:
    """Classify transcription text by dominant Hebrew vs. Arabic script characters.

    :param text: Transcription target string.
    :type text: str
    :return: One of ``hebrew``, ``arabic``, ``mixed``, or ``none``.
    :rtype: str
    """
    n_he = len(_HE_RE.findall(text))
    n_ar = len(_AR_RE.findall(text))
    if n_he == 0 and n_ar == 0:
        return "none"
    if n_ar == 0:
        return "hebrew"
    if n_he == 0:
        return "arabic"
    return "arabic" if n_ar >= 4 * n_he else ("hebrew" if n_he >= 4 * n_ar else "mixed")


def to_conversation(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Format one dataset row into the canonical Qwen3-VL chat structure.

    :param sample: Dataset row containing ``image``, ``question``, and ``answer``.
    :type sample: Dict[str, Any]
    :return: Conversation dictionary for ``UnslothVisionDataCollator``.
    :rtype: Dict[str, Any]
    """
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": sample["image"]},
                    {"type": "text", "text": sample["question"]},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": sample["answer"]}],
            },
        ]
    }


def prepare_canonical_dataset(work_root: Path) -> Tuple[Path, ImagesOnceDataset, ImagesOnceDataset, Dict[str, Any]]:
    """Download, unpack, and hash-verify the immutable ``genizah_novel_v1`` dataset.

    :param work_root: Local working directory root (e.g. ``~/genizah_work``).
    :type work_root: Path
    :return: Tuple ``(data_dir, train_ds, val_ds, mixture_json)``.
    :rtype: Tuple[Path, ImagesOnceDataset, ImagesOnceDataset, Dict[str, Any]]
    """
    local_dir = work_root / "genizah_novel_v1"
    data_dir = Path(
        snapshot_download(
            CANONICAL_DATASET_REPO,
            repo_type="dataset",
            revision=CANONICAL_DATASET_REVISION,
            local_dir=str(local_dir),
            allow_patterns=["rows/*", "*.json", "README.md", "images*.tar"],
        )
    )

    train_pq = data_dir / "rows" / "train.parquet"
    val_pq = data_dir / "rows" / "val.parquet"
    train_sha = sha256_file(train_pq)
    val_sha = sha256_file(val_pq)
    assert train_sha == CANONICAL_TRAIN_PARQUET_SHA256, (
        f"train.parquet SHA256 mismatch: {train_sha} != {CANONICAL_TRAIN_PARQUET_SHA256}"
    )
    assert val_sha == CANONICAL_VAL_PARQUET_SHA256, (
        f"val.parquet SHA256 mismatch: {val_sha} != {CANONICAL_VAL_PARQUET_SHA256}"
    )

    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    expected_images = sum(s["unique_images"] for s in manifest["splits"].values())
    images_dir = data_dir / "images"
    have_images = len(list(images_dir.glob("*.jpg"))) if images_dir.is_dir() else 0
    if have_images < expected_images:
        for tar_path in sorted(data_dir.glob("images*.tar")):
            with tarfile.open(tar_path) as tf:
                tf.extractall(data_dir, filter="data")
            tar_path.unlink()
        have_images = len(list(images_dir.glob("*.jpg")))
    assert have_images >= expected_images, f"images ready {have_images} < expected {expected_images}"

    train_ds = ImagesOnceDataset(train_pq, images_dir)
    val_ds = ImagesOnceDataset(val_pq, images_dir)
    for split_name, ds in (("train", train_ds), ("val", val_ds)):
        answers = ds.column("answer")
        assert all(a.strip() for a in answers), f"{split_name}: empty answer"
        assert not any(_AR_MARKS_RE.search(a) for a in answers), f"{split_name}: unexpected diacritics"
        assert not any("`" in a for a in answers), f"{split_name}: unexpected backtick"

    mix = json.loads((data_dir / "mixture.json").read_text(encoding="utf-8"))
    scripts = Counter(detect_script(a) for a in train_ds.column("answer"))
    print(
        f"dataset OK: train={len(train_ds)} val={len(val_ds)} images={have_images} scripts={dict(scripts)}",
        flush=True,
    )
    return data_dir, train_ds, val_ds, mix


def training_autocast() -> Any:
    """Return the mixed-precision context ``Trainer`` uses, for gates that call the model directly.

    Full-weight layers are stored in float32 while their inputs are bf16, so a forward pass
    outside autocast would fail with a dtype mismatch.

    :return: Autocast context manager.
    :rtype: Any
    """
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def build_model_and_tokenizer(
    config: AblationArmConfig,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Load base Qwen3-VL-8B, apply warm-start ``v2.5a`` weights, and configure ``config.vision_mode``.

    :param config: Active ablation arm configuration.
    :type config: AblationArmConfig
    :return: Tuple ``(model, tokenizer, model_setup_info)``.
    :rtype: Tuple[Any, Any, Dict[str, Any]]
    """
    from unsloth import FastVisionModel
    from unsloth_zoo.peft_utils import get_peft_regex

    model, tokenizer = FastVisionModel.from_pretrained(
        config.base_model_repo,
        revision=config.base_model_revision,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
        max_seq_length=CANONICAL_MAX_SEQ,
    )
    resolved_base_rev = getattr(model.config, "_commit_hash", None)
    if resolved_base_rev is not None:
        assert resolved_base_rev == config.base_model_revision, (
            f"Base model revision drifted: {resolved_base_rev} != {config.base_model_revision}"
        )

    setup_info: Dict[str, Any] = {
        "base_model_repo": config.base_model_repo,
        "resolved_base_revision": resolved_base_rev,
        "use_warm_adapter": config.use_warm_adapter,
        "warm_step": None,
        "folded_vision_lora_count": 0,
    }

    if config.vision_mode == "lm_highcap_merger":
        assert not config.use_warm_adapter, (
            "lm_highcap_merger expects a standalone merged parent (use_warm_adapter=False)"
        )
        merger_modules = resolve_merger_module_names(model)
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
            modules_to_save=merger_modules,
            finetune_vision_layers=False,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            random_state=CANONICAL_ORDER_SEED,
        )
        setup_info["modules_to_save_count"] = len(merger_modules)
        setup_info["seeded_identity_tensors"] = 0
        setup_info["unexpected_warm_keys"] = 0
    else:
        # Download warm-start v2.5a step-1200 adapter weights.
        warm_local = Path(
            snapshot_download(
                CANONICAL_WARM_REPO,
                revision=CANONICAL_WARM_REVISION,
                allow_patterns=[
                    "last-checkpoint/adapter_model.safetensors",
                    "last-checkpoint/trainer_state.json",
                ],
            )
        )
        warm_step = int(
            json.loads((warm_local / "last-checkpoint" / "trainer_state.json").read_text())["global_step"]
        )
        assert warm_step == CANONICAL_WARM_STEP, (
            f"Warm start step mismatch: {warm_step} != {CANONICAL_WARM_STEP}"
        )
        warm_sd = load_file(str(warm_local / "last-checkpoint" / "adapter_model.safetensors"))
        vis_lora_sd, lang_lora_sd = partition_warm_adapter_state_dict(warm_sd)
        setup_info["warm_step"] = warm_step

        if config.vision_mode == "full_vision":
            # Fold v2.5a's 108 vision LoRAs directly into the bf16 base vision tower first.
            folded = fold_vision_lora_into_base(
                model,
                vis_lora_sd,
                lora_r=config.lora_r,
                lora_alpha=config.lora_alpha,
                expected_pairs=108,
            )
            setup_info["folded_vision_lora_count"] = len(folded)
            setup_info["folded_vision_median_rel_delta"] = float(
                sorted(folded.values())[len(folded) // 2]
            )
            leaf_visual_modules = collect_leaf_visual_module_names(model)
            # Ensure all visual leaf modules are unquantized bf16/float tensors before wrapping.
            for mod_name, mod in model.named_modules():
                if not is_visual_param(f"{mod_name}.weight"):
                    continue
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
                modules_to_save=leaf_visual_modules,
                finetune_vision_layers=False,
                finetune_language_layers=True,
                finetune_attention_modules=True,
                finetune_mlp_modules=True,
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=0.0,
                bias="none",
                random_state=CANONICAL_ORDER_SEED,
            )
            load_sd: Dict[str, torch.Tensor] = dict(lang_lora_sd)
            seeded = seed_modules_to_save_identity(model, load_sd)
            missing = set_peft_model_state_dict(model, load_sd)
            setup_info["modules_to_save_count"] = len(leaf_visual_modules)
            setup_info["seeded_identity_tensors"] = seeded
            setup_info["unexpected_warm_keys"] = len(getattr(missing, "unexpected_keys", []))
        else:
            modules_to_save = (
                resolve_merger_module_names(model) if config.vision_mode == "merger_full" else None
            )
            base_regex = get_peft_regex(
                model,
                finetune_vision_layers=True,
                finetune_language_layers=True,
                finetune_attention_modules=True,
                finetune_mlp_modules=True,
            )
            model = FastVisionModel.get_peft_model(
                model,
                target_modules=base_regex,
                modules_to_save=modules_to_save,
                finetune_vision_layers=True,
                finetune_language_layers=True,
                finetune_attention_modules=True,
                finetune_mlp_modules=True,
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=0.0,
                bias="none",
                random_state=CANONICAL_ORDER_SEED,
            )
            load_sd = dict(warm_sd)
            seeded = seed_modules_to_save_identity(model, load_sd)
            missing = set_peft_model_state_dict(model, load_sd)
            setup_info["modules_to_save_count"] = len(modules_to_save or [])
            setup_info["seeded_identity_tensors"] = seeded
            setup_info["unexpected_warm_keys"] = len(getattr(missing, "unexpected_keys", []))

    # Verify exact step-0 identity on every modules_to_save wrapper.
    for mod_name, mod in model.named_modules():
        if hasattr(mod, "modules_to_save") and hasattr(mod, "original_module"):
            cur_w = getattr(mod.modules_to_save["default"], "weight", None)
            orig_w = getattr(mod.original_module, "weight", None)
            if cur_w is not None and orig_w is not None:
                assert torch.allclose(cur_w.detach().float(), orig_w.detach().float()), (
                    f"modules_to_save clone {mod_name} drifted from step-0 identity"
                )

    # Train the full-weight copies in float32 (bf16 rounds most of their updates away) while
    # the forward pass, including the vision residual stream, still computes in bf16.
    setup_info["float32_full_weight_tensors"] = cast_full_weights_to_float32(model)
    first_block = next(
        mod for name, mod in model.named_modules() if name.endswith("visual.blocks.0")
    )
    first_block.register_forward_pre_hook(cast_hidden_states_to_autocast_dtype)

    # Guarantee vision forward outputs carry requires_grad under gradient checkpointing
    # when ViT blocks themselves have trainable weights (unnecessary when ViT is frozen).
    if config.vision_mode != "lm_highcap_merger":
        def _vision_embeds_require_grad(module: Any, inputs: Any, output: Any) -> Any:
            if torch.is_grad_enabled() and isinstance(output, torch.Tensor) and not output.requires_grad:
                output.requires_grad_(True)
            return output

        patch_embed = next(
            mod for name, mod in model.named_modules() if name.endswith("visual.patch_embed")
        )
        patch_embed.register_forward_hook(_vision_embeds_require_grad)

    tokenizer.image_processor = AutoImageProcessor.from_pretrained(
        CANONICAL_PROCESSOR_REPO,
        min_pixels=CANONICAL_MIN_PIX,
        max_pixels=CANONICAL_MAX_PIX,
    )

    creation_counts = verify_creation_gate(model, config)
    setup_info["creation_counts"] = creation_counts
    setup_info["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"model OK ({config.arm_id}): trainable={setup_info['trainable_params'] / 1e6:.2f}M "
        f"counts={creation_counts}",
        flush=True,
    )
    return model, tokenizer, setup_info


def make_sft_config(sft_config_cls: type, **kwargs: Any) -> Any:
    """Instantiate ``SFTConfig`` cleanly across TRL signature variants.

    :param sft_config_cls: ``trl.SFTConfig`` class.
    :type sft_config_cls: type
    :param kwargs: Configuration keyword arguments.
    :return: Configured ``SFTConfig`` instance.
    """
    params = inspect.signature(sft_config_cls.__init__).parameters
    if "max_seq_length" in kwargs and "max_seq_length" not in params:
        kwargs["max_length"] = kwargs.pop("max_seq_length")
    dropped = {k: kwargs.pop(k) for k in list(kwargs) if k not in params}
    if dropped:
        print(f"dropped unsupported SFTConfig kwargs: {sorted(dropped)}", flush=True)
    return sft_config_cls(**kwargs)


def run_dataloader_gate(
    trainer: Any,
    model: Any,
    collator: Any,
    train_ds: ImagesOnceDataset,
) -> None:
    """Verify prepared train/eval dataloaders preserve full page-res pixel patches and loss parity.

    :param trainer: Configured ``DifferentialLRSFTTrainer``.
    :param model: Active model.
    :param collator: ``UnslothVisionDataCollator``.
    :param train_ds: Training dataset.
    """
    assert trainer.args.accelerator_config.dispatch_batches is False, (
        "dispatch_batches=False did not reach trainer"
    )
    rec = RecordingDataset(train_ds)
    trainer.train_dataset = rec
    saved_workers = trainer.args.dataloader_num_workers
    trainer.args.dataloader_num_workers = 0

    dl = trainer.get_train_dataloader()
    assert "Dispatcher" not in type(dl).__name__, f"Unexpected dispatcher dataloader: {type(dl)}"
    it = iter(dl)
    first_batch = None
    first_idx = 0
    for k in range(2):
        batch = next(it)
        need = int(batch["image_grid_thw"].prod(dim=-1).sum())
        assert batch["pixel_values"].shape[0] == need, (
            f"train batch {k}: pixel_values rows {batch['pixel_values'].shape[0]} != grid {need}"
        )
        if k == 0:
            first_batch = batch
            first_idx = rec.seen[0]

    row = train_ds[first_idx]
    direct = {
        k: (v.to(model.device) if torch.is_tensor(v) else v)
        for k, v in collator([row]).items()
    }
    assert torch.equal(direct["input_ids"], first_batch["input_ids"].to(model.device)), (
        f"Prepared batch 0 disagreed with train row {first_idx}"
    )

    model.eval()
    with torch.no_grad(), training_autocast():
        loss_prepared = model(
            **{k: (v.to(model.device) if torch.is_tensor(v) else v) for k, v in first_batch.items()}
        ).loss.item()
        loss_direct = model(**direct).loss.item()
    assert abs(loss_prepared - loss_direct) <= 0.05 * max(1.0, loss_direct), (
        f"Dataloader loss mismatch: prepared={loss_prepared:.3f} vs direct={loss_direct:.3f}"
    )

    eval_batch = next(iter(trainer.get_eval_dataloader()))
    eval_need = int(eval_batch["image_grid_thw"].prod(dim=-1).sum())
    assert eval_batch["pixel_values"].shape[0] == eval_need, "Eval batch patches truncated"

    trainer.train_dataset = train_ds
    trainer.args.dataloader_num_workers = saved_workers
    del dl, it, first_batch, direct, eval_batch
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"dataloader gate OK: row={first_idx} loss_prepared={loss_prepared:.3f} loss_direct={loss_direct:.3f}",
        flush=True,
    )


def discover_resume_checkpoint(
    ckpt_repo: str,
    out_dir: Path,
    resume_root: Path,
    *,
    skip_push: bool,
) -> Tuple[Optional[str], int]:
    """Locate the newest complete local or Hub checkpoint for exact resume.

    :param ckpt_repo: Private Hugging Face checkpoint repo ID.
    :type ckpt_repo: str
    :param out_dir: Local trainer output directory.
    :type out_dir: Path
    :param resume_root: External directory for downloaded Hub checkpoints (outside ``out_dir``).
    :type resume_root: Path
    :param skip_push: If ``True``, skip remote Hub lookups.
    :type skip_push: bool
    :return: Tuple ``(checkpoint_path_or_none, step)``.
    :rtype: Tuple[Optional[str], int]
    :raises AssertionError: If the Hub holds a ``last-checkpoint`` but no complete checkpoint
        can be assembled (a fresh start would overwrite it).
    """
    candidates: List[str] = local_checkpoints(str(out_dir))
    on_hub = False
    if not skip_push:
        api = HfApi()
        if api.repo_exists(ckpt_repo, repo_type="model"):
            files = api.list_repo_files(ckpt_repo, repo_type="model")
            on_hub = any(f.startswith("last-checkpoint/") for f in files)
            if on_hub:
                dl = Path(
                    snapshot_download(
                        ckpt_repo,
                        local_dir=str(resume_root),
                        allow_patterns=["last-checkpoint/*"],
                    )
                )
                candidates.append(str(dl / "last-checkpoint"))

    best_path, best_step = newest_complete_checkpoint(candidates)
    assert best_path is not None or not on_hub, (
        f"{ckpt_repo} has a last-checkpoint but no complete copy could be assembled"
    )
    return best_path, best_step


class TimeBudgetTrainerCallback(TrainerCallback):
    """Adapt the framework-free ``TimeBudgetCallback`` to the full ``TrainerCallback`` interface.

    :param budget_s: Wall-clock budget in seconds.
    :type budget_s: float
    """

    def __init__(self, budget_s: float) -> None:
        super().__init__()
        self.core = TimeBudgetCallback(budget_s)

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        """Start the budget clock on the first ``train()`` call.

        :param args: Trainer arguments.
        :param state: Trainer state.
        :param control: Trainer control object.
        :return: Unmodified ``control``.
        """
        return self.core.on_train_begin(args, state, control, **kwargs)

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        """Request a save-and-stop once the budget is spent.

        :param args: Trainer arguments.
        :param state: Trainer state.
        :param control: Trainer control object.
        :return: Updated ``control``.
        """
        return self.core.on_step_end(args, state, control, **kwargs)


def make_resume_gate_callback(
    plan: Dict[str, Any],
    order: List[int],
    config: AblationArmConfig,
) -> Any:
    """Build a callback validating exact resume state AND differential-LR group parity.

    Set ``expected_step`` on the returned callback before each ``train()`` call, so a
    checkpoint that silently fails to restore is caught instead of trained from.

    :param plan: Session schedule plan from ``train_session.build_session_plan``.
    :type plan: Dict[str, Any]
    :param order: Deterministic row order indices.
    :type order: List[int]
    :param config: Active arm configuration.
    :type config: AblationArmConfig
    :return: ``TrainerCallback`` verifying state at ``on_train_begin``.
    :rtype: Any
    """

    class DifferentialResumeGate(TrainerCallback):
        """Assert exact step, row count, and differential-LR parity on train begin."""

        expected_step: int = 0

        def on_train_begin(
            self,
            args: Any,
            state: Any,
            control: Any,
            optimizer: Optional[torch.optim.Optimizer] = None,
            lr_scheduler: Any = None,
            train_dataloader: Any = None,
            model: Any = None,
            **kwargs: Any,
        ) -> Any:
            assert optimizer is not None and train_dataloader is not None, (
                "Resume gate needs the optimizer and the prepared train dataloader"
            )
            expected_step = self.expected_step
            max_steps = int(plan["max_steps"])
            warmup_steps = int(math.ceil(max_steps * float(args.warmup_ratio)))
            # Linear warmup starts at 0, so every group's LR is already 0 at step 0; the
            # schedule-aware check therefore applies to fresh and resumed runs alike.
            probs = verify_param_group_lrs(
                optimizer,
                global_step=expected_step,
                max_steps=max_steps,
                warmup_steps=warmup_steps,
                config=config,
            )
            rem = remaining_rows(
                order,
                expected_step,
                args.per_device_train_batch_size,
                args.gradient_accumulation_steps,
            )
            opt_steps = [
                int(v["step"].item() if torch.is_tensor(v["step"]) else v["step"])
                for v in optimizer.state.values()
                if isinstance(v, dict) and "step" in v
            ]
            probs += resume_problems(
                global_step=int(state.global_step),
                expected_step=expected_step,
                scheduler_step=getattr(lr_scheduler, "last_epoch", None),
                lr=float(optimizer.param_groups[0]["lr"]),
                expected_lr=cosine_warmup_lr(
                    expected_step, config.lm_lora_lr, warmup_steps, max_steps
                ),
                n_batches=len(train_dataloader),
                expected_batches=-(-len(rem) // args.per_device_train_batch_size),
                state_max_steps=int(state.max_steps),
                max_steps=max_steps,
                optimizer_steps=opt_steps,
            )
            probs += full_weight_dtype_problems(model)[:5]
            if probs:
                raise AssertionError("Resume gate failed: " + "; ".join(probs))
            lrs = {g["lr_bucket"]: float(g["lr"]) for g in optimizer.param_groups}
            print(
                f"resume gate OK at step {expected_step} ({len(rem)} rows remaining, "
                f"{len(opt_steps)} optimizer states, LRs={lrs})",
                flush=True,
            )
            return control

    return DifferentialResumeGate()


def run_arm(
    config: AblationArmConfig,
    *,
    work_root: Path,
    smoke_only: bool = False,
    session_budget_hours: float = 20.0,
    skip_push: bool = False,
    allow_non_rocm: bool = False,
) -> Dict[str, Any]:
    """Execute one controlled vision/merger ablation arm end-to-end.

    :param config: Frozen ablation arm configuration.
    :type config: AblationArmConfig
    :param work_root: Base local directory for dataset cache, outputs, and resume scratch.
    :type work_root: Path
    :param smoke_only: When ``True``, run a 2-step smoke test in a separate directory (no Hub push).
    :type smoke_only: bool
    :param session_budget_hours: Graceful wall-clock session save-and-stop budget in hours.
    :type session_budget_hours: float
    :param skip_push: Disable Hugging Face checkpoint and merged-model pushes.
    :type skip_push: bool
    :param allow_non_rocm: Permit running on CUDA for testing (default requires HIP/ROCm).
    :type allow_non_rocm: bool
    :return: Summary state dictionary persisted to ``ROCM_ABLATION_STATE.json``.
    :rtype: Dict[str, Any]
    """
    import wandb
    # Unsloth must be imported before trl: it replaces SFTTrainer/SFTConfig with the patched
    # classes the novel-v1 baseline trained with. The reverse order mixes the stock trainer
    # with Unsloth's settings and fails on the '<EOS_TOKEN>' placeholder.
    from unsloth import FastVisionModel, is_bfloat16_supported
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTConfig, SFTTrainer

    assert torch.cuda.is_available(), "No GPU detected"
    if not allow_non_rocm:
        assert bool(torch.version.hip), (
            f"Expected ROCm/HIP PyTorch build, got hip={torch.version.hip!r} cuda={torch.version.cuda!r}"
        )

    gpu_name = torch.cuda.get_device_name(0)
    is_union_profile = config.dataset_profile in ("full_union", "full_union_clean")
    if is_union_profile:
        assert torch.cuda.device_count() == 1, f"{config.arm_id} requires exactly one visible GPU"
        props = torch.cuda.get_device_properties(0)
        expected_bdf = os.environ.get("ARM5A_GPU_PCI_BDF") or os.environ.get("ARM3_GPU_PCI_BDF")
        if expected_bdf:
            bdf = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
            assert bdf == expected_bdf.lower(), f"{config.arm_id} GPU mismatch: {bdf} != {expected_bdf}"
            print(f"{config.arm_id} GPU verified: {gpu_name} at {bdf}", flush=True)
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(
        f"=== Starting {config.arm_id} (mode={config.vision_mode}, smoke={smoke_only}) ===\n"
        f"GPU={gpu_name} VRAM={total_vram_gb:.2f} GB cap={config.vram_cap_gb:.1f} GB "
        f"LRs={config.lr_map()}",
        flush=True,
    )

    if os.environ.get("HF_TOKEN"):
        login(token=os.environ["HF_TOKEN"])

    work_root = work_root.expanduser().resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    if is_union_profile:
        data_dir, train_ds, val_ds, mix = prepare_full_union_dataset(
            work_root,
            apply_hygiene=(config.dataset_profile == "full_union_clean"),
        )
    else:
        data_dir, train_ds, val_ds, mix = prepare_canonical_dataset(work_root)

    model, tokenizer, setup_info = build_model_and_tokenizer(config)

    collator = UnslothVisionDataCollator(
        model,
        tokenizer,
        formatting_func=to_conversation,
        resize="max",
        max_seq_length=CANONICAL_MAX_SEQ,
        train_on_responses_only=True,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    # Collator & pixel-budget sanity gate (always select two full-page rows).
    scripts = [detect_script(a) for a in train_ds.column("answer")]
    tasks = train_ds.column("task")
    idx_he = next(
        i for i, (s, t) in enumerate(zip(scripts, tasks))
        if s == "hebrew" and t == "fragment_transcribe"
    )
    idx_other = next(
        (
            i for i, (s, t) in enumerate(zip(scripts, tasks))
            if s == "arabic" and t == "fragment_transcribe"
        ),
        next(
            i for i, t in enumerate(tasks)
            if i != idx_he and t == "fragment_transcribe"
        ),
    )
    sample_batch = collator([train_ds[idx_he], train_ds[idx_other]])
    pv = sample_batch["pixel_values"]
    assert pv is not None and pv.shape[0] > 40_000, (
        f"Expected >40k pixel patch rows for two ~6.5MP pages, got {pv.shape[0] if pv is not None else None}"
    )

    # Gradient-flow gate before committing to optimizer updates.
    FastVisionModel.for_training(model)
    grad_batch = {
        k: (v.to(model.device) if torch.is_tensor(v) else v)
        for k, v in collator([train_ds[idx_he]]).items()
    }
    with training_autocast():
        grad_loss = model(**grad_batch).loss
    grad_loss.backward()
    grad_gate_summary = verify_grad_flow_gate(model, config)
    model.zero_grad(set_to_none=True)
    del sample_batch, grad_batch, grad_loss
    gc.collect()
    torch.cuda.empty_cache()
    print(f"grad gate OK: {grad_gate_summary}", flush=True)

    full_steps = config.max_steps
    max_steps = 2 if smoke_only else full_steps
    out_dir = work_root / (f"smoke_{config.output_dir}" if smoke_only else config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_root = work_root / f"resume_{config.arm_id}"

    effective_skip_push = skip_push or smoke_only
    # A smoke run must really train its 2 steps, so it never resumes an earlier smoke checkpoint.
    resume_dir: Optional[str] = None
    resume_step = 0
    if not smoke_only:
        resume_dir, resume_step = discover_resume_checkpoint(
            config.ckpt_repo, out_dir, resume_root, skip_push=effective_skip_push
        )
    print(f"resume point: {resume_dir} (step {resume_step})", flush=True)

    order = materialize_order(
        len(train_ds),
        epochs_for(full_steps, len(train_ds), CANONICAL_BATCH_SIZE, CANONICAL_GRAD_ACCUM),
        seed=CANONICAL_ORDER_SEED,
    )
    order_sha = json_hash([int(i) for i in order])
    if config.dataset_profile == "novel_v1":
        assert order_sha == CANONICAL_ORDER_SHA256, (
            f"Deterministic row order SHA256 drifted: {order_sha} != {CANONICAL_ORDER_SHA256}"
        )
    elif config.dataset_profile == "full_union":
        expected_rows = full_steps * CANONICAL_BATCH_SIZE * CANONICAL_GRAD_ACCUM
        assert len(train_ds) == expected_rows, (
            f"full_union expected {expected_rows} rows for {full_steps} single-pass steps, got {len(train_ds)}"
        )
    else:
        expected_steps = len(train_ds) // (CANONICAL_BATCH_SIZE * CANONICAL_GRAD_ACCUM)
        assert full_steps == expected_steps, (
            f"full_union_clean expected {expected_steps} single-pass steps for {len(train_ds)} rows, got {full_steps}"
        )

    dataset_repo_id = (
        "genizah_full_union_clean_v24a_v25a_novel_v1"
        if config.dataset_profile == "full_union_clean"
        else (
            "genizah_full_union_v24a_v25a_novel_v1"
            if config.dataset_profile == "full_union"
            else CANONICAL_DATASET_REPO
        )
    )
    dataset_rev_id = (
        json_hash({"sources": mix.get("sources", []), "hygiene": mix.get("train", {}).get("hygiene")})[:40]
        if is_union_profile
        else CANONICAL_DATASET_REVISION
    )
    warm_repo_id = CANONICAL_WARM_REPO if config.use_warm_adapter else config.base_model_repo
    warm_rev_id = CANONICAL_WARM_REVISION if config.use_warm_adapter else config.base_model_revision

    plan = build_session_plan(
        order,
        order_seed=CANONICAL_ORDER_SEED,
        n_rows=len(train_ds),
        max_steps=max_steps,
        per_device_batch=CANONICAL_BATCH_SIZE,
        grad_accum=CANONICAL_GRAD_ACCUM,
        learning_rate=config.lm_lora_lr,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        dataset_repo=dataset_repo_id,
        dataset_revision=dataset_rev_id,
        warm_repo=warm_repo_id,
        warm_revision=warm_rev_id,
    )
    plan["dataset_profile"] = config.dataset_profile
    plan["vision_mode"] = config.vision_mode
    plan["lora_r"] = config.lora_r
    plan["lora_alpha"] = config.lora_alpha
    plan["lr_map"] = config.lr_map()
    plan["full_weight_dtype"] = "float32"  # refuses to resume a run with bf16 weights

    plan_path = out_dir / "session_plan.json"
    if plan_path.exists():
        existing_plan = json.loads(plan_path.read_text(encoding="utf-8"))
        diffs = diff_session_plan(existing_plan, plan)
        assert not diffs, f"Existing session_plan.json disagrees: {diffs}"
    else:
        plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    run_name = f"{config.wandb_run_name}_smoke" if smoke_only else config.wandb_run_name
    wandb.init(
        project=WANDB_PROJECT,
        name=run_name,
        tags=list(config.wandb_tags) + (["smoke"] if smoke_only else []),
        config={
            "arm_id": config.arm_id,
            "dataset_profile": config.dataset_profile,
            "vision_mode": config.vision_mode,
            "lr_map": config.lr_map(),
            "warmup_ratio": config.warmup_ratio,
            "weight_decay": config.weight_decay,
            "full_weight_dtype": plan["full_weight_dtype"],
            "vram_cap_gb": config.vram_cap_gb,
            "dataset_repo": dataset_repo_id,
            "dataset_revision": dataset_rev_id,
            "train_rows": len(train_ds),
            "val_rows": len(val_ds),
            "warm_ckpt": f"{warm_repo_id}@{warm_rev_id}",
            "lora_r": config.lora_r,
            "lora_alpha": config.lora_alpha,
            "order_sha256": order_sha,
            "gpu": gpu_name,
            "vram_total_gb": round(total_vram_gb, 2),
            "resume_step": resume_step,
            "smoke_only": smoke_only,
            "setup_info": setup_info,
            "mixture": mix.get("config", mix),
        },
        allow_val_change=True,
    )

    DiffSFTTrainer = make_differential_lr_trainer_class(SFTTrainer)
    sft_args = make_sft_config(
        SFTConfig,
        per_device_train_batch_size=CANONICAL_BATCH_SIZE,
        gradient_accumulation_steps=CANONICAL_GRAD_ACCUM,
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        max_steps=max_steps,
        learning_rate=config.lm_lora_lr,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type="cosine",
        weight_decay=config.weight_decay,
        logging_steps=1 if smoke_only else 10,
        eval_strategy="no" if smoke_only else "steps",
        eval_steps=config.eval_steps,
        per_device_eval_batch_size=1,
        save_steps=2 if smoke_only else config.save_steps,
        save_total_limit=3 if is_union_profile else 2,
        push_to_hub=not effective_skip_push,
        hub_model_id=config.ckpt_repo,
        hub_strategy="checkpoint",
        hub_private_repo=True,
        hub_always_push=True,
        optim="adamw_8bit",
        seed=CANONICAL_ORDER_SEED,
        data_seed=CANONICAL_ORDER_SEED,
        output_dir=str(out_dir),
        report_to="wandb",
        run_name=run_name,
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        remove_unused_columns=False,
        dataset_text_field="",
        accelerator_config={"dispatch_batches": False},
        dataset_kwargs={"skip_prepare_dataset": True},
        max_seq_length=CANONICAL_MAX_SEQ,
        ignore_data_skip=True,
    )

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "data_collator": collator,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "args": sft_args,
        "arm_config": config,
    }
    if "processing_class" in inspect.signature(SFTTrainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = DiffSFTTrainer(**trainer_kwargs)
    # Unsloth turns on bf16_full_eval, which makes any evaluate() outside train() cast the whole
    # model to bf16 (full weights and LoRA alike). Evals still compute in bf16 under autocast.
    trainer.args.bf16_full_eval = False
    trainer.args.fp16_full_eval = False
    run_dataloader_gate(trainer, model, collator, train_ds)

    # Step-0 eval baseline (skipped in 2-step smoke mode to keep smoke fast).
    step0_eval_loss = 1.287
    if not smoke_only:
        gc.collect()
        torch.cuda.empty_cache()
        eval_metrics = trainer.evaluate()
        step0_eval_loss = float(eval_metrics["eval_loss"])
        print(f"step-0 eval loss: {step0_eval_loss:.4f}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    loss_threshold = 2.0 * max(0.6, step0_eval_loss)
    loss_rule = f"2.0 x max(0.60, step-0 eval {step0_eval_loss:.3f})"

    vram_guard = VramGuardCallback(vram_cap_gb=config.vram_cap_gb, hard_stop=True)
    ablation_cb = VisionAblationCallback(
        out_dir / "ablation_metrics.jsonl",
        frob_every_steps=1 if smoke_only else config.frob_every_steps,
    )
    bench_cb = BenchmarkObserver(
        torch,
        out_dir / "benchmark_metrics.jsonl",
        "rocm" if torch.version.hip else "cuda",
    )

    resume_gate = make_resume_gate_callback(plan, order, config)
    trainer.add_callback(resume_gate)
    trainer.add_callback(vram_guard)
    trainer.add_callback(ablation_cb)
    trainer.add_callback(bench_cb)
    trainer.add_callback(LossAlarmCallback(loss_threshold, loss_rule, run_name))
    trainer.add_callback(WarmStartWatchCallback(step0_eval_loss, run_name))
    trainer.add_callback(TimeBudgetTrainerCallback(budget_s=session_budget_hours * 3600.0))

    # Persist manifest before step 1.
    manifest = {
        "arm_id": config.arm_id,
        "dataset_profile": config.dataset_profile,
        "vision_mode": config.vision_mode,
        "lr_map": config.lr_map(),
        "warmup_ratio": config.warmup_ratio,
        "full_weight_dtype": plan["full_weight_dtype"],
        "vram_cap_gb": config.vram_cap_gb,
        "gpu": gpu_name,
        "vram_bytes": torch.cuda.get_device_properties(0).total_memory,
        "hip": torch.version.hip,
        "cuda": torch.version.cuda,
        "dataset_repo": dataset_repo_id,
        "dataset_revision": dataset_rev_id,
        "train_rows": len(train_ds),
        "val_rows": len(val_ds),
        "warm_repo": warm_repo_id,
        "warm_revision": warm_rev_id,
        "lora_r": config.lora_r,
        "lora_alpha": config.lora_alpha,
        "order_sha256": order_sha,
        "trainable_tensor_spec_sha256": json_hash(
            [(n, list(p.shape)) for n, p in model.named_parameters() if p.requires_grad]
        ),
        "step0_eval_loss": step0_eval_loss,
        "max_steps": max_steps,
        "smoke_only": smoke_only,
    }
    (out_dir / "benchmark_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    # Exact deterministic sequential training with bounded retries.
    torch.cuda.reset_peak_memory_stats()
    FastVisionModel.for_training(model)

    cur_resume = resume_dir
    cur_step = resume_step
    retries = 0
    max_retries = 0 if smoke_only else 2
    last_failed_step: Optional[int] = None

    if cur_step >= max_steps:
        # Rerun after training finished: export needs the trained weights, not the warm start.
        trainer._load_from_checkpoint(cur_resume)
        print(f"training already complete at step {cur_step}; loaded {cur_resume}", flush=True)

    while cur_step < max_steps:
        rem = remaining_rows(order, cur_step, CANONICAL_BATCH_SIZE, CANONICAL_GRAD_ACCUM)
        trainer.train_dataset = OrderedSubset(train_ds, rem)
        trainer._get_train_sampler = lambda ds=None: SequentialSampler(
            ds if ds is not None else trainer.train_dataset
        )
        resume_gate.expected_step = cur_step
        failure: Optional[Exception] = None
        try:
            trainer.train(resume_from_checkpoint=cur_resume)
        except Exception as exc:  # deliberate: a multi-day run re-enters from its last checkpoint
            if isinstance(exc, AssertionError):
                raise  # gate failures and loss alarms are never retried
            failure = exc
        if failure is None:
            cur_step = int(trainer.state.global_step)
            break

        failed_step = int(trainer.state.global_step)
        best_path, best_step = newest_complete_checkpoint(
            local_checkpoints(str(out_dir)) + ([cur_resume] if cur_resume else [])
        )
        if not may_retry(
            retries, max_retries, failed_step, last_failed_step, best_step if best_path else None
        ):
            raise failure
        retries += 1
        print(
            f"train() failed at step {failed_step}: {type(failure).__name__}: {str(failure)[:300]}\n"
            f"retrying from {best_path} (step {best_step}, attempt {retries}/{max_retries})",
            flush=True,
        )
        cur_resume, cur_step, last_failed_step = best_path, best_step, failed_step
        failure = None  # drop the traceback so its GPU tensors can be freed
        gc.collect()
        torch.cuda.empty_cache()

    peak_alloc_gb = torch.cuda.max_memory_allocated() / 1e9
    if is_union_profile and smoke_only:
        assert not vram_guard.breached, "Smoke run exceeded the configured VRAM cap"
        saved = out_dir / "checkpoint-2"
        assert cur_step == 2 and checkpoint_step(str(saved)) == 2, "Smoke checkpoint incomplete"
        assert (saved / "rng_state.pth").stat().st_size > 0, "Smoke checkpoint missing RNG state"
        print(f"Verified optimizer, scheduler, model, trainer and RNG checkpoint at {saved}", flush=True)
    peak_reserved_gb = torch.cuda.max_memory_reserved() / 1e9
    print(
        f"training ended at step {cur_step}/{max_steps} | "
        f"peak_alloc={peak_alloc_gb:.2f} GB peak_reserved={peak_reserved_gb:.2f} GB",
        flush=True,
    )

    shipped_counts = verify_shipped_movement_gate(model, config)
    print(f"shipped movement gate OK: {shipped_counts}", flush=True)

    merged_revision: Optional[str] = None
    if cur_step >= max_steps and not smoke_only:
        gc.collect()
        torch.cuda.empty_cache()
        merged_dir = work_root / f"{config.arm_id}_merged_16bit"
        model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
        tokenizer.image_processor.save_pretrained(str(merged_dir))
        sync_counts = sync_full_weights_to_merged(model, merged_dir)
        print(f"merged export synced: {sync_counts}", flush=True)
        if not effective_skip_push:
            # Upload the synced folder, as the novel-v1 baseline does. push_to_hub_merged would
            # merge again from scratch and drop the trained biases.
            api = HfApi()
            api.create_repo(config.merged_repo, private=True, exist_ok=True)
            assert api.model_info(config.merged_repo).private, (
                f"Refusing to upload: {config.merged_repo} is public"
            )
            api.upload_folder(repo_id=config.merged_repo, folder_path=str(merged_dir))
            merged_revision = api.model_info(config.merged_repo).sha
            print(f"pushed merged model: {config.merged_repo}@{merged_revision}", flush=True)

    state = {
        "recorded_at_unix": time.time(),
        "arm_id": config.arm_id,
        "vision_mode": config.vision_mode,
        "smoke_only": smoke_only,
        "completed_step": cur_step,
        "max_steps": max_steps,
        "peak_alloc_gb": round(peak_alloc_gb, 3),
        "peak_reserved_gb": round(peak_reserved_gb, 3),
        "vram_cap_gb": config.vram_cap_gb,
        "vram_guard_breached": vram_guard.breached,
        "peak_driver_used_gb_at_step_end": vram_guard.peak_driver_used_gb,
        "step0_eval_loss": step0_eval_loss,
        "shipped_counts": shipped_counts,
        "ckpt_repo": config.ckpt_repo,
        "merged_repo": config.merged_repo,
        "merged_revision": merged_revision,
        "output_dir": str(out_dir),
    }
    (out_dir / "ROCM_ABLATION_STATE.json").write_text(
        json.dumps(state, indent=2) + "\n", encoding="utf-8"
    )
    wandb.summary.update(
        {
            "completed_step": cur_step,
            "peak_alloc_gb": peak_alloc_gb,
            "peak_reserved_gb": peak_reserved_gb,
            "vram_guard_breached": vram_guard.breached,
            "merged_revision": merged_revision,
        }
    )
    wandb.finish()
    return state


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the ROCm vision/merger ablation runner.

    :param argv: Optional argument list (defaults to ``sys.argv[1:]``).
    :type argv: Optional[List[str]]
    :return: Parsed argparse namespace.
    :rtype: argparse.Namespace
    """
    parser = argparse.ArgumentParser(
        description="Run a controlled ROCm Qwen3-VL-8B vision/merger ablation arm on genizah_novel_v1."
    )
    parser.add_argument(
        "--vision-mode",
        choices=("lora", "merger_full", "full_vision", "lm_highcap_merger"),
        required=True,
        help="Ablation arm: lora, merger_full (Arm 1), full_vision (Arm 2/3), or lm_highcap_merger (Arm 5A).",
    )
    parser.add_argument(
        "--dataset-profile",
        choices=("novel_v1", "full_union", "full_union_clean"),
        default="novel_v1",
        help="Dataset profile: novel_v1 (2,608), full_union (9,776), or full_union_clean (9,618).",
    )
    parser.add_argument(
        "--work-root",
        type=Path,
        default=Path("~/genizah_work/vision_ablation"),
        help="Working root directory for dataset cache, outputs, and merged exports.",
    )
    parser.add_argument(
        "--vram-cap-gb",
        type=float,
        default=None,
        help="Safe allocated VRAM ceiling in GB (default 25.0 for novel_v1, 29.0 for headless full_union).",
    )
    parser.add_argument(
        "--frob-every-steps",
        type=int,
        default=25,
        help="Step interval for relative Frobenius movement telemetry.",
    )
    parser.add_argument(
        "--session-budget-hours",
        type=float,
        default=20.0,
        help="Graceful save-and-stop wall-clock session budget in hours.",
    )
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="Run a 2-step smoke test (VRAM, grad flow, differential LRs, checkpoint save) with no Hub push.",
    )
    parser.add_argument(
        "--skip-push",
        action="store_true",
        help="Disable Hugging Face Hub pushes (checkpoints and merged export stay local).",
    )
    parser.add_argument(
        "--allow-non-rocm",
        action="store_true",
        help="Allow execution on non-ROCm CUDA GPUs.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entry point for running a single ablation arm.

    :param argv: Optional CLI argument list.
    :type argv: Optional[List[str]]
    """
    args = parse_args(argv)
    mode: VisionMode = args.vision_mode
    profile: DatasetProfile = args.dataset_profile
    if profile == "full_union_clean":
        if mode != "lm_highcap_merger":
            raise ValueError(
                f"dataset-profile=full_union_clean supports --vision-mode lm_highcap_merger (Arm 5A), got {mode!r}"
            )
        config = get_arm5a_config(
            vram_cap_gb=29.0 if args.vram_cap_gb is None else args.vram_cap_gb,
            frob_every_steps=args.frob_every_steps,
        )
    elif profile == "full_union":
        if mode != "full_vision":
            raise ValueError(
                f"dataset-profile=full_union currently supports --vision-mode full_vision (Arm 3), got {mode!r}"
            )
        config = get_full_union_arm_config(
            vram_cap_gb=29.0 if args.vram_cap_gb is None else args.vram_cap_gb,
            frob_every_steps=args.frob_every_steps,
        )
    else:
        config = get_arm_config(
            mode,
            vram_cap_gb=25.0 if args.vram_cap_gb is None else args.vram_cap_gb,
            frob_every_steps=args.frob_every_steps,
        )
    state = run_arm(
        config,
        work_root=args.work_root,
        smoke_only=args.smoke_only,
        session_budget_hours=args.session_budget_hours,
        skip_push=args.skip_push,
        allow_non_rocm=args.allow_non_rocm,
    )
    print(json.dumps(state, indent=2), flush=True)


if __name__ == "__main__":
    main()
