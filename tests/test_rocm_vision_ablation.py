"""Unit and integration tests for the ROCm Qwen3-VL-8B vision/merger ablation package."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import pytest
import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from torch import nn
from transformers import Trainer, TrainingArguments, get_cosine_schedule_with_warmup

from src.finetuning.qwen_hebrew.rocm.vision_ablation.config import (
    ARM3_MERGED_REPO,
    ARM3_MERGED_REVISION,
    CANONICAL_ORDER_SEED,
    CANONICAL_ORDER_SHA256,
    MERGER_MODULE_SUFFIXES,
    get_arm_config,
    get_arm5a_config,
    get_full_union_arm_config,
)
from src.finetuning.qwen_hebrew.rocm.vision_ablation.run_ablation import parse_args
from src.finetuning.qwen_hebrew.rocm.vision_ablation.union_dataset import (
    DatasetSourceSpec,
    UnionImagesOnceDataset,
    apply_union_hygiene,
    deduplicate_union_rows,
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
    snapshot_lora_initial_weights,
)
from src.finetuning.qwen_hebrew.rocm.vision_ablation.trainer import (
    LossAlarmCallback,
    LossAlarmError,
    WarmStartWatchCallback,
    make_differential_lr_trainer_class,
    resolve_merger_module_names,
    seed_modules_to_save_identity,
    verify_creation_gate,
    verify_grad_flow_gate,
    verify_shipped_movement_gate,
)
from src.finetuning.qwen_hebrew.rocm.novel_v1.benchmark_observer import json_hash
from src.finetuning.qwen_hebrew.train_session import epochs_for, materialize_order


class _MiniViTBlock(nn.Module):
    """Minimal Qwen3-VL ViT block mirror with exact submodule names."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.ModuleDict({"qkv": nn.Linear(dim, dim), "proj": nn.Linear(dim, dim)})
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.ModuleDict({"linear_fc1": nn.Linear(dim, dim), "linear_fc2": nn.Linear(dim, dim)})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.attn["proj"](self.attn["qkv"](self.norm1(x)))
        x = x + h
        return x + self.mlp["linear_fc2"](self.mlp["linear_fc1"](self.norm2(x)))


class _MiniMerger(nn.Module):
    """Minimal Qwen3-VL merger/deepstack module mirror."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.linear_fc1 = nn.Linear(dim, dim)
        self.linear_fc2 = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(torch.relu(self.linear_fc1(self.norm(x))))


class _MiniQwen3VL(nn.Module):
    """Lightweight CPU mirror of Qwen3-VL's visual + merger + deepstack + LM naming tree."""

    def __init__(self, dim: int = 8, num_blocks: int = 3) -> None:
        super().__init__()
        self.visual = nn.ModuleDict(
            {
                "patch_embed": nn.ModuleDict({"proj": nn.Conv3d(1, dim, kernel_size=1)}),
                "pos_embed": nn.Embedding(4, dim),
                "blocks": nn.ModuleList([_MiniViTBlock(dim) for _ in range(num_blocks)]),
                "merger": _MiniMerger(dim),
                "deepstack_merger_list": nn.ModuleList([_MiniMerger(dim) for _ in range(3)]),
            }
        )
        self.language_model = nn.ModuleDict(
            {
                "q_proj": nn.Linear(dim, dim),
                "v_proj": nn.Linear(dim, dim),
            }
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, 1, 1, 2, 2) -> 4 spatial tokens after conv3d
        h = self.visual["patch_embed"]["proj"](x).flatten(2).transpose(1, 2)
        pos_ids = torch.arange(h.shape[1], device=h.device)
        h = h + self.visual["pos_embed"](pos_ids)
        ds_sum = torch.zeros_like(h)
        for i, blk in enumerate(self.visual["blocks"]):
            h = blk(h)
            if i < len(self.visual["deepstack_merger_list"]):
                ds_sum = ds_sum + self.visual["deepstack_merger_list"][i](h)
        fused = self.visual["merger"](h) + ds_sum
        out = self.language_model["v_proj"](torch.relu(self.language_model["q_proj"](fused)))
        return out.pow(2).mean()


def _make_warm_v25a_adapter(base: _MiniQwen3VL) -> Dict[str, torch.Tensor]:
    """Create a nonzero synthetic v2.5a LoRA state dict matching both vision and language layers."""
    cfg = LoraConfig(
        r=4,
        lora_alpha=4,
        target_modules=r".*(?:visual\.blocks\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.linear_fc[12])|language_model\.(?:q_proj|v_proj))",
    )
    peft_m = get_peft_model(base, cfg)
    with torch.no_grad():
        for name, param in peft_m.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                param.fill_(0.05)
    return {k: v.detach().clone() for k, v in get_peft_model_state_dict(peft_m).items()}


def test_canonical_row_order_sha256_matches_novel_v1() -> None:
    """Deterministic row order for 2,608 rows / 326 steps must match canonical novel-v1 SHA256."""
    order = materialize_order(2608, epochs_for(326, 2608, 1, 8), seed=CANONICAL_ORDER_SEED)
    assert json_hash([int(i) for i in order]) == CANONICAL_ORDER_SHA256


def test_arm_configs_and_differential_lr_maps() -> None:
    """Arm configs must expose distinct repos, W&B names, 25 GB VRAM cap, and expected LRs."""
    arm0 = get_arm_config("lora")
    arm1 = get_arm_config("merger_full")
    arm2 = get_arm_config("full_vision")

    assert arm0.lr_map() == {"lm_lora": 5e-5, "vision_lora": 5e-5}
    assert arm1.lr_map() == {"lm_lora": 5e-5, "vision_lora": 5e-5, "merger_full": 1e-5}
    assert arm2.lr_map() == {"lm_lora": 5e-5, "vision_full": 1.5e-5, "merger_full": 7.5e-6}
    assert len({arm0.ckpt_repo, arm1.ckpt_repo, arm2.ckpt_repo}) == 3
    assert len({arm0.merged_repo, arm1.merged_repo, arm2.merged_repo}) == 3
    assert arm1.vram_cap_gb == 25.0
    assert arm2.vram_cap_gb == 25.0

    with pytest.raises(ValueError):
        get_arm_config("unknown")  # type: ignore[arg-type]


def test_vision_telemetry_bucket_classification() -> None:
    """Parameter names must map accurately to patch_embed, early/mid/late ViT, deepstack, merger, and LM."""
    assert classify_vision_bucket("base_model.model.visual.patch_embed.proj.weight") == "patch_embed"
    assert classify_vision_bucket("base_model.model.visual.pos_embed.weight") == "patch_embed"
    assert classify_vision_bucket("base_model.model.visual.blocks.0.attn.qkv.weight") == "vit_early"
    assert classify_vision_bucket("base_model.model.visual.blocks.12.mlp.linear_fc1.weight") == "vit_mid"
    assert classify_vision_bucket("base_model.model.visual.blocks.26.attn.proj.weight") == "vit_late"
    assert classify_vision_bucket("base_model.model.visual.deepstack_merger_list.1.linear_fc2.weight") == "deepstack_1"
    assert classify_vision_bucket("base_model.model.visual.merger.linear_fc1.weight") == "final_merger"
    assert classify_vision_bucket("base_model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight") == "lm_lora"


def test_arm1_merger_full_gates_diff_lr_and_telemetry(tmp_path: Path) -> None:
    """Arm 1 must isolate full merger at 1e-5 while ViT + LM LoRAs stay at 5e-5 and pass all gates."""
    torch.manual_seed(0)
    warm_sd = _make_warm_v25a_adapter(_MiniQwen3VL())
    base = _MiniQwen3VL()
    merger_names = resolve_merger_module_names(base)
    assert len(merger_names) == len(MERGER_MODULE_SUFFIXES) == 8

    arm1 = get_arm_config("merger_full")
    peft_model = get_peft_model(
        base,
        LoraConfig(
            r=4,
            lora_alpha=4,
            target_modules=r".*(?:visual\.blocks\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.linear_fc[12])|language_model\.(?:q_proj|v_proj))",
            modules_to_save=merger_names,
        ),
    )
    load_sd = dict(warm_sd)
    seeded = seed_modules_to_save_identity(peft_model, load_sd)
    assert seeded == 16  # 8 merger linears x (weight + bias)
    set_peft_model_state_dict(peft_model, load_sd)

    # 3 blocks x 4 linears = 12 vision LoRA pairs in the mini model.
    counts = verify_creation_gate(peft_model, arm1, expected_vision_lora_pairs=12, expected_merger_modules=8)
    assert counts["vision_lora"] == 12
    assert counts["merger_full"] == 8
    assert counts["vision_full"] == 0

    groups = build_optimizer_param_groups(peft_model.named_parameters(), arm1)
    assert groups[0]["lr_bucket"] == "lm_lora"
    lrs_by_bucket = {g["lr_bucket"]: g["lr"] for g in groups}
    assert lrs_by_bucket == {"lm_lora": 5e-5, "vision_lora": 5e-5, "merger_full": 1e-5}

    optimizer = torch.optim.AdamW(groups)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=10, num_training_steps=326)

    # Verify differential cosine schedule across 15 optimizer updates.
    init_snap = snapshot_lora_initial_weights(peft_model.named_parameters())
    x = torch.randn(2, 1, 1, 2, 2)
    loss = peft_model(x)
    loss.backward()
    grad_summary = verify_grad_flow_gate(
        peft_model, arm1, expected_vision_lora_pairs=12, expected_merger_modules=8
    )
    assert grad_summary["merger_full_min"] > 0.0
    grad_norms = compute_bucket_grad_norms(peft_model.named_parameters())
    assert "final_merger" in grad_norms and "deepstack_0" in grad_norms and "lm_lora" in grad_norms

    optimizer.step()
    scheduler.step()
    optimizer.zero_grad()

    assert verify_param_group_lrs(
        optimizer, global_step=1, max_steps=326, warmup_steps=10, config=arm1
    ) == []

    # Advance through warmup peak (step 10) and cosine decay (step 50), plus optimizer/scheduler state reload.
    for step in range(2, 51):
        if step == 2:
            peft_model(x).backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        if step in (10, 50):
            assert verify_param_group_lrs(
                optimizer, global_step=step, max_steps=326, warmup_steps=10, config=arm1
            ) == []
    opt_sd = optimizer.state_dict()
    sched_sd = scheduler.state_dict()
    reloaded_opt = torch.optim.AdamW(build_optimizer_param_groups(peft_model.named_parameters(), arm1))
    reloaded_sched = get_cosine_schedule_with_warmup(reloaded_opt, num_warmup_steps=10, num_training_steps=326)
    reloaded_opt.load_state_dict(opt_sd)
    reloaded_sched.load_state_dict(sched_sd)
    assert verify_param_group_lrs(
        reloaded_opt, global_step=50, max_steps=326, warmup_steps=10, config=arm1
    ) == []

    # After one update, merger and vision weights must show positive Frobenius movement.
    frob = compute_bucket_rel_frobenius(peft_model, init_snap)
    assert frob["final_merger"] > 0.0
    assert frob["deepstack_0"] > 0.0
    assert frob["lm_lora"] > 0.0

    shipped = verify_shipped_movement_gate(
        peft_model, arm1, expected_vision_lora_pairs=12, expected_merger_modules=8
    )
    assert shipped["merger_full_moved"] == 8

    # Verify VisionAblationCallback logs JSONL and forwards to W&B hook cleanly.
    logged: List[Tuple[int, Dict[str, float]]] = []
    cb = VisionAblationCallback(
        tmp_path / "ablation.jsonl",
        frob_every_steps=1,
        wandb_log_fn=lambda payload, step: logged.append((step, payload)),
    )
    cb.on_train_begin(None, None, None, model=peft_model)
    peft_model(x).backward()
    cb.on_pre_optimizer_step(None, None, None, model=peft_model)
    optimizer.step()
    cb.on_step_end(
        SimpleNamespace(logging_steps=1, max_steps=10),
        SimpleNamespace(global_step=1),
        SimpleNamespace(),
        model=peft_model,
        optimizer=optimizer,
    )
    assert len(logged) == 1
    step_logged, payload = logged[0]
    assert step_logged == 1
    assert "vision_ablation/lr/merger_full" in payload
    assert "vision_ablation/grad_norm/final_merger" in payload
    assert "vision_ablation/rel_frob/final_merger" in payload
    assert (tmp_path / "ablation.jsonl").exists()


def test_arm2_full_vision_fold_exact_identity_and_differential_lrs() -> None:
    """Arm 2 must fold v2.5a vision LoRA cleanly, start at exact identity, and train all visual leaves."""
    torch.manual_seed(1)
    base_for_warm = _MiniQwen3VL()
    base_state_copy = {k: v.detach().clone() for k, v in base_for_warm.state_dict().items()}
    warm_sd = _make_warm_v25a_adapter(base_for_warm)

    # Fresh copy of identical base weights: check output of LoRA-warm-started model vs folded Arm 2 model.
    ref_base = _MiniQwen3VL()
    ref_base.load_state_dict(base_state_copy)
    ref_peft = get_peft_model(
        ref_base,
        LoraConfig(
            r=4,
            lora_alpha=4,
            target_modules=r".*(?:visual\.blocks\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.linear_fc[12])|language_model\.(?:q_proj|v_proj))",
        ),
    )
    set_peft_model_state_dict(ref_peft, dict(warm_sd))

    arm2_base = _MiniQwen3VL()
    arm2_base.load_state_dict(base_state_copy)
    vis_lora_sd, lang_lora_sd = partition_warm_adapter_state_dict(warm_sd)
    folded = fold_vision_lora_into_base(
        arm2_base, vis_lora_sd, lora_r=4, lora_alpha=4, expected_pairs=12
    )
    assert len(folded) == 12
    assert all(delta > 0.0 for delta in folded.values())

    leaf_visual = collect_leaf_visual_module_names(arm2_base)
    assert "visual.patch_embed.proj" in leaf_visual
    assert "visual.pos_embed" in leaf_visual
    assert "visual.merger.linear_fc1" in leaf_visual
    assert "visual.deepstack_merger_list.2.linear_fc2" in leaf_visual

    arm2 = get_arm_config("full_vision")
    arm2_peft = get_peft_model(
        arm2_base,
        LoraConfig(
            r=4,
            lora_alpha=4,
            target_modules=r".*language_model\.(?:q_proj|v_proj)",
            modules_to_save=leaf_visual,
        ),
    )
    load_sd = dict(lang_lora_sd)
    seed_modules_to_save_identity(arm2_peft, load_sd)
    set_peft_model_state_dict(arm2_peft, load_sd)

    # Step-0 forward loss must match the warm-started LoRA reference to float precision!
    x = torch.randn(2, 1, 1, 2, 2)
    with torch.no_grad():
        loss_ref = ref_peft(x)
        loss_arm2 = arm2_peft(x)
    assert torch.allclose(loss_ref, loss_arm2, atol=1e-5), (
        f"Arm 2 step-0 loss {loss_arm2.item():.6f} != v2.5a reference {loss_ref.item():.6f}"
    )

    # Creation, optimizer-group, grad-flow, and post-step movement gates.
    # Mini model has 3 blocks x 6 leaf modules + patch_embed + pos_embed = 20 non-merger visual leaves,
    # and 4 mergers x 3 leaf modules = 12 merger leaves.
    counts = verify_creation_gate(
        arm2_peft, arm2, expected_vision_lora_pairs=0, expected_merger_modules=8, min_full_vision_modules=20
    )
    assert counts["vision_lora"] == 0
    assert counts["vision_full"] == 20
    assert counts["patch_embed_full"] == 2

    groups = build_optimizer_param_groups(arm2_peft.named_parameters(), arm2)
    assert groups[0]["lr_bucket"] == "lm_lora"
    lrs_by_bucket = {g["lr_bucket"]: g["lr"] for g in groups}
    assert lrs_by_bucket == {"lm_lora": 5e-5, "vision_full": 1.5e-5, "merger_full": 7.5e-6}

    # Verify weight_decay=0.0 on biases, norms, and pos_embed.
    for grp in groups:
        if grp["group_name"].endswith("_no_decay"):
            assert grp["weight_decay"] == 0.0
        else:
            assert grp["weight_decay"] == arm2.weight_decay

    optimizer = torch.optim.AdamW(groups)
    arm2_peft(x).backward()
    grad_summary = verify_grad_flow_gate(
        arm2_peft, arm2, expected_vision_lora_pairs=0, expected_merger_modules=8, min_full_vision_modules=20
    )
    assert grad_summary["patch_embed_min"] > 0.0
    assert grad_summary["vision_full_min"] > 0.0
    assert grad_summary["merger_full_min"] > 0.0

    optimizer.step()
    optimizer.zero_grad()
    shipped = verify_shipped_movement_gate(
        arm2_peft, arm2, expected_vision_lora_pairs=0, expected_merger_modules=8, min_full_vision_modules=20
    )
    assert shipped["vision_full_moved"] >= 20
    assert shipped["merger_full_moved"] >= 8


def test_differential_lr_trainer_factory_creates_expected_groups(tmp_path: Path) -> None:
    """DifferentialLRTrainer.create_optimizer must attach distinct LRs under Hugging Face Trainer."""
    arm1 = get_arm_config("merger_full")
    base = _MiniQwen3VL()
    peft_model = get_peft_model(
        base,
        LoraConfig(
            r=4,
            lora_alpha=4,
            target_modules=r".*(?:visual\.blocks\.\d+\.attn\.qkv|language_model\.q_proj)",
            modules_to_save=list(MERGER_MODULE_SUFFIXES),
        ),
    )
    DiffTrainer = make_differential_lr_trainer_class(Trainer)
    args = TrainingArguments(
        output_dir=str(tmp_path / "out"),
        learning_rate=arm1.lm_lora_lr,
        max_steps=10,
        per_device_train_batch_size=1,
        use_cpu=True,
        report_to=[],
    )
    trainer = DiffTrainer(model=peft_model, args=args, arm_config=arm1)
    opt = trainer.create_optimizer()
    lrs = {g["lr_bucket"]: g["lr"] for g in opt.param_groups}
    assert lrs == {"lm_lora": 5e-5, "vision_lora": 5e-5, "merger_full": 1e-5}


def test_vram_guard_triggers_clean_stop_on_cap_breach() -> None:
    """VramGuardCallback must flush cache and set should_save/should_training_stop past 25 GB."""
    flushes: List[int] = []
    mem_state = {"alloc": 26_000_000_000, "reserved": 27_000_000_000}

    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        memory_allocated=lambda: mem_state["alloc"],
        memory_reserved=lambda: mem_state["reserved"],
        empty_cache=lambda: flushes.append(1),
    )
    fake_torch = SimpleNamespace(cuda=fake_cuda)

    guard = VramGuardCallback(vram_cap_gb=25.0, hard_stop=True, torch_module=fake_torch)
    control = SimpleNamespace(should_save=False, should_training_stop=False)
    guard.on_step_end(None, SimpleNamespace(global_step=42), control)

    assert len(flushes) == 1
    assert guard.breached is True
    assert guard.breach_step == 42
    assert control.should_save is True
    assert control.should_training_stop is True


def test_vram_guard_uses_driver_usage_with_allocator_disabled() -> None:
    """Request a checkpoint when driver usage crosses the cap with zero allocator counters."""
    cuda = SimpleNamespace(
        is_available=lambda: True,
        memory_allocated=lambda: 0,
        memory_reserved=lambda: 0,
        mem_get_info=lambda: (2_000_000_000, 32_000_000_000),
    )
    guard = VramGuardCallback(vram_cap_gb=29.0, torch_module=SimpleNamespace(cuda=cuda))
    control = SimpleNamespace(should_save=False, should_training_stop=False)
    guard.on_step_end(None, SimpleNamespace(global_step=1), control)
    assert guard.peak_driver_used_gb == 30.0
    assert guard.breached and control.should_save and control.should_training_stop


def test_loss_alarm_and_warm_start_watch() -> None:
    """LossAlarmCallback must raise LossAlarmError on NaN or excessive loss."""
    cb = LossAlarmCallback(threshold=2.5, rule_description="test", run_label="test")
    cb.on_log(None, SimpleNamespace(global_step=10), SimpleNamespace(), logs={"loss": 1.2})
    with pytest.raises(LossAlarmError):
        cb.on_log(None, SimpleNamespace(global_step=20), SimpleNamespace(), logs={"loss": float("nan")})

    watch = WarmStartWatchCallback(step0_loss=1.25, run_label="test")
    watch.on_evaluate(None, SimpleNamespace(global_step=100), SimpleNamespace(), metrics={"eval_loss": 1.30})
    assert watch.consecutive_above == 1 and not watch.alerted
    watch.on_evaluate(None, SimpleNamespace(global_step=200), SimpleNamespace(), metrics={"eval_loss": 1.31})
    assert watch.consecutive_above == 2 and watch.alerted


def test_classify_lr_bucket_rejects_misconfigured_trainable_params() -> None:
    """classify_lr_bucket must fail loudly if frozen components accidentally become trainable."""
    with pytest.raises(ValueError):
        classify_lr_bucket("base_model.model.visual.merger.linear_fc1.weight", "lora")
    with pytest.raises(ValueError):
        classify_lr_bucket("base_model.model.visual.blocks.0.attn.qkv.lora_A.weight", "full_vision")
    with pytest.raises(ValueError):
        classify_lr_bucket("base_model.model.visual.patch_embed.proj.weight", "merger_full")
    with pytest.raises(ValueError):
        classify_lr_bucket("base_model.model.language_model.layers.0.weight", "full_vision")


def test_full_union_arm3_config_and_cli_parsing() -> None:
    """Arm 3 config must preserve Arm-2 architecture with 1,222 steps, 5% warmup, and 29 GB cap."""
    arm3 = get_full_union_arm_config()
    assert arm3.arm_id == "arm3_full_vision_union"
    assert arm3.vision_mode == "full_vision"
    assert arm3.dataset_profile == "full_union"
    assert arm3.max_steps == 1222
    assert arm3.warmup_ratio == 0.05
    assert arm3.lr_map() == {"lm_lora": 5e-5, "vision_full": 1.0e-5, "merger_full": 7.5e-6}
    assert arm3.vram_cap_gb == 29.0
    assert arm3.milestones == (400, 800, 1222)

    parsed = parse_args(["--vision-mode", "full_vision", "--dataset-profile", "full_union", "--smoke-only"])
    assert parsed.vision_mode == "full_vision"
    assert parsed.dataset_profile == "full_union"
    assert parsed.smoke_only is True
    assert parsed.vram_cap_gb is None


def test_deduplicate_union_rows_priority_leakage_and_lazy_dataset(tmp_path: Path) -> None:
    """Union deduplication must exclude layout_qa, prefer fuller/newer rows, assert zero val overlap, and decode JPEGs."""
    from PIL import Image

    s_new = DatasetSourceSpec(tag="novel_v1", repo_id="r/n1", revision="a" * 40, priority=0)
    s_mid = DatasetSourceSpec(tag="v25a", repo_id="r/v25a", revision="b" * 40, priority=1)
    s_old = DatasetSourceSpec(tag="v24a", repo_id="r/v24a", revision="c" * 40, priority=2)

    def _row(sha: str, source: str, task: str, answer: str) -> Dict[str, object]:
        return {
            "image_sha1": sha,
            "question": "Transcribe",
            "answer": answer,
            "task": task,
            "section": "page",
            "stem": sha,
            "label_source": source,
            "target_chars": len(answer),
            "target_tokens": len(answer),
            "image_width": 16,
            "image_height": 16,
            "source": source,
        }

    records, stats = deduplicate_union_rows(
        [
            (s_old, [_row("sha_shared", "arabic_editions", "fragment_transcribe", "old text"),
                     _row("sha_ktiv", "ktiv_transcription", "layout_qa", "2 columns"),
                     _row("sha_ktiv", "ktiv_transcription", "region_transcribe", "ktiv region"),
                     _row("sha_only_qa", "ktiv_transcription", "layout_qa", "1 column"),
                     _row("sha_empty", "pgp_edition_pages", "fragment_transcribe", "   ")]),
            (s_mid, [_row("sha_shared", "arabic_genizah", "fragment_transcribe", "new v25a text"),
                     _row("sha_ktiv", "ktiv_transcription", "fragment_transcribe", "full ktiv page")]),
            (s_new, [_row("sha_n1", "pgp_edition", "fragment_transcribe", "novel page")]),
        ],
        forbidden_shas={"sha_val_only"},
    )

    assert stats["unique_rows"] == 3
    assert stats["dropped_non_transcription"] == 2
    assert stats["dropped_empty_answer"] == 1
    by_sha = {r["image_sha1"]: (tag, r) for tag, r in records}
    # Newer v25a wins tie on fragment_transcribe over v24a; fragment_transcribe beats region_transcribe/layout_qa.
    assert by_sha["sha_shared"][0] == "v25a"
    assert by_sha["sha_shared"][1]["answer"] == "new v25a text"
    assert by_sha["sha_ktiv"][0] == "v25a"
    assert by_sha["sha_ktiv"][1]["task"] == "fragment_transcribe"
    assert "sha_only_qa" not in by_sha
    assert "sha_empty" not in by_sha

    # Leakage assertion must fire if any train sha appears in forbidden_shas.
    with pytest.raises(AssertionError, match="leakage"):
        deduplicate_union_rows(
            [(s_new, [_row("sha_leaked", "pgp_edition", "fragment_transcribe", "ok")])],
            forbidden_shas={"sha_leaked"},
        )

    # Verify UnionImagesOnceDataset decodes real JPEGs lazily per origin directory.
    dirs = {}
    for tag in ("novel_v1", "v25a", "v24a"):
        d = tmp_path / tag
        d.mkdir()
        dirs[tag] = d
    for tag, row in records:
        img = Image.new("RGB", (16, 16), color=(120, 90, 60))
        img.save(dirs[tag] / f"{row['image_sha1']}.jpg", format="JPEG")

    ds = UnionImagesOnceDataset(records, dirs, check_files=True)
    assert len(ds) == 3
    assert set(ds.column("image_sha1")) == {"sha_shared", "sha_ktiv", "sha_n1"}
    item0 = ds[0]
    assert item0["image"].size == (16, 16)
    assert item0["answer"] in {"new v25a text", "full ktiv page", "novel page"}


def test_arm5a_config_cli_and_union_hygiene() -> None:
    """Arm 5A config, CLI parsing, and deterministic union hygiene rules must behave exactly as specified."""
    arm5a = get_arm5a_config()
    assert arm5a.arm_id == "arm5a_highcap_lm_merger_union"
    assert arm5a.vision_mode == "lm_highcap_merger"
    assert arm5a.dataset_profile == "full_union_clean"
    assert arm5a.base_model_repo == ARM3_MERGED_REPO
    assert arm5a.base_model_revision == ARM3_MERGED_REVISION
    assert arm5a.use_warm_adapter is False
    assert arm5a.lora_r == 128
    assert arm5a.lora_alpha == 128
    assert arm5a.max_steps == 1202
    assert arm5a.lr_map() == {"lm_lora": 3.0e-5, "merger_full": 5.0e-6}
    assert arm5a.vram_cap_gb == 29.0

    parsed = parse_args([
        "--vision-mode", "lm_highcap_merger",
        "--dataset-profile", "full_union_clean",
        "--smoke-only",
    ])
    assert parsed.vision_mode == "lm_highcap_merger"
    assert parsed.dataset_profile == "full_union_clean"
    assert parsed.smoke_only is True

    # Hygiene rules: drop 1-line legacy_store_diplomatic, drop gap-dominated, repair duplicated tail, keep valid short.
    dup_block = "אבגדהוזחטיכלמנסעפצקרשתאבגדהוזחטיכלמנסעפצקרשתאבגדהוזחטיכלמנסעפצקרשתאבגדהוזחטיכלמנסעפצקרשת"
    records = [
        ("novel_v1", {"image_sha1": "s1", "source": "legacy_store_diplomatic", "answer": "שורה אחת ארוכה ללא שורות", "target_chars": 24}),
        ("novel_v1", {"image_sha1": "s2", "source": "legacy_store_diplomatic", "answer": "שורה א\nשורה ב\nשורה ג", "target_chars": 20}),
        ("v25a", {"image_sha1": "s3", "source": "pgp_edition_pages", "answer": "[...] א [...] ב [...] ג [...] ד [...] ה [...]", "target_chars": 45}),
        ("novel_v1", {"image_sha1": "s4", "source": "pgp_edition", "answer": dup_block + "\n" + dup_block, "target_chars": len(dup_block) * 2 + 1}),
        ("v25a", {"image_sha1": "s5", "source": "arabic_genizah", "answer": "بسم الله الرحمن الرحيم\nدفعت إلى قزمان قيراطين", "target_chars": 45}),
    ]
    cleaned, stats = apply_union_hygiene(records)
    assert stats == {
        "input_rows": 5,
        "kept_rows": 3,
        "dropped_flat_legacy": 1,
        "dropped_gap_dominated": 1,
        "repaired_duplicated_tail": 1,
    }
    by_sha = {r["image_sha1"]: r for _, r in cleaned}
    assert set(by_sha) == {"s2", "s4", "s5"}
    assert by_sha["s4"]["answer"] == dup_block
    assert by_sha["s4"]["target_chars"] == len(dup_block)


def test_arm5a_lm_highcap_merger_gates_and_param_groups() -> None:
    """lm_highcap_merger must train LM LoRA + 8 FP32 mergers while keeping all ViT blocks frozen."""
    cfg = get_arm5a_config()
    assert classify_lr_bucket("base_model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight", cfg.vision_mode) == "lm_lora"
    assert classify_lr_bucket("base_model.model.visual.merger.linear_fc1.modules_to_save.default.weight", cfg.vision_mode) == "merger_full"
    with pytest.raises(ValueError):
        classify_lr_bucket("base_model.model.visual.blocks.0.attn.qkv.lora_A.weight", cfg.vision_mode)
    with pytest.raises(ValueError):
        classify_lr_bucket("base_model.model.visual.blocks.26.attn.qkv.weight", cfg.vision_mode)

    # Mini end-to-end PEFT wrap, creation gate, grad flow gate (without patch_embed hook), and shipped movement gate.
    base = _MiniQwen3VL(dim=8)
    merger_mods = resolve_merger_module_names(base)
    peft_cfg = LoraConfig(
        r=4,
        lora_alpha=4,
        target_modules=r"language_model\.(q_proj|v_proj)$",
        modules_to_save=merger_mods,
    )
    model = get_peft_model(base, peft_cfg)
    counts = verify_creation_gate(model, cfg)
    assert counts["lm_lora"] == 2
    assert counts["merger_full"] == 8
    assert counts["vision_lora"] == 0
    assert counts["vision_full"] == 0

    groups = build_optimizer_param_groups(model.named_parameters(), cfg)
    buckets = {g["lr_bucket"] for g in groups}
    assert buckets == {"lm_lora", "merger_full"}
    assert groups[0]["lr_bucket"] == "lm_lora" and groups[0]["lr"] == pytest.approx(3.0e-5)

    # Forward + backward with frozen ViT must still populate nonzero grads on both LM LoRA and all 8 mergers.
    x = torch.randn(2, 1, 1, 2, 2)
    loss = model(x).pow(2).mean()
    loss.backward()
    grad_summary = verify_grad_flow_gate(model, cfg)
    assert grad_summary["lm_lora_max"] > 0
    assert grad_summary["merger_full_min"] > 0

    opt = torch.optim.AdamW(groups)
    opt.step()
    shipped = verify_shipped_movement_gate(model, cfg)
    assert shipped["lm_lora_nonzero"] > 0
    assert shipped["merger_full_moved"] == 8
    assert shipped["vision_lora_nonzero"] == 0
    assert shipped["vision_full_moved"] == 0


