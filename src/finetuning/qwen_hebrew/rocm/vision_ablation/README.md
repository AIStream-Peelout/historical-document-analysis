# ROCm Multimodal Vision & Merger Ablation (`genizah_novel_v1` Workload)

Controlled single-variable ablation on the **32 GB Radeon AI PRO R9700** (display-attached, capped at **25 GB** allocated VRAM) designed to isolate how much cross-modal feature fusion (`visual.merger` + `visual.deepstack_merger_list`) and full vision-encoder tuning contribute to fine-grained historical OCR once coordinate-system shock is controlled via differential learning rates.

## Experimental Design (Zero Data Confounds)

Every arm uses the **exact immutable `novel-v1` workload** so results compare directly against the already-evaluated `novel-v1` step-326 baselines (Lambda and ROCm twins):

- **Warm start:** `isaacmg/qwen3-vl-8b-hebrew-v25a-ckpt@0a0e7e76` (step 1200)
- **Dataset:** `isaacmg/genizah_novel_v1@18fa0f8b` (2,608 rows over 1,184 pages; deterministic order SHA256 `cfb9a51c...`)
- **Schedule:** 326 optimizer steps, batch `1 × 8`, cosine with 3% warmup, `adamw_8bit`, 6.5–7 MP resolution, 12,288 context

| Arm | Flag | Vision Encoder | Mergers + DeepStack (160.5M) | Language Model | Expected Peak Alloc | Private HF Merged Repo |
|---|---|---|---|---|---:|---|
| Baseline (done) | `lora` | LoRA `r=16` (`5e-5`) | Frozen | LoRA `r=16` (`5e-5`) | 16.3 GB | `isaacmg/qwen3-vl-8b-hebrew-novel-v1` |
| **Arm 1** | `merger_full` | LoRA `r=16` (`5e-5`) | **Full bf16 (`1e-5`)** | LoRA `r=16` (`5e-5`) | ~17.0 GB | `isaacmg/qwen3-vl-8b-hebrew-novel-v1-arm1-merger-rocm` |
| **Arm 2** | `full_vision` | **`v2.5a` folded + Full bf16 (`1.5e-5`)** | **Full bf16 (`7.5e-6`)** | LoRA `r=16` (`5e-5`) | ~19.8 GB | `isaacmg/qwen3-vl-8b-hebrew-novel-v1-arm2-fullvis-rocm` |

## W&B Telemetry (`qwen-hebrew-finetune`)

In addition to standard trainer loss and eval loss, every run logs:

- `vision_ablation/lr/{lm_lora,vision_lora,vision_full,merger_full}` — live verification of differential LR cosine schedules
- `vision_ablation/grad_norm/{patch_embed,vit_early,vit_mid,vit_late,deepstack_0,deepstack_1,deepstack_2,final_merger,lm_lora}` — which vision and fusion layers carry gradient signal
- `vision_ablation/rel_frob/{...}` (every 25 steps) — relative Frobenius weight drift from step 0 per layer bucket
- `vision_ablation/vram_{alloc,reserved,peak_alloc,peak_reserved}_gb` — live VRAM footprint on the monitor-attached R9700

## Running on the ROCm Workstation

Reuse the validated `novel-v1` ROCm Python environment (with `HF_TOKEN` and `WANDB_API_KEY` set in the shell environment):

```bash
chmod +x src/finetuning/qwen_hebrew/rocm/vision_ablation/run_ablation_sequence.sh
PYTHON_BIN=/path/to/rocm-venv/bin/python \
  src/finetuning/qwen_hebrew/rocm/vision_ablation/run_ablation_sequence.sh
```

The launcher runs a **2-step smoke gate** for Arm 1 and Arm 2 first (verifying `< 25 GB` VRAM, nonzero gradients on all unfrozen groups, differential LR assignment, and checkpoint serialization) before starting the 326-step runs sequentially.

If a run stops at the session time budget or is interrupted, re-running the exact same command resumes deterministically from the newest complete checkpoint (verified by both `train_session.resume_problems` and `verify_param_group_lrs`).

## Evaluation Handoff (Back on the Mac Studio)

Once Arm 1 and Arm 2 finish and push their private `merged_16bit` repos, convert each to MLX 8-bit using the exact same protocol as `novel-v1` and evaluate on:
1. The **224-page open development panel** (`within-page CER difference` vs. `novel-v1` step 326 + error-class breakdown).
2. **Religious-140** (verifying that decoupling `merger_lr` eliminated `v1.9c`'s regression).
3. The **multi-edition two-scholar consensus slice** (separating genuine paleographic improvement from scholarly interpolation).
