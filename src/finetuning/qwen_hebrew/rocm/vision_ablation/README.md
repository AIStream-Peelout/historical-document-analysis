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
| **Arm 1** | `merger_full` | LoRA `r=16` (`5e-5`) | **Full FP32 weights (`1e-5`)** | LoRA `r=16` (`5e-5`) | ~17.0 GB | `isaacmg/qwen3-vl-8b-hebrew-novel-v1-arm1-merger-rocm` |
| **Arm 2** | `full_vision` | **`v2.5a` folded + Full FP32 weights (`1.5e-5`)** | **Full FP32 weights (`7.5e-6`)** | LoRA `r=16` (`5e-5`) | ~19.8 GB | `isaacmg/qwen3-vl-8b-hebrew-novel-v1-arm2-fullvis-rocm` |
| **Arm 3 (`full_union`)** | `full_vision` + `--dataset-profile full_union` | **`v2.5a` folded + full FP32 weights (`1.0e-5`)** | **Full FP32 weights (`7.5e-6`)** | LoRA `r=16` (`5e-5`) | 29 GB cap | `isaacmg/qwen3-vl-8b-hebrew-full-union-arm3-fullvis-rocm` |

## Arm 3: Full-Union Full-Vision Run (`--dataset-profile full_union`)

Follow-up to Arm 2 (which proved `+0.0160` trained-page absorption on `novel-v1` but overfitted 1,184 repeated pages and forgot Religious-140 / Arabic without replay). Arm 3 keeps the **exact Arm-2 architecture** and trains for **1 exact single pass** over the deterministic deduplicated union of `v24a`, `v25a`, and `novel_v1` `train.parquet` splits:

- **9,776 unique pure-transcription rows = 1,222 exact steps** at batch `1 × 8` (zero page repeats, `layout_qa` excluded, **0 validation overlap** across all three repos):
  - Documentary Genizah (`pgp_edition_pages` + `novel_v1`): **3,406** (34.8%)
  - KTIV Literary (`ktiv_transcription` full pages + section/region/line crops): **3,424** (35.0%)
  - Arabic Genizah (`arabic_genizah` + `arabic_editions`): **915** (9.4%)
  - External Arabic (`muharaf`, `baybars`, `agapet`, `iskandar`): **2,031** (20.8%)
- **Schedule fixes from Arm 2's telemetry:** `5%` warmup (62 steps vs. 10 in Arm 2) and gentler `1.0e-5` ViT LR (`7.5e-6` mergers, `5e-5` LM LoRA), saving & evaluating every 100 steps (Hub checkpoints pushed continuously, ready for mid-run evaluation at steps 400 / 800 / 1222).

On the two-card WSL workstation, the Gigabyte R9700 is at PCI address
`0000:09:00.0`. Check the current HIP ordinal after reboot. Set
`HIP_VISIBLE_DEVICES` and `ARM3_GPU_PCI_BDF` in the repository's local `.env`.
The launcher also reads `HF_TOKEN` (or `HF1_TOKEN`), `WANDB_API_KEY`, and the
ROCm settings from that file. An explicit environment variable takes precedence.

```bash
source /home/novelrocm/venv/bin/activate
bash src/finetuning/qwen_hebrew/rocm/vision_ablation/run_arm3_full_union.sh
```

Each training process checks the GPU assignment. Trainable full vision and
merger weights use FP32 storage and BF16 compute. The smoke run writes
`smoke_outputs_full_union_arm3_fullvis_rocm/checkpoint-2` under `WORK_ROOT`.
The formal run starts in a fresh process and keeps three rolling local saves
under `outputs_full_union_arm3_fullvis_rocm`. Rerun the same command to resume
from the newest complete formal checkpoint.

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
