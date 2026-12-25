# Arm 4 / Arm 4b / Arm 4c: Verifiable `-CER` GRPO (RLVR) on Top of Arm 3 Step 1222

Sequence-level RL post-training on the **headless 32 GB Radeon AI PRO R9700** targeting exposure bias, runaway repetition loops, short omissions, and look-alike letter errors (*dalet/resh*, *bet/kaf*, *he/tav*) directly via exact character-error-rate reward.

## Presets & Empirical Progression

| Parameter | `arm4` (Pilot) | `arm4b` (Step 50 Winner / Step 102 KL Drift) | **`arm4c` (Multimodal GRPO — Next Round)** |
|---|---|---|---|
| Base checkpoint | Arm 3 step 1222 (`4b44cb2a`) | Arm 3 step 1222 (`4b44cb2a`) | Arm 3 step 1222 (`4b44cb2a`) |
| Trainable params | `~43M` (LM `r=16` only) | `~43M` (LM `r=16` only) | **`~428M` (10×)**: Merger (`160.5M`) + top 6 ViT `blocks.21..26` (`~95M`) + LM `r=64` (`~172M`) |
| LoRA rank / alpha | `r=16, alpha=16` | `r=16, alpha=32` | **`r=64, alpha=64`** |
| Differential LRs | `1e-5` (LM) | `5e-5` (LM) | **`3e-5` (LM) / `5e-6` (merger) / `3e-6` (top 6 ViT)** |
| Schulman k3 `kl_beta` | `0.04` | `0.01` | **`0.025`** |
| KL circuit breaker | `0.15` | `0.15` (tripped at step 102) | **`0.06`** (3 consecutive steps) |
| Advantage noise floor | `1e-4` | `1e-4` | **`0.02`** (skips near-tied clean groups) |
| Rollout steps / PPO | `150` / PPO-1 (`150` opt) | `250` / PPO-2 (best at step 50) | **`75` / PPO-2 (`150` opt, cosine to 0)** |
| Checkpoint cadence | every `50` steps | every `50` steps | **every `15` steps (`15, 30, 45, 60, 75`)** |
| Merged export | LM LoRA merge | LM LoRA merge | `save_pretrained_merged` + `sync_full_weights_to_merged` (preserves trained full-weight biases) |
| Private HF repos | `arm4-grpo-rocm{,-ckpt}` | `arm4b-grpo-rocm-step{50,102}` | `arm4c-grpo-rocm{,-ckpt}` |

### Empirical Results So Far (Matched 4-Model Eval)
- **Arm 3 step 1222:** PGP-131 `0.1345` (`JA-82 0.1370`), Religious-140 `0.1610` (`139/140`), Arabic covered `read` LER `0.4804`.
- **Arm 4a step 150 (`KL=0.00034`):** PGP-131 `0.1331` (`JA-82 0.1367`), Religious-140 `0.1607` (`137/140`), Arabic `0.4577`.
- **Arm 4b step 50 (`KL≈0.025`, current flagship):** PGP-131 **`0.1280`** (`JA-82 0.1321`), Religious-140 **`140/140`** (`0.1617`), Arabic `read` LER **`0.4256`** (`0.4024` common matched). Slashed `ins_15+` by 92% (`9.64 → 0.76`), while `sub` barely moved (`6.78 → 6.67`) because vision/merger were frozen.
- **Arm 4b step 102 (`KL>0.15`, rejected):** Drifted after LR stayed hot at `4–5e-5` past step 50 (`PGP 0.1471`, `Religious 132/140`, Arabic length ratio collapsed `0.969 → 0.872`).

## Architecture & VRAM Design for Arm 4c (~20–22 GB Peak)

- **FP32 visual full weights + BF16 compute:** Unfrozen merger (`12` leaf modules, `24` tensors) and top 6 ViT blocks (`blocks.21..26`) are wrapped in PEFT `ModulesToSaveWrapper`, cast to float32 via `cast_full_weights_to_float32` so `3e-6 / 5e-6` updates never round away in BF16, and executed under `torch.amp.autocast(cuda, bfloat16)`.
- **Zero-extra-model reference policy:** `with model.disable_adapter():` automatically reverts **both** LM LoRA and `ModulesToSaveWrapper` to the frozen Arm 3 originals (`+2.6 GB` VRAM overhead for the frozen copies vs. `+16 GB` for a second model).
- **Exact merged export:** Uses `save_pretrained_merged` followed by `sync_full_weights_to_merged` and direct private `upload_folder` so all trained merger/ViT weights and biases survive BF16 export intact.

## Launching Arm 4c on the Headless R9700

Reuses Arm 3's unpacked `full_union` dataset cache under `~/genizah_work/vision_ablation` (zero image re-downloads):

```bash
git fetch origin novel-rows-v1 && git checkout -B grpo-arm4c origin/novel-rows-v1
rocm-smi --showmemuse   # confirm headless GPU index

# Option 1: .env-driven launcher (mirrors launch_arm4b.py)
.venv/bin/python -m src.finetuning.qwen_hebrew.rocm.grpo.launch_arm4c

# Option 2: Direct shell launcher
HIP_VISIBLE_DEVICES=<headless_idx> \
PYTHON_BIN=/path/to/rocm-venv/bin/python \
  src/finetuning/qwen_hebrew/rocm/grpo/run_arm4c_grpo.sh
```

- Runs a **2-step smoke gate** first (verifying batched generation, PPO-2, gradient flow into LM `r=64` + merger + top 6 ViT, zero gradients on `blocks.0..20`, `disable_adapter()` reference parity, and VRAM), then launches the **75-step / 150-update run** (~10–12 hours, saving checkpoints at steps **15, 30, 45, 60, 75** to `isaacmg/qwen3-vl-8b-hebrew-arm4c-grpo-rocm-ckpt` and final merged 16-bit to `isaacmg/qwen3-vl-8b-hebrew-arm4c-grpo-rocm`).
- Live metrics logged to W&B project `qwen-hebrew-finetune` under run `genizah_arm4c_grpo_rocm` (including `grpo/merger_rel_delta` and `grpo/vision_top_rel_delta`).
