# Arm 4: Verifiable `-CER` GRPO (RLVR) on Top of Arm 3 Step 1222

Sequence-level RL post-training on the **headless 32 GB Radeon AI PRO R9700** targeting exposure bias, runaway repetition loops, short omissions, and low-confidence look-alike letter errors (*dalet/resh*, *bet/kaf*, *he/tav*) directly via exact character-error-rate reward.

## Architecture & VRAM Design (~15–17 GB Peak)

- **Base model:** Verified merged **Arm 3 step 1222** (`isaacmg/qwen3-vl-8b-hebrew-full-union-arm3-fullvis-rocm@4b44cb2a`), loaded in 4-bit LM + bf16 vision at the canonical `6.5–7.0 MP` resolution policy.
- **Trainable policy ($\pi_\theta$):** Arm 3's upgraded 576M vision/merger stack stays **100% frozen** (guaranteeing bit-identical visual weights on merge); a fresh **`r=16` LM LoRA** trains at `lr=1e-5` (cosine with 10% warmup, `adamw_8bit`).
- **Zero-VRAM reference policy ($\pi_{\text{ref}}$):** Exact frozen Arm 3 log-probabilities computed via `with model.disable_adapter():`, regularized by the non-negative float32 Schulman k3 KL estimator ($\beta = 0.04$).
- **Verifiable reward (`rewards.py`):**
  `reward = (1.0 - min(cer_strict, 2.0)) - 0.50*(hit_token_limit) - 0.50*(repetition_loop) - 0.25*(len_ratio < 0.25)`
- **Online cleanliness guard:** Drawn strictly from `full_union` `train.parquet` full pages (**60% Documentary Genizah, 25% KTIV, 15% Arabic Genizah**, 0 overlap with any `val.parquet` or benchmark). Pages whose best-of-4 rollout still exceeds `CER 0.45` (suspect/truncated targets) or whose rollouts tie (`std < 1e-4`) are skipped cleanly.

## Launching on the Headless R9700

Reuses Arm 3's unpacked `full_union` dataset cache under `~/genizah_work/vision_ablation` (zero image re-downloads):

```bash
git fetch origin novel-rows-v1 && git checkout -B grpo-arm4 origin/novel-rows-v1
rocm-smi --showmemuse   # confirm headless GPU index

HIP_VISIBLE_DEVICES=<headless_idx> \
PYTHON_BIN=/path/to/rocm-venv/bin/python \
  src/finetuning/qwen_hebrew/rocm/grpo/run_arm4_grpo.sh
```

- Runs a **2-step smoke gate** first (verifying generation, `-CER` scoring, `disable_adapter()` reference logprobs, LM-only gradient flow, and VRAM), then launches the **150-step pilot** (~18–24 hours, saving & pushing checkpoints at steps **50, 100, 150** to `isaacmg/qwen3-vl-8b-hebrew-arm4-grpo-rocm-ckpt` and final merged 16-bit to `isaacmg/qwen3-vl-8b-hebrew-arm4-grpo-rocm`).
- Live metrics logged to W&B project `qwen-hebrew-finetune` under run `genizah_arm4_grpo_rocm`.
