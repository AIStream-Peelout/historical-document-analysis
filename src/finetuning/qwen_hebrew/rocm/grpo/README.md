# Arm 4 / Arm 4b: Verifiable `-CER` GRPO (RLVR) on Top of Arm 3 Step 1222

Sequence-level RL post-training on the **headless 32 GB Radeon AI PRO R9700** targeting exposure bias, runaway repetition loops, short omissions, and low-confidence look-alike letter errors (*dalet/resh*, *bet/kaf*, *he/tav*) directly via exact character-error-rate reward.

## Presets: Arm 4a (Completed Pilot) vs. Arm 4b (Dosed Run)

| Parameter | `arm4` (Completed Pilot) | `arm4b` (Next Round) | Why Changed |
|---|---|---|---|
| Base checkpoint | Arm 3 step 1222 (`4b44cb2a`) | Arm 3 step 1222 (`4b44cb2a`) | Clean comparison against frozen Arm 3 reference |
| LoRA rank / alpha | `r=16, alpha=16` (1x) | `r=16, alpha=32` (**2x**) | Faster `lora_B` escape from zero init |
| Peak LM LoRA LR | `1e-5` | **`5e-5`** (5x) | Matches Arm 3 LM LoRA LR; Arm 4a only reached `KL=0.00034` |
| Schulman k3 `kl_beta` | `0.04` | **`0.01`** (4x lighter) | Targets healthy `KL ~ 0.005–0.025` with `max_kl_guard=0.15` |
| PPO inner epochs | `1` (ratio always `1.0`) | **`2`** (`clip_eps=0.20` active) | 2x gradient updates per rollout batch, zero extra VRAM |
| Rollout steps (opt updates) | `150` (`150`) | **`250`** (**`500`** updates) | Checkpoints every 50 steps (`50, 100, 150, 200, 250`) |
| Group rollout generation | Sequential (`G` calls) | **Batched** (`num_return_sequences=G` + OOM chunk fallback) | ~4–6x faster generation with safe VRAM fallback |
| Live dosing telemetry | `kl`, `grad_norm` | + **`lora_b_median_norm`**, **`clip_frac`**, **`tokens_per_sec`** | Live visibility into policy movement and speed |
| Private HF repos | `arm4-grpo-rocm{,-ckpt}` | `arm4b-grpo-rocm{,-ckpt}` | Isolated from Arm 4a outputs and checkpoints |

## Architecture & VRAM Design (~17–19 GB Peak)

- **Base model:** Verified merged **Arm 3 step 1222** (`isaacmg/qwen3-vl-8b-hebrew-full-union-arm3-fullvis-rocm@4b44cb2a`), loaded in 4-bit LM + bf16 vision at the canonical `6.5–7.0 MP` resolution policy.
- **Trainable policy:** Arm 3's upgraded 576M vision/merger stack stays **100% frozen** (guaranteeing bit-identical visual weights on merge); a fresh **`r=16` LM LoRA** trains with `adamw_8bit` + cosine schedule.
- **Zero-VRAM reference policy:** Exact frozen Arm 3 log-probabilities computed via `with model.disable_adapter():`, regularized by the non-negative float32 Schulman k3 KL estimator.
- **Zero-extra-VRAM PPO-2:** Epoch 0 caches compact `(input_ids, pixel_values, r_ids, logp_old, logp_ref, resp_mask)` tensors on CPU RAM (~200 MB/step) and replays Epoch 1 one rollout at a time on GPU without regenerating or recomputing `disable_adapter()` reference logits.
- **Verifiable reward (`rewards.py`):**
  `reward = (1.0 - min(cer_strict, 2.0)) - 0.50*(hit_token_limit) - 0.50*(repetition_loop) - 0.25*(len_ratio < 0.25)`
- **Safety guards:** Online cleanliness filter (`best_of_4_cer <= 0.45`), VRAM ceiling (`29.0 GB`), and KL circuit breaker (`mean_kl > 0.15` for 3 consecutive steps saves & stops cleanly).

## Launching Arm 4b on the Headless R9700

Reuses Arm 3's unpacked `full_union` dataset cache under `~/genizah_work/vision_ablation` (zero image re-downloads):

```bash
git fetch origin novel-rows-v1 && git checkout -B grpo-arm4b origin/novel-rows-v1
rocm-smi --showmemuse   # confirm headless GPU index

# Option 1: .env-driven launcher (mirrors launch_arm4.py)
.venv/bin/python -m src.finetuning.qwen_hebrew.rocm.grpo.launch_arm4b

# Option 2: Direct shell launcher
HIP_VISIBLE_DEVICES=<headless_idx> \
PYTHON_BIN=/path/to/rocm-venv/bin/python \
  src/finetuning/qwen_hebrew/rocm/grpo/run_arm4b_grpo.sh
```

- Runs a **2-step smoke gate** first (verifying batched generation, PPO Epoch 2, `-CER` scoring, `disable_adapter()` reference logprobs, LM-only gradient flow, and VRAM), then launches the **250-step / 500-update run** (~30–35 hours, saving & pushing checkpoints at steps **50, 100, 150, 200, 250** to `isaacmg/qwen3-vl-8b-hebrew-arm4b-grpo-rocm-ckpt` and final merged 16-bit to `isaacmg/qwen3-vl-8b-hebrew-arm4b-grpo-rocm`).
- Live metrics logged to W&B project `qwen-hebrew-finetune` under run `genizah_arm4b_grpo_rocm`.
