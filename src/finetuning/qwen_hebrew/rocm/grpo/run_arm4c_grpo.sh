#!/usr/bin/env bash
# Headless 32 GB R9700 launcher for Arm 4c (multimodal -CER GRPO: merger + top 6 ViT + r=64 LM LoRA).
# Pin HIP_VISIBLE_DEVICES to the headless GPU (check `rocm-smi --showmemuse` first).
# Reuses Arm 3's unpacked full_union cache under $WORK_ROOT by default (zero re-download).
set -euo pipefail

if [ -z "${HIP_VISIBLE_DEVICES:-}" ]; then
  echo "ERROR: Please set HIP_VISIBLE_DEVICES=<headless_gpu_index> before running (check 'rocm-smi --showmemuse')." >&2
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
WORK_ROOT="${WORK_ROOT:-$HOME/genizah_work/vision_ablation}"
VRAM_CAP_GB="${VRAM_CAP_GB:-29.0}"
MAX_STEPS="${MAX_STEPS:-75}"

export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${PYTHONPATH:-.}"

echo "[1/2] Smoke gate: Arm 4c multimodal GRPO (2 steps, G=2, PPO-2, GPU=${HIP_VISIBLE_DEVICES}, VRAM cap ${VRAM_CAP_GB} GB)"
"${PYTHON_BIN}" -u -m src.finetuning.qwen_hebrew.rocm.grpo.run_grpo \
    --preset arm4c \
    --work-root "${WORK_ROOT}" \
    --vram-cap-gb "${VRAM_CAP_GB}" \
    --smoke-only

echo "[2/2] Full run: Arm 4c multimodal GRPO (${MAX_STEPS} steps, PPO-2 = $((MAX_STEPS * 2)) updates, merger+top6-ViT+r64)"
"${PYTHON_BIN}" -u -m src.finetuning.qwen_hebrew.rocm.grpo.run_grpo \
    --preset arm4c \
    --work-root "${WORK_ROOT}" \
    --max-steps "${MAX_STEPS}" \
    --vram-cap-gb "${VRAM_CAP_GB}"

echo "Arm 4c GRPO complete. Inspect ROCM_GRPO_STATE.json under ${WORK_ROOT}/outputs_arm4c_grpo_rocm/."
