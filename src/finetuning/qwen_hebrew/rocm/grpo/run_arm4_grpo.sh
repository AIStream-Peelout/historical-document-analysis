#!/usr/bin/env bash
# Headless 32 GB R9700 launcher for Arm 4 (-CER GRPO on top of Arm 3 step 1222).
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
MAX_STEPS="${MAX_STEPS:-150}"

export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${PYTHONPATH:-.}"

echo "[1/2] Smoke gate: Arm 4 GRPO (2 steps, G=2, GPU=${HIP_VISIBLE_DEVICES}, VRAM cap ${VRAM_CAP_GB} GB)"
"${PYTHON_BIN}" -u -m src.finetuning.qwen_hebrew.rocm.grpo.run_grpo \
    --work-root "${WORK_ROOT}" \
    --vram-cap-gb "${VRAM_CAP_GB}" \
    --smoke-only

echo "[2/2] Pilot run: Arm 4 GRPO (${MAX_STEPS} steps, G=4, 4 pages/step)"
"${PYTHON_BIN}" -u -m src.finetuning.qwen_hebrew.rocm.grpo.run_grpo \
    --work-root "${WORK_ROOT}" \
    --max-steps "${MAX_STEPS}" \
    --vram-cap-gb "${VRAM_CAP_GB}"

echo "Arm 4 GRPO complete. Inspect ROCM_GRPO_STATE.json under ${WORK_ROOT}/outputs_arm4_grpo_rocm/."
