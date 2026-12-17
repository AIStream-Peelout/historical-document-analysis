#!/usr/bin/env bash
# Sequential ROCm launcher for the Qwen3-VL-8B vision/merger ablation on the 32 GB R9700.
# Runs 2-step VRAM/gradient smoke gates for both arms first, then Arm 1 (merger_full)
# followed by Arm 2 (full_vision), logging all metrics to W&B project qwen-hebrew-finetune.
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
WORK_ROOT="${WORK_ROOT:-$HOME/genizah_work/vision_ablation}"
VRAM_CAP_GB="${VRAM_CAP_GB:-25.0}"
SESSION_HOURS="${SESSION_HOURS:-20.0}"

export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${PYTHONPATH:-.}"

echo "[1/4] Smoke gate: Arm 1 (merger_full, 2 steps, VRAM cap ${VRAM_CAP_GB} GB)"
"${PYTHON_BIN}" -u -m src.finetuning.qwen_hebrew.rocm.vision_ablation.run_ablation \
    --vision-mode merger_full \
    --work-root "${WORK_ROOT}" \
    --vram-cap-gb "${VRAM_CAP_GB}" \
    --smoke-only

echo "[2/4] Smoke gate: Arm 2 (full_vision, 2 steps, VRAM cap ${VRAM_CAP_GB} GB)"
"${PYTHON_BIN}" -u -m src.finetuning.qwen_hebrew.rocm.vision_ablation.run_ablation \
    --vision-mode full_vision \
    --work-root "${WORK_ROOT}" \
    --vram-cap-gb "${VRAM_CAP_GB}" \
    --smoke-only

echo "[3/4] Full run: Arm 1 (merger_full, 326 steps)"
"${PYTHON_BIN}" -u -m src.finetuning.qwen_hebrew.rocm.vision_ablation.run_ablation \
    --vision-mode merger_full \
    --work-root "${WORK_ROOT}" \
    --vram-cap-gb "${VRAM_CAP_GB}" \
    --session-budget-hours "${SESSION_HOURS}"

echo "[4/4] Full run: Arm 2 (full_vision, 326 steps)"
"${PYTHON_BIN}" -u -m src.finetuning.qwen_hebrew.rocm.vision_ablation.run_ablation \
    --vision-mode full_vision \
    --work-root "${WORK_ROOT}" \
    --vram-cap-gb "${VRAM_CAP_GB}" \
    --session-budget-hours "${SESSION_HOURS}"

echo "Both arms complete. Inspect ROCM_ABLATION_STATE.json under ${WORK_ROOT}/outputs_novel_v1_arm*_rocm/."
