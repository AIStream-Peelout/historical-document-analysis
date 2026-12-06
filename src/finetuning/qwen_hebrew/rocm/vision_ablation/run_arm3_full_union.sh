#!/usr/bin/env bash
# Headless 32 GB R9700 launcher for Arm 3 (full_vision on the 9,776-row deduplicated full union).
# Pin HIP_VISIBLE_DEVICES to the headless GPU (check `rocm-smi --showmemuse` first) so it
# never collides with the display/ComfyUI card or falls back to DataParallel.
set -euo pipefail

if [ -z "${HIP_VISIBLE_DEVICES:-}" ]; then
  echo "ERROR: Please set HIP_VISIBLE_DEVICES=<headless_gpu_index> before running (check 'rocm-smi --showmemuse')." >&2
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
WORK_ROOT="${WORK_ROOT:-$HOME/genizah_work/vision_ablation}"
VRAM_CAP_GB="${VRAM_CAP_GB:-29.0}"
SESSION_HOURS="${SESSION_HOURS:-168.0}"

export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${PYTHONPATH:-.}"

echo "[1/2] Smoke gate: Arm 3 full_vision on full_union (2 steps, GPU=${HIP_VISIBLE_DEVICES}, VRAM cap ${VRAM_CAP_GB} GB)"
"${PYTHON_BIN}" -u -m src.finetuning.qwen_hebrew.rocm.vision_ablation.run_ablation \
    --vision-mode full_vision \
    --dataset-profile full_union \
    --work-root "${WORK_ROOT}" \
    --vram-cap-gb "${VRAM_CAP_GB}" \
    --smoke-only

echo "[2/2] Full run: Arm 3 full_vision on full_union (9,776 unique rows = 1,222 single-pass steps)"
"${PYTHON_BIN}" -u -m src.finetuning.qwen_hebrew.rocm.vision_ablation.run_ablation \
    --vision-mode full_vision \
    --dataset-profile full_union \
    --work-root "${WORK_ROOT}" \
    --vram-cap-gb "${VRAM_CAP_GB}" \
    --session-budget-hours "${SESSION_HOURS}"

echo "Arm 3 complete. Inspect ROCM_ABLATION_STATE.json under ${WORK_ROOT}/outputs_full_union_arm3_fullvis_rocm/."
