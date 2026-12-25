"""Launch the Arm 4 GRPO smoke gate and formal 150-step pilot as separate ROCm processes."""

import fcntl
import os
import subprocess
import sys
from pathlib import Path

from dotenv import dotenv_values


def main() -> None:
    """Load ROCm workstation settings from ``.env``, reserve a lock, and run smoke + pilot."""
    repo = Path(__file__).resolve().parents[5]
    env = os.environ.copy()
    values = dotenv_values(env.get("ARM4_ENV_FILE", str(repo / ".env")), interpolate=False)
    for key in (
        "HIP_VISIBLE_DEVICES",
        "ARM3_GPU_PCI_BDF",
        "PYTHON_BIN",
        "WORK_ROOT",
        "VRAM_CAP_GB",
        "MAX_STEPS",
        "HSA_ENABLE_DXG_DETECTION",
        "MIOPEN_FIND_MODE",
        "HF_HUB_DISABLE_XET",
        "PYTORCH_NO_HIP_MEMORY_CACHING",
        "PYTORCH_HIP_ALLOC_CONF",
        "WANDB_API_KEY",
        "HF_TOKEN",
    ):
        if values.get(key):
            env.setdefault(key, values[key])
    if values.get("HF1_TOKEN"):
        env.setdefault("HF_TOKEN", values["HF1_TOKEN"])
    if not env.get("HIP_VISIBLE_DEVICES"):
        raise SystemExit("Set HIP_VISIBLE_DEVICES to the verified headless HIP index.")

    work = Path(env.get("WORK_ROOT", "~/genizah_work/vision_ablation")).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    env.setdefault("WANDB_DIR", str(work))
    env.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(repo), env.get("PYTHONPATH"))))

    command = [
        env.get("PYTHON_BIN", sys.executable),
        "-u",
        "-m",
        "src.finetuning.qwen_hebrew.rocm.grpo.run_grpo",
        "--work-root",
        str(work),
        "--vram-cap-gb",
        env.get("VRAM_CAP_GB", "29.0"),
    ]
    with (work / "grpo.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("[1/2] Arm 4 GRPO smoke gate (2 steps, G=2, checkpoint verification)", flush=True)
        subprocess.run([*command, "--smoke-only"], env=env, cwd=work, check=True)
        max_steps = env.get("MAX_STEPS", "150")
        print(f"[2/2] Starting Arm 4 GRPO pilot ({max_steps} steps, G=4, 4 pages/step)", flush=True)
        subprocess.run([*command, "--max-steps", max_steps], env=env, cwd=work, check=True)


if __name__ == "__main__":
    main()
