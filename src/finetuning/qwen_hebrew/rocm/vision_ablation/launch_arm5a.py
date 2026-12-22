"""Launch the Arm 5A smoke test and formal run as separate ROCm processes."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys

from dotenv import dotenv_values


def main() -> None:
    """Load training settings, reserve the work directory, and run both Arm 5A stages."""
    repo = Path(__file__).resolve().parents[5]
    env = os.environ.copy()
    values = dotenv_values(env.get("ARM5A_ENV_FILE", str(repo / ".env")), interpolate=False)
    for key in (
        "HIP_VISIBLE_DEVICES", "ARM5A_GPU_PCI_BDF", "ARM3_GPU_PCI_BDF", "PYTHON_BIN", "WORK_ROOT",
        "VRAM_CAP_GB", "SESSION_HOURS", "HSA_ENABLE_DXG_DETECTION", "MIOPEN_FIND_MODE",
        "HF_HUB_DISABLE_XET", "PYTORCH_NO_HIP_MEMORY_CACHING", "PYTORCH_HIP_ALLOC_CONF",
        "WANDB_API_KEY", "HF_TOKEN",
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
        env.get("PYTHON_BIN", sys.executable), "-u", "-m",
        "src.finetuning.qwen_hebrew.rocm.vision_ablation.run_ablation",
        "--vision-mode", "lm_highcap_merger", "--dataset-profile", "full_union_clean",
        "--work-root", str(work), "--vram-cap-gb", env.get("VRAM_CAP_GB", "29.0"),
    ]
    with (work / "ablation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("[1/2] Arm 5A smoke test (2 optimizer steps and a checkpoint)", flush=True)
        subprocess.run([*command, "--smoke-only"], env=env, cwd=work, check=True)
        print("[2/2] Starting formal Arm 5A training (1,202 steps)", flush=True)
        subprocess.run(
            [*command, "--session-budget-hours", env.get("SESSION_HOURS", "168.0")],
            env=env, cwd=work, check=True,
        )


if __name__ == "__main__":
    main()
