"""Launch the Arm 4c multimodal GRPO smoke gate and formal 75-step (150-update) ROCm run."""

import fcntl
import os
import subprocess
import sys
from pathlib import Path

from dotenv import dotenv_values


def main() -> None:
    """Load ROCm workstation settings from ``.env``, reserve a lock, and run Arm 4c smoke + train."""
    repo = Path(__file__).resolve().parents[5]
    env = os.environ.copy()
    values = dotenv_values(env.get("ARM4C_ENV_FILE", str(repo / ".env")), interpolate=False)
    for key in (
        "HIP_VISIBLE_DEVICES",
        "ARM3_GPU_PCI_BDF",
        "PYTHON_BIN",
        "WORK_ROOT",
        "VRAM_CAP_GB",
        "MAX_STEPS",
        "PPO_EPOCHS",
        "LEARNING_RATE",
        "KL_BETA",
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
        "--preset",
        "arm4c",
        "--work-root",
        str(work),
        "--vram-cap-gb",
        env.get("VRAM_CAP_GB", "29.0"),
    ]
    if env.get("PPO_EPOCHS"):
        command.extend(["--ppo-epochs", env["PPO_EPOCHS"]])
    if env.get("LEARNING_RATE"):
        command.extend(["--learning-rate", env["LEARNING_RATE"]])
    if env.get("KL_BETA"):
        command.extend(["--kl-beta", env["KL_BETA"]])

    with (work / "grpo_arm4c.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(
            "[1/2] Arm 4c multimodal GRPO smoke gate "
            "(2 steps, G=2, PPO-2, merger+top6-ViT+r64 grad & disable_adapter verification)",
            flush=True,
        )
        subprocess.run([*command, "--smoke-only"], env=env, cwd=work, check=True)
        max_steps = env.get("MAX_STEPS", "75")
        print(
            f"[2/2] Starting Arm 4c multimodal GRPO ({max_steps} rollout steps, PPO-2, "
            f"merger=5e-6, top6-ViT=3e-6, lm-r64=3e-5, kl_beta=0.025, max_kl_guard=0.06)",
            flush=True,
        )
        subprocess.run([*command, "--max-steps", max_steps], env=env, cwd=work, check=True)


if __name__ == "__main__":
    main()
