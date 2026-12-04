"""Run one transfer ablation job on a Modal L4 GPU.

The container clones a branch (eric-ablations unless --branch says otherwise) and runs
grpo/run_ablation_job.py, which pushes results to that branch every minute and keeps model
files in the GitHub release. Launch it with:

    uvx modal run --detach grpo/modal_ablation.py --job smoke [--branch BRANCH]
"""

import subprocess
import sys
from pathlib import Path

import modal

BRANCH = "eric-ablations"
REPO_URL = "https://github.com/yanzhen4/small-lm-math-skills.git"
REPO_DIR = "/root/small-lm-math-skills"
CREDENTIAL_HELPER = (
    "credential.helper=!f() { echo username=x-access-token; echo password=$GH_TOKEN; }; f"
)
DAY_SECONDS = 24 * 60 * 60

# Same Python, torch, and pinned packages as the phase 1 and 2 Colab runs.
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git")
    .pip_install("torch==2.14.1")
    .pip_install_from_pyproject(
        str(Path(__file__).resolve().parents[1] / "pyproject.toml"),
        optional_dependencies=["train", "cuda"],
    )
)
app = modal.App("cs230-ablations", image=image)


def git(*args: str) -> None:
    """Run Git with the token supplied by a credential helper, never in a URL."""
    subprocess.run(["git", "-c", CREDENTIAL_HELPER, *args], check=True)


@app.function(gpu="L4", timeout=DAY_SECONDS, secrets=[modal.Secret.from_name("cs230-github")])
def run_job(job: str, branch: str = BRANCH) -> None:
    """Clone the branch, install the package, and run one named job from run_ablation_job.py."""
    git("clone", "--branch", branch, REPO_URL, REPO_DIR)
    git("-C", REPO_DIR, "config", "user.name", "CS230 Modal")
    git("-C", REPO_DIR, "config", "user.email", "cs230-modal@users.noreply.github.com")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", REPO_DIR], check=True
    )
    entrypoint = Path(REPO_DIR) / "grpo" / "run_ablation_job.py"
    if not entrypoint.is_file():
        entrypoint = Path(REPO_DIR) / "scripts" / "run_ablation_job.py"
    subprocess.run([sys.executable, "-u", str(entrypoint), job], cwd=REPO_DIR, check=True)
