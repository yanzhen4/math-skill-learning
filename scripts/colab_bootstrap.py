"""Clone the private project and initialize its shared Colab runner."""

import os
import subprocess
import sys
from pathlib import Path

REPO = "yanzhen4/cs230-self-derived-skills"
REPO_DIR = Path("/content/cs230-self-derived-skills")
HELPER = "credential.helper=!f() { echo username=x-access-token; echo password=$GH_TOKEN; }; f"


def bootstrap(run_name: str, needs_checkpoints: bool = False, training_backend: str = "grpo"):
    """Authenticate with Colab Secrets, prepare the checkout, and return an Experiment."""
    from google.colab import userdata

    os.environ["GH_TOKEN"] = userdata.get("GH_TOKEN")
    command = ["git", "-c", HELPER]
    if not (REPO_DIR / ".git").exists():
        subprocess.run(
            [*command, "clone", f"https://github.com/{REPO}.git", str(REPO_DIR)], check=True
        )
    else:
        subprocess.run([*command, "pull", "--ff-only"], cwd=REPO_DIR, check=True)
    os.chdir(REPO_DIR)
    subprocess.run(["git", "config", "user.name", "CS230 Colab"], check=True)
    subprocess.run(
        ["git", "config", "user.email", "cs230-colab@users.noreply.github.com"], check=True
    )
    sys.path.insert(0, str(REPO_DIR / "src"))
    from self_derived_skills.colab import setup

    return setup(run_name, needs_checkpoints, training_backend)
