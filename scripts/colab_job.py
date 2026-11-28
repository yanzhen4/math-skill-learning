"""Remote entry point for local-terminal Colab jobs."""

import argparse
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path


def smoke(output: Path) -> None:
    """Fit a small regression model on CUDA and check the versioned project data."""
    import torch

    assert torch.cuda.is_available(), "Colab did not provide a CUDA GPU"
    torch.manual_seed(230)
    device = torch.device("cuda")
    x = torch.randn(256, 8, device=device)
    target = x @ torch.arange(1, 9, device=device, dtype=torch.float32).reshape(8, 1)
    model = torch.nn.Linear(8, 1).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    initial = float(torch.nn.functional.mse_loss(model(x), target).item())
    started = time.monotonic()
    for _ in range(100):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), target)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    final = float(torch.nn.functional.mse_loss(model(x), target).item())
    assert final < initial * 0.001, (initial, final)
    counts = {
        name: sum(1 for _ in open(f"data/datasets/{name}.jsonl"))
        for name in ("train", "dev", "math500")
    }
    assert counts == {"train": 6493, "dev": 1000, "math500": 500}
    result = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "steps": 100,
        "initial_loss": initial,
        "final_loss": final,
        "training_seconds": time.monotonic() - started,
        "dataset_counts": counts,
        "passed": True,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "smoke.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def main() -> None:
    """Execute a workflow and package its non-model outputs even on failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "workflow",
        choices=[
            "smoke",
            "baseline-inference",
            "baseline-grpo",
            "skill-pipeline",
            "skill-grpo",
            "probe",
        ],
    )
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--skills-run", default="skills-seed230")
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd() / "src"))
    from self_derived_skills.colab import DRIVE_FOLDER, Experiment, validate_run_name

    validate_run_name(args.run_name)
    output = Path("data/runs") / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    try:
        if args.workflow == "smoke":
            smoke(output)
            return
        subprocess.run(["bash", "scripts/colab_install.sh"], check=True)
        checkpoint_root = Path("/content/drive/MyDrive") / DRIVE_FOLDER
        if args.workflow in {"baseline-grpo", "skill-grpo", "probe"}:
            if not checkpoint_root.is_dir():
                raise FileNotFoundError(f"Mount Drive with checkpoint folder: {checkpoint_root}")
        experiment = Experiment(args.run_name, checkpoint_root, sync_to_github=False)
        if args.workflow == "baseline-inference":
            experiment.baseline_inference(args.batch_size, published_score_check=False)
        elif args.workflow in {"baseline-grpo", "skill-grpo"}:
            experiment.grpo(
                args.max_steps,
                args.batch_size,
                args.skills_run if args.workflow == "skill-grpo" else None,
            )
        elif args.workflow == "skill-pipeline":
            experiment.skill_pipeline(args.max_steps, args.batch_size)
        else:
            experiment.probe(args.max_steps)
    finally:
        archive = Path(os.environ.get("CS230_RESULT_ARCHIVE", "/content/cs230-results.tar.gz"))
        with tarfile.open(archive, "w:gz") as tar:
            for path in output.rglob("*"):
                if path.is_file() and path.suffix in {".json", ".jsonl", ".txt", ".csv", ".md"}:
                    tar.add(path, arcname=str(path), recursive=False)
        print(f"Results packaged: {archive}", flush=True)


if __name__ == "__main__":
    main()
