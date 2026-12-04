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
    snapshots = {
        "train": Path("data/training/math/train.jsonl"),
        "dev": Path("data/testing/math/dev.jsonl"),
        "math500": Path("data/testing/math/math500.jsonl"),
    }
    counts = {name: len(path.read_text().splitlines()) for name, path in snapshots.items()}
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
            "checkpoint-eval",
            "skill-source-eval",
            "teacher-source-eval",
            "baseline-grpo",
            "skill-sft",
            "skill-pipeline",
            "skill-grpo",
            "probe",
        ],
    )
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--max-completion-length", type=int)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--revised-skills", action="store_true")
    parser.add_argument("--skills-run", default="skills-seed230")
    parser.add_argument("--sft-data-run", default="sonnet-sft-480-v1")
    parser.add_argument("--adapter-download-manifest", type=Path)
    parser.add_argument("--adapter-run", default="grpo-lr1e-5-60steps-seed230")
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd() / "src"))
    from self_derived_skills.colab import DRIVE_FOLDER, Experiment, validate_run_name

    validate_run_name(args.run_name)
    validate_run_name(args.adapter_run)
    output = Path("output/runs") / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    try:
        if args.workflow == "smoke":
            smoke(output)
            return
        installer = (
            "scripts/colab_install_sft.sh"
            if args.workflow == "skill-sft"
            else "scripts/colab_install.sh"
        )
        subprocess.run(["bash", installer], check=True)
        checkpoint_root = Path("/content/drive/MyDrive") / DRIVE_FOLDER
        if args.workflow in {"baseline-grpo", "skill-grpo", "skill-sft", "probe"} or (
            args.workflow == "checkpoint-eval" and not args.adapter_download_manifest
        ):
            if not checkpoint_root.is_dir():
                raise FileNotFoundError(f"Mount Drive with checkpoint folder: {checkpoint_root}")
        experiment = Experiment(args.run_name, checkpoint_root, sync_to_github=False)
        if args.workflow == "baseline-inference":
            experiment.baseline_inference(args.batch_size, published_score_check=False)
        elif args.workflow == "skill-source-eval":
            experiment.command(
                "skill/evaluate_source_skills.py",
                "--output-dir",
                output,
                "--skills-run",
                args.skills_run,
                *(["--revised-skills"] if args.revised_skills else []),
            )
        elif args.workflow == "teacher-source-eval":
            experiment.command(
                "skill/evaluate_teacher_sources.py",
                "--output-dir",
                output,
                "--skills-run",
                args.skills_run,
                *(
                    ["--max-completion-length", str(args.max_completion_length)]
                    if args.max_completion_length is not None
                    else []
                ),
            )
        elif args.workflow == "checkpoint-eval":
            adapter = checkpoint_root / args.adapter_run / "final_adapter"
            if args.adapter_download_manifest:
                import hashlib
                import shutil
                from urllib.request import urlopen

                adapter = Path("/content/eval-adapter")
                adapter.mkdir(exist_ok=True)
                manifest = json.loads(args.adapter_download_manifest.read_text())
                for filename in ("adapter_config.json", "adapter_model.safetensors"):
                    entry = manifest[filename]
                    target = adapter / filename
                    with urlopen(entry["url"], timeout=120) as response, target.open("wb") as f:
                        shutil.copyfileobj(response, f)
                    if target.stat().st_size != entry["size"]:
                        raise ValueError(f"Adapter size mismatch: {filename}")
                    entry["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
                (output / "adapter_source.json").write_text(
                    json.dumps(
                        {
                            "run": args.adapter_run,
                            "files": {
                                k: {f: v[f] for f in ("drive_id", "size", "sha256")}
                                for k, v in manifest.items()
                            },
                        },
                        indent=2,
                    )
                )
            if not (adapter / "adapter_config.json").is_file():
                raise FileNotFoundError(f"Missing adapter: {adapter}")
            experiment.evaluate("math500", "math500", adapter, args.batch_size)
        elif args.workflow == "skill-sft":
            experiment.sft(args.sft_data_run, args.max_steps, args.learning_rate)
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
