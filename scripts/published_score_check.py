"""Run the optional lm-eval published-protocol check in a separate environment."""

import argparse
import subprocess
import sys


def main() -> None:
    """Install the isolated evaluator and run its four-shot MATH-500 protocol."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv==0.13.7"], check=True)
    subprocess.run(
        ["uv", "venv", "-q", "--allow-existing", "--system-site-packages", "/content/lm_eval_env"],
        check=True,
    )
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "-q",
            "--python",
            "/content/lm_eval_env/bin/python",
            "lm-eval[math]==0.4.13",
        ],
        check=True,
    )
    subprocess.run(
        [
            "/content/lm_eval_env/bin/python",
            "-m",
            "lm_eval",
            "--model",
            "hf",
            "--model_args",
            "pretrained=Qwen/Qwen3.5-0.8B,revision=2fc06364715b967f1860aea9cf38778875588b17,dtype=float32",
            "--tasks",
            "minerva_math500",
            "--batch_size",
            "16",
            "--device",
            "cuda",
            "--output_path",
            args.output_dir,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
