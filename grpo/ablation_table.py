"""Print every finished ablation evaluation as one Markdown table."""

import json
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "output/runs/ablations"


def main() -> None:
    """Read each job's evaluation summaries and print one row per evaluation."""
    print("| Job | Eval | Model | Adapter | n | Accuracy | Cluster avg | Truncated |")
    print("|---|---|---|---|---:|---:|---:|---:|")
    for path in sorted(RUNS.glob("*/*/summary.json")):
        s = json.loads(path.read_text())
        print(
            f"| {path.parent.parent.name} | {path.parent.name} | {s['model'].split('/')[-1]} "
            f"| {s['adapter_name'] or '-'} | {s['n']} | {s['accuracy']:.1%} "
            f"| {s['cluster_macro_accuracy']:.1%} | {s['truncated_frac']:.1%} |"
        )


if __name__ == "__main__":
    main()
