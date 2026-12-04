# Final report: experiments section

Source for the report's Experiments and Results section and its appendix, with the scripts and
labels behind every number and figure. Section 5 is `experiments.tex`, the appendix subsections are
`appendix_experiments.tex`, and their citations are in `references_experiments.bib`; `main.tex`
includes them into the NeurIPS template.

| Path | Contents |
| --- | --- |
| `scripts/report_stats.py` | Paired McNemar tests and per-level accuracy for every evaluation in `output/manifest.json` |
| `scripts/plot_main_figures.py` | `figures/data_splits.pdf` and `figures/untrained.pdf` |
| `scripts/plot_difficulty.py` | `figures/difficulty.pdf` |
| `scripts/prepare_skill_checks.py` | Labelling batches for the two skill-usefulness checks |
| `scripts/prepare_sft_opd_labels.py` | Labelling batches for the SFT and OPD failure analysis |
| `analysis/skill_checks/` | Codebooks, blinded batches, keys and labels: does the skill contain the missing method (0.8B), and does a correct 2B answer already follow it |
| `analysis/sft_opd_labels/` | Codebook, blinded batches, key and labels for 218 SFT and OPD wrong answers |

The untrained 0.8B and 2B results, their failure labels and the GRPO-wording evaluations are read
from commit `31acc0a`, before the repository reorganization, with `git show`.

```bash
python final_report_template/scripts/report_stats.py
uv run --no-project --with matplotlib python final_report_template/scripts/plot_main_figures.py
uv run --no-project --with matplotlib python final_report_template/scripts/plot_difficulty.py
cd final_report_template && latexmk -pdf -outdir=build main.tex
```

## Overleaf and local editing

Overleaf project: https://www.overleaf.com/project/6b124a1d46b88a5b1bcd1296

This directory is the Git-tracked report source. The local editing checkout is
`/Users/yanzhenshen/Desktop/CS230/final_project/report-workspace/final_report_template/`.
It was initialized from PR #3, not from an Overleaf ZIP export. There is no automatic
bidirectional synchronization. Before uploading a changed file, compare it with the current
Overleaf version and preserve collaborators' edits. Commit source changes here and upload
only the changed source files and figures to Overleaf. Keep build artifacts local.

### Writing status (2026-12-03)

- Introduction and Related work: template instructions; substantive prose still to be written.
- Abstract, Dataset, Methods, Conclusion, Contributions and AI Disclosure: template text.
- Experiments and Results: substantive draft in `experiments.tex`.
- Appendix: prompt wording, skill-conditioned training comparisons, annotation protocol,
  hyperparameters and accuracy by difficulty in `appendix_experiments.tex`.
- Existing relevant bibliography: MATH, LoRA, DeepSeekMath, DAPO, on-policy distillation,
  Adam and McNemar. ResNet and Transformer are template examples.
- The draft's OPD main table uses step 40. Later checkpoint results need a separate update.

For today's writing, Introduction should define the procedural-skill input, mathematical
answer output, motivation, experimental question and key findings. Related work should
organize prior work around reusable skills/procedural guidance, mathematical reasoning
and reinforcement learning, and distillation for small language models. Specific new
citations still need to be researched and verified.
