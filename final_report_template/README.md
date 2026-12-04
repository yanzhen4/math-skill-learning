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
