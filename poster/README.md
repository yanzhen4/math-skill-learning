# Poster

The poster is 30 x 20 in. There are three versions, each with a template that holds its text and
layout and the PDF built from it:

| Version | Template | PDF | Layout |
| --- | --- | --- | --- |
| 1 | [`template.html`](template.html) | [`poster.pdf`](poster.pdf) | Introduction, related work, experiment, results, error analysis, and conclusion |
| 2 | [`template_v2.html`](template_v2.html) | [`poster_v2.pdf`](poster_v2.pdf) | Less text, with diagrams of the three training methods and a before and after training error analysis |
| 3 | [`template_v3.html`](template_v3.html) | [`poster_v3.pdf`](poster_v3.pdf) | Version 2 with the least text and no conclusion section |

[`build_poster.py`](build_poster.py) fills in the results table, the charts, and the QR code from
[`output/`](../output/). It also checks every number quoted in the text against those results,
then prints the PDF with Google Chrome.

```bash
uv run --no-project --with pymupdf --with qrcode python poster/build_poster.py --version 3
```

Leave out `--version` to build version 1. The build needs Google Chrome, and the templates load
the Calibri font that ships with Microsoft PowerPoint for Mac. It also writes an HTML file and a
PNG preview next to each PDF, which Git ignores.
