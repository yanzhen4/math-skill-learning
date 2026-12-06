# Poster

[`poster.pdf`](poster.pdf) is the 30 x 20 in poster. [`template.html`](template.html) holds its
text and layout. [`build_poster.py`](build_poster.py) fills in the results table, the bar chart,
and the QR code from [`output/`](../output/). It also checks every number quoted in the text
against those results, then prints the PDF with Google Chrome.

```bash
uv run --no-project --with pymupdf --with qrcode python poster/build_poster.py
```

The build needs Google Chrome, and the template loads the Calibri font that ships with Microsoft
PowerPoint for Mac. It also writes `poster.html` and a preview, `poster.png`, which Git ignores.
