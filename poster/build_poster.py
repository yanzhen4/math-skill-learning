"""Build the CS230 poster: fill the HTML template from the stored results, then print it to PDF.

The accuracy table, the bar chart and the code QR code are generated here from output/. Every
number the poster's text quotes is recomputed from those results and must appear in the template
verbatim, so the text cannot drift from the data. Printing needs Google Chrome, and the template
loads the Calibri font that ships with Microsoft PowerPoint for Mac.

Run from the repository root:

    uv run --no-project --with pymupdf --with qrcode python poster/build_poster.py [--version 2|3]

Outputs: poster/poster{,_v2,_v3}.html, .pdf (30 x 20 in), and .png (preview).
"""

import argparse
import json
import subprocess
from html import escape, unescape
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
REPO_URL = "https://github.com/yanzhen4/math-skill-learning"
CONDITIONS = ["no_skill", "one_skill", "four_skills", "all_skills"]
NONE, RELEVANT, OTHER = "#8c8c8c", "#257de0", "#f47230"


def untrained(prompt: str, model: str, condition: str) -> dict[str, bool]:
    """Return per-problem correctness of one untrained-model run in output/untrained/.

    The no-skill prompt is the same file for both prompt styles, so its runs are stored once,
    under rl_prompt.
    """
    path = ROOT / "output/untrained" / prompt / model / condition / "responses-2048.jsonl"
    rows = map(json.loads, path.read_text().splitlines())
    return {r["problem_id"]: bool(r["correct"]) for r in rows}


def percent(correct: dict[str, bool]) -> float:
    """Return accuracy in percent."""
    return 100 * sum(correct.values()) / len(correct)


def manifest_accuracy() -> dict[tuple[str, str, str], float]:
    """Return accuracy (%) by (method, training setting, test harness) from the results index."""
    manifest = json.loads((ROOT / "output/manifest.json").read_text())
    return {
        (e["method"], e["training_setting"], e["evaluation_condition"]): 100
        * e["correct"]
        / e["total"]
        for e in manifest["evaluations"]
    }


def table_html(acc: dict, two_b: list[float]) -> str:
    """Return the main accuracy table, bolding the best 0.8B model in each column."""
    trained = [
        ("No skills", "no_skill"),
        ("Single skill", "one_skill"),
        ("Shortlist", "four_skills"),
    ]
    rows = [("Qwen3.5-0.8B", "—", [acc[("base", "untrained", c)] for c in CONDITIONS])]
    rows.append(("Qwen3.5-2B", "—", two_b))
    for method, key in [("SFT", "sft"), ("RL", "grpo"), ("OPD", "opd")]:
        for label, setting in trained:
            rows.append((method, label, [acc[(key, setting, c)] for c in CONDITIONS]))
    small = [values for name, _, values in rows if name != "Qwen3.5-2B"]
    best = [max(column) for column in zip(*small, strict=True)]

    head = (
        '<tr><th class="left" rowspan="2">Model</th><th class="left" rowspan="2">Trained with</th>'
        '<th class="span" colspan="4">Tested with</th></tr>'
        "<tr><th>No skills</th><th>Single skill</th><th>Four-skill shortlist</th>"
        "<th>Full library</th></tr>"
    )
    body = []
    for i, (name, label, values) in enumerate(rows):
        first_of_method = i < 2 or (i - 2) % 3 == 0
        classes = ["first"] if i == 0 else ["group"] if first_of_method and i != 1 else []
        if i == len(rows) - 1:
            classes.append("last")
        if name == "OPD" and label == "Shortlist":
            classes.append("highlight")
        cells = "".join(
            f'<td class="best">{v:.1f}</td>'
            if name != "Qwen3.5-2B" and v == top
            else f"<td>{v:.1f}</td>"
            for v, top in zip(values, best, strict=True)
        )
        shown = escape(name) if first_of_method else ""
        body.append(
            f'<tr class="{" ".join(classes)}"><td class="left method">{shown}</td>'
            f'<td class="left">{escape(label)}</td>{cells}</tr>'
        )
    return f'<table class="main-table">{head}{"".join(body)}</table>'


def bar_top(x: float, y: float, width: float, height: float, radius: float) -> str:
    """Return an SVG path for a bar whose top corners are rounded and whose base is square."""
    r = min(radius, height, width / 2)
    return (
        f"M{x:.1f},{y + height:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
        f"H{x + width - r:.1f} Q{x + width:.1f},{y:.1f} {x + width:.1f},{y + r:.1f} "
        f"V{y + height:.1f} Z"
    )


def chart_svg(
    groups: list[str],
    series: list[tuple[str, list[float]]],
    label: str,
    ylabel: str = "Accuracy (%)",
    ymax: int = 100,
    decimals: int = 1,
) -> str:
    """Return a grouped bar chart drawn in units of 1/100 inch; `label` describes it in words."""
    width, height = 485, 300
    left, right, top, base = 52, 478, 34, 252
    scale = (base - top) / ymax
    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="{width / 100}in" height="{height / 100}in" '
        f'role="img" aria-label="{escape(label)}">'
    ]
    for tick in range(0, ymax + 1, ymax // 4):
        y = base - tick * scale
        colour = "#8a8a8a" if tick == 0 else "#e3e3e3"
        parts.append(
            f'<line x1="{left}" x2="{right}" y1="{y:.1f}" y2="{y:.1f}" '
            f'stroke="{colour}" stroke-width="1.2"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 7:.1f}" text-anchor="end" font-size="20" '
            f'fill="#595959">{tick}</text>'
        )
    middle = (top + base) / 2
    parts.append(
        f'<text x="12" y="{middle:.1f}" font-size="20" fill="#595959" text-anchor="middle" '
        f'transform="rotate(-90 12 {middle:.1f})">{ylabel}</text>'
    )
    group_width = (right - left) / len(groups)
    bar, gap = 54, 4
    for g, group in enumerate(groups):
        centre = left + group_width * (g + 0.5)
        start = centre - (len(series) * bar + (len(series) - 1) * gap) / 2
        for k, (colour, values) in enumerate(series):
            x = start + k * (bar + gap)
            value = values[g]
            y = base - value * scale
            parts.append(f'<path d="{bar_top(x, y, bar, base - y, 5)}" fill="{colour}"/>')
            parts.append(
                f'<text x="{x + bar / 2:.1f}" y="{y - 7:.1f}" text-anchor="middle" font-size="21" '
                f'font-weight="700" fill="#1f1f1f">{value:.{decimals}f}</text>'
            )
        parts.append(
            f'<text x="{centre:.1f}" y="{base + 32}" text-anchor="middle" font-size="23" '
            f'fill="#1f1f1f">{escape(group)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def error_types(model: str, conditions: list[str]) -> list[list[int]]:
    """Return first-error counts (wrong method, calculation, misreading) for each condition."""
    labels = (ROOT / "output/labels/failure_modes/labels.jsonl").read_text().splitlines()
    rows = list(map(json.loads, labels))
    return [
        [
            sum((r["model"], r["condition"], r["first_error"]) == (model, c, e) for r in rows)
            for e in ("method", "slip", "misread")
        ]
        for c in conditions
    ]


def qr_svg(url: str) -> str:
    """Return an inline SVG QR code for a URL."""
    import qrcode
    import qrcode.image.svg

    image = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathImage, border=1)
    text = image.to_string(encoding="unicode")
    return text[text.index("<svg") :]


def library_tiles() -> str:
    """Return 39 skill tiles for the full-library harness, with the relevant skill among them."""
    return "".join(
        f'<span style="background:var(--{"relevant" if i == 20 else "other"})"></span>'
        for i in range(39)
    )


def misapplied(labels: str, keep) -> tuple[int, int]:
    """Return how many labelled wrong answers misapply the skill, out of those `keep` selects."""
    folder = ROOT / "output/labels" / labels
    key_path = folder / "key.jsonl"
    key = {}
    if key_path.exists():
        key = {r["id"]: r for r in map(json.loads, key_path.read_text().splitlines())}
    rows = [
        {**key.get(r["id"], {}), **r}
        for r in map(json.loads, (folder / "labels.jsonl").read_text().splitlines())
    ]
    kept = [r for r in rows if keep(r)]
    return sum(r["skill_role"] == "misapplied" for r in kept), len(kept)


def quoted_claims(acc: dict, version: int) -> list[str]:
    """Return every number phrase the chosen poster version quotes, recomputed from the results."""
    none_08 = percent(untrained("rl_prompt", "qwen3.5-0.8b", "no_skill"))
    plain_08 = percent(untrained("plain_prompt", "qwen3.5-0.8b", "one_skill"))
    none_2 = percent(untrained("rl_prompt", "qwen3.5-2b", "no_skill"))
    plain_2 = percent(untrained("plain_prompt", "qwen3.5-2b", "one_skill"))
    base_wrong, base_errors = misapplied(
        "failure_modes", lambda r: (r["model"], r["condition"]) == ("0.8B", "relevant")
    )
    base = acc[("base", "untrained", "no_skill")]
    sft_best = acc[("sft", "no_skill", "no_skill")]
    rl_none = [acc[("grpo", s, "no_skill")] for s in ("four_skills", "no_skill")]
    rl_shortlist = [acc[("grpo", s, "four_skills")] for s in ("no_skill", "four_skills")]
    opd_none = [acc[("opd", s, "no_skill")] for s in ("four_skills", "no_skill")]
    if version == 1:
        return [
            f"from {none_08:.1f}% to {plain_08:.1f}% for Qwen3.5-0.8B",
            f"from {none_2:.1f}% to {plain_2:.1f}% for Qwen3.5-2B",
            f"{base_wrong} of its {base_errors} incorrect responses",
            f"strongest SFT result is {sft_best:.1f}% with no skills, compared with {base:.1f}%",
            f"({rl_none[0]:.1f}% vs. {rl_none[1]:.1f}%). When skills are supplied",
            f"Its highest accuracy, {opd_none[0]:.1f}%, occurs with no skills at test time, "
            f"compared with {opd_none[1]:.1f}% for no-skill OPD training and {base:.1f}% for the "
            "base model",
        ]
    # Versions 2 and 3.
    labels = ROOT / "output/labels/failure_modes/labels.jsonl"
    rows = list(map(json.loads, labels.read_text().splitlines()))
    two_b = [r["first_error"] for r in rows if (r["model"], r["condition"]) == ("2B", "none")]
    slips = two_b.count("slip") + two_b.count("misread")
    fix_labels = ROOT / "output/labels/skill_checks/skill_fix_labels.jsonl"
    fixes = [r["fixes"] for r in map(json.loads, fix_labels.read_text().splitlines())]
    if version == 3:
        return [
            f"right one in {fixes.count('yes')} of {len(fixes)} cases",
            f"<b>0.8B:</b> {none_08:.1f}% → {plain_08:.1f}%",
            f"<b>2B:</b> {none_2:.1f}% → {plain_2:.1f}%",
            f"misapplies the skill in {base_wrong} of its {base_errors} wrong answers",
            f"{slips} of its {len(two_b)} mistakes are calculation slips or misreadings",
            f"at best {sft_best:.1f}%, against {base:.1f}% untrained",
            f"{rl_shortlist[1]:.1f}% on shortlist prompts, against {rl_shortlist[0]:.1f}% when "
            "trained without skills",
            f"it reaches {opd_none[0]:.1f}%",
        ]
    return [
        f"right method in {fixes.count('yes')} of {len(fixes)} cases",
        f"{slips} of its {len(two_b)} mistakes are calculation slips or misreadings",
        f"{none_08:.1f}% → {plain_08:.1f}% for the 0.8B model and {none_2:.1f}% → {plain_2:.1f}% "
        "for the 2B model",
        f"In {base_wrong} of its {base_errors} wrong answers",
        f"Its best result is {sft_best:.1f}%, against {base:.1f}% for the untrained model",
        f"it scores {rl_shortlist[1]:.1f}%, against {rl_shortlist[0]:.1f}% for RL trained without "
        "skills",
        f"it scores {opd_none[0]:.1f}%, against {opd_none[1]:.1f}% for OPD trained without skills "
        f"and {base:.1f}% for the untrained model",
    ]


def check_statements(acc: dict) -> None:
    """Fail unless each "every", "all", and "strongest" statement in the Results box holds."""
    trained = ("no_skill", "one_skill", "four_skills")
    skills = CONDITIONS[1:]
    # SFT: every model is below the base model in every column, and the best is no-skill/no-skill.
    for setting in trained:
        for c in CONDITIONS:
            assert acc[("sft", setting, c)] < acc[("base", "untrained", c)], (setting, c)
    sft_all = [acc[("sft", s, c)] for s in trained for c in CONDITIONS]
    assert max(sft_all) == acc[("sft", "no_skill", "no_skill")]
    # RL: shortlist training beats no-skill training under all three skill harnesses.
    gain = {c: acc[("grpo", "four_skills", c)] - acc[("grpo", "no_skill", c)] for c in skills}
    assert all(g > 0 for g in gain.values())
    # OPD: shortlist training is OPD's best in three of four columns and beats no-skill training
    # in all four; its own best column is no skills.
    shortlist = [acc[("opd", "four_skills", c)] for c in CONDITIONS]
    best = [max(acc[("opd", s, c)] for s in trained) for c in CONDITIONS]
    assert sum(v == top for v, top in zip(shortlist, best, strict=True)) == 3
    assert all(acc[("opd", "four_skills", c)] > acc[("opd", "no_skill", c)] for c in CONDITIONS)
    # Version 2 says shortlist-trained OPD scores highest of all 0.8B models in three formats.
    models = [("base", "untrained")] + [(m, t) for m in ("sft", "grpo", "opd") for t in trained]
    top = [max(acc[(m, t, c)] for m, t in models) for c in CONDITIONS]
    assert sum(v == t for v, t in zip(shortlist, top, strict=True)) == 3
    assert max(shortlist) == shortlist[0]


def print_pdf(page: Path, pdf: Path) -> None:
    """Print an HTML page to PDF with headless Chrome.

    Chrome sometimes exits with an error while shutting down after it has written the PDF, so
    success means the PDF was written, not a zero exit code.
    """
    pdf.unlink(missing_ok=True)
    result = subprocess.run(
        [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--allow-file-access-from-files",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf}",
            page.as_uri(),
        ],
        capture_output=True,
        text=True,
    )
    if not pdf.exists() or pdf.stat().st_size == 0:
        raise RuntimeError(f"Chrome did not write {pdf}:\n{result.stderr[-2000:]}")


def preview(pdf: Path, png: Path) -> None:
    """Check the PDF is one 30 x 20 in page and save a PNG preview of it."""
    import pymupdf

    document = pymupdf.open(pdf)
    page = document[0]
    size = (round(page.rect.width / 72, 2), round(page.rect.height / 72, 2))
    assert document.page_count == 1 and size == (30.0, 20.0), (
        f"got {document.page_count} pages of {size}"
    )
    # Section boxes are the tall cardinal outlines; each must end clear of the 0.55 in footer.
    boxes = [
        d["rect"]
        for d in page.get_drawings()
        if d.get("color") and abs(d["color"][0] - 0x8C / 255) < 0.01 and d["rect"].height > 72
    ]
    # The footer is a full-width cardinal bar; everything else must end at least 0.05 in above it.
    footer_top = max(
        d["rect"].y0
        for d in page.get_drawings()
        if d.get("fill") and d["rect"].width > 29 * 72 and d["rect"].y0 > 15 * 72
    )
    for box in boxes:
        assert box.y1 <= footer_top - 3.6, "a section box runs into the footer"
    body = [b for b in page.get_text("blocks") if 2.2 * 72 < b[1] < footer_top]
    lowest = max(b[3] for b in body)
    assert lowest <= footer_top - 3.6, "text runs into the footer"
    print(f"lowest text ends {(footer_top - lowest) / 72:.2f} in above the footer")
    page.get_pixmap(dpi=60).save(png)


def main() -> None:
    """Fill the chosen template, check the quoted numbers, and print the poster."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, choices=(1, 2, 3), default=1)
    version = parser.parse_args().version
    suffix = "" if version == 1 else f"_v{version}"
    acc = manifest_accuracy()
    template = (HERE / f"template{suffix}.html").read_text()
    text = unescape(template).replace("\xa0", " ")  # compare the words a reader sees
    for phrase in quoted_claims(acc, version):
        assert phrase in text, f"poster text does not match the data: {phrase!r}"
    check_statements(acc)

    two_b = [percent(untrained("rl_prompt", "qwen3.5-2b", c)) for c in CONDITIONS]
    models = ["qwen3.5-0.8b", "qwen3.5-2b"]
    runs = [
        (NONE, "rl_prompt", "no_skill"),
        (RELEVANT, "plain_prompt", "one_skill"),
        (OTHER, "plain_prompt", "other_topic_skill"),
    ]
    series = [
        (colour, [percent(untrained(prompt, m, condition)) for m in models])
        for colour, prompt, condition in runs
    ]
    groups = ["Qwen3.5-0.8B", "Qwen3.5-2B"]

    page = (
        template.replace("{{TABLE}}", table_html(acc, two_b))
        .replace(
            "{{CHART}}",
            chart_svg(
                groups,
                series,
                "Accuracy of untrained 0.8B and 2B models with no skill, the relevant skill, "
                "or another topic's skill",
            ),
        )
        .replace(
            "{{ERRORS}}",
            chart_svg(
                ["Wrong method", "Calculation", "Misreading"],
                list(zip((NONE, RELEVANT), error_types("0.8B", ["none", "relevant"]), strict=True)),
                "First errors of the untrained 0.8B model, without and with the relevant skill",
                ylabel="Wrong answers",
                ymax=60,
                decimals=0,
            ),
        )
        .replace("{{QR}}", qr_svg(REPO_URL))
        .replace("{{LIBRARY}}", library_tiles())
    )
    assert "{{" not in page, "a template placeholder was not filled"
    html, pdf = HERE / f"poster{suffix}.html", HERE / f"poster{suffix}.pdf"
    html.write_text(page)
    print_pdf(html, pdf)
    preview(pdf, HERE / f"poster{suffix}.png")
    print(f"wrote {pdf.relative_to(ROOT)} and its preview")


if __name__ == "__main__":
    main()
