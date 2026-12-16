"""Render the Markdown sources in data/sample_src/ to PDFs in data/sample_docs/.

The sample documents are original text written for this project, so the repository can ship
them. ``\\page`` on its own line forces a page break, which lets the evaluation set check
page-level citations precisely. Requires ``reportlab`` (in the ``dev`` extra).
"""

from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parents[1]


def render(src: Path, out: Path) -> None:
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=11, leading=15)
    h1, h2 = styles["Title"], styles["Heading2"]
    story: list[object] = []
    para: list[str] = []

    def flush() -> None:
        if para:
            story.append(Paragraph(" ".join(para).replace("&", "&amp;"), body))
            story.append(Spacer(1, 4))
            para.clear()

    for line in src.read_text().splitlines():
        line = line.strip()
        if not line:
            flush()
        elif line == "\\page":
            flush()
            story.append(PageBreak())
        elif line.startswith("# "):
            flush()
            story.append(Paragraph(line[2:], h1))
        elif line.startswith("## "):
            flush()
            story.append(Paragraph(line[3:], h2))
        else:
            para.append(line)
    flush()

    def footer(canvas: object, doc: object) -> None:
        canvas.saveState()  # type: ignore[attr-defined]
        canvas.setFont("Helvetica", 9)  # type: ignore[attr-defined]
        canvas.drawCentredString(A4[0] / 2, 1.2 * cm, f"{doc.page}")  # type: ignore[attr-defined]
        canvas.restoreState()  # type: ignore[attr-defined]

    title = src.read_text().splitlines()[0].lstrip("# ")
    doc = SimpleDocTemplate(
        str(out),
        pagesize=A4,
        title=title,
        author="ragchat sample corpus",
        leftMargin=2.2 * cm,
        rightMargin=2.2 * cm,
        topMargin=2.2 * cm,
        bottomMargin=2.2 * cm,
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)  # type: ignore[arg-type]


def main() -> int:
    src_dir, out_dir = ROOT / "data" / "sample_src", ROOT / "data" / "sample_docs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted(src_dir.glob("*.md")):
        out = out_dir / f"{src.stem}.pdf"
        render(src, out)
        print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
