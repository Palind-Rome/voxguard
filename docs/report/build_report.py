"""Rebuild the combined Markdown and PDF with Python 3, Pandoc and XeLaTeX.

Run `python docs/report/build_report.py` from any directory. The chapter files
are the editable sources. PANDOC and XELATEX may point to executable paths.
"""

import os
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "VoxGuard_Final_Report"
TITLE = "VoxGuard"
SUBTITLE = (
    "An Explainable Audio Deepfake Detection System Combining High-Frequency "
    "Acoustic Artifacts and Self-Supervised Speech Representations"
)
ABSTRACT = (
    "Four detectors share a 16 kHz input pipeline. Two compare linear and Mel "
    "filterbanks under the same convolutional classifier. RawNet2 learns from "
    "waveforms, and XLS-R with AASIST uses pretrained speech representations. "
    "Experiments compare detection errors, tandem cost and latency on clean, "
    "out-of-domain and distorted speech. Two annotated splices illustrate how "
    "frequency attribution and local risk scores complement an utterance-level verdict."
)


def assemble():
    parts = []
    for number in range(1, 6):
        source, = HERE.glob(f"ch{number}_*.md")
        chapter = source.read_text(encoding="utf-8").strip()
        if not chapter.startswith(f"# Chapter {number}:"):
            raise ValueError(f"Unexpected chapter heading in {source.name}.")
        # Use a common caption style, keeping captions and paths beside each image.
        figures = iter(range(1, 1000))
        chapter = re.sub(
            r"^!\[([^\]]+)\]\(",
            lambda m: f"![Figure {number}.{next(figures)}. {m[1]}](",
            chapter, flags=re.MULTILINE,
        )
        chapter = re.sub(
            r"^\*\*Table (\d+\.\d+)[.:]\s+(.+?)\*\*$",
            r"**Table \1.** \2", chapter, flags=re.MULTILINE,
        )
        parts.append(chapter)
    return "\n\n".join(parts) + "\n"


def main():
    body = assemble()
    titles = re.findall(r"^# (Chapter \d+: .+)$", body, re.MULTILINE)
    contents = []
    for title in titles:
        anchor = re.sub(r"[^a-z0-9 -]", "", title.lower()).replace(" ", "-")
        contents.append(f"- [{title}](#{anchor})")
    introduction = f"# {TITLE}\n\n{SUBTITLE}\n\n**Abstract.** {ABSTRACT}\n\n"
    merged = introduction + "## Contents\n\n" + "\n".join(contents) + "\n\n" + body
    (HERE / f"{NAME}.md").write_text(merged, encoding="utf-8")

    # Widths are relative and apply only to the print version of pipe tables.
    # Pandoc computes its longtable columns from the number of separator dashes.
    widths = {9: [24, 8, 9, 9, 12, 9, 9, 10, 10], 6: [25, 15, 15, 15, 15, 15],
              5: [24, 20, 20, 16, 20]}

    def printable_table(match):
        cells = match[0].strip("|").split("|")
        sizes = widths.get(len(cells), [20] * len(cells))
        return "|" + "|".join("-" * n for n in sizes) + "|"

    print_body = re.sub(r"^\|[\s:|\-]+\|$", printable_table, body, flags=re.MULTILINE)
    print_body = re.sub(r"^---\s*$", "", print_body, flags=re.MULTILINE)
    print_body = re.sub(
        r"^(\*\*Table \d+\.\d+\.)", lambda m: "\\Needspace{43mm}\n\n" + m[1],
        print_body, flags=re.MULTILINE,
    )
    print_body = re.sub(
        r"^(\*\*Key [^\n]+Findings:\*\*)$", lambda m: "\\Needspace{18mm}\n\n" + m[1],
        print_body, flags=re.MULTILINE,
    )
    pandoc = os.environ.get("PANDOC", "pandoc")
    pdf_engine = os.environ.get("XELATEX", "xelatex")
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        fragment = subprocess.run(
            [pandoc, "--from=markdown+lists_without_preceding_blankline", "--to=latex",
             "--wrap=none"], cwd=HERE, input=print_body, capture_output=True,
            text=True, encoding="utf-8", check=True,
        ).stdout
        # Keep code identifiers readable in narrow cells and repository paths.
        fragment = re.sub(
            r"\\texttt\{([^{}]*)\}",
            lambda m: r"\texttt{" + m[1].replace(r"\ ", " ").replace(
                r"\_", r"\_\allowbreak{}"
            ).replace("/", r"/\allowbreak{}").replace("-", r"-\allowbreak{}") + "}", fragment,
        )
        master = (HERE / "report_layout.tex").read_text(encoding="utf-8")
        for token, content in (("REPORTTITLE", TITLE), ("REPORTSUBTITLE", SUBTITLE),
                               ("REPORTABSTRACT", ABSTRACT), ("REPORTBODY", fragment)):
            master = master.replace(token, content)
        source = temp / f"{NAME}.tex"
        source.write_text(master, encoding="utf-8")
        for _ in range(2):
            subprocess.run(
                [pdf_engine, "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error",
                 f"-output-directory={temp}", str(source)], cwd=HERE, check=True,
            )
        output = (temp / f"{NAME}.pdf").read_bytes()
        (HERE / f"{NAME}.pdf").write_bytes(output)


if __name__ == "__main__":
    main()
