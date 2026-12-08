"""Build report.pdf from report.md: Markdown -> HTML (python markdown) -> PDF (headless Edge).

python report/build_report.py [--edge PATH]
"""
import argparse
import subprocess
from pathlib import Path

import markdown
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

CSS = """
@page { size: Letter; margin: 1in; }
body { font-family: "Times New Roman", Times, serif; font-size: 12pt; line-height: 1.25; margin: 0; }
h1 { font-size: 17pt; margin: 0 0 6pt 0; }
h2 { font-size: 14pt; margin: 12pt 0 4pt 0; break-after: avoid; }
h3 { font-size: 12pt; margin: 8pt 0 3pt 0; break-after: avoid; }
p { margin: 0 0 6pt 0; }
ul { margin: 0 0 6pt 0; padding-left: 18pt; }
li { margin-bottom: 2pt; }
hr { border: 0; border-top: 1px solid #888; margin: 6pt 0; }
pre { font-family: Consolas, "Courier New", monospace; font-size: 11pt; line-height: 1.15;
      white-space: pre-wrap; background: #f4f4f4; padding: 4pt 6pt; margin: 0 0 6pt 0; }
code { font-family: Consolas, "Courier New", monospace; font-size: 11pt; }
table { border-collapse: collapse; font-size: 12pt; margin: 0 0 6pt 0; width: 100%; }
th, td { border: 1px solid #999; padding: 2pt 4pt; vertical-align: top; text-align: left; }
pre, table, figure, tr, .row { break-inside: avoid; page-break-inside: avoid; }
td code { white-space: normal; }
.row { display: flex; gap: 10pt; margin: 4pt 0 6pt 0; }
figure { margin: 0; flex: 1; }
figure.full, figure.single { margin: 4pt 0 6pt 0; }
figure.single { width: 50%; margin-left: auto; margin-right: auto; }
img { width: 100%; }
figcaption { font-size: 12pt; line-height: 1.2; }
"""

ap = argparse.ArgumentParser()
ap.add_argument("--edge", type=Path, default=EDGE)
a = ap.parse_args()

body = markdown.markdown((HERE / "report.md").read_text(encoding="utf-8"),
                         extensions=["tables", "fenced_code"])
# let long test commands in table cells wrap after the folder name only
body = body.replace("<td><code>python validate/", "<td><code>python validate/<wbr>")
html = HERE / "report.html"
html.write_text(f"<!DOCTYPE html>\n<html><head><meta charset='utf-8'><title>IEMS 469 Assignment 4</title>"
                f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
pdf = HERE / "report.pdf"
subprocess.run([str(a.edge), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}", html.as_uri()], check=True)
print(f"wrote {pdf.name}: {len(PdfReader(pdf).pages)} pages")
