"""Render REPORT.md to REPORT.pdf (paper-style), with typeset maths and figures.

Pipeline: Markdown -> HTML (markdown-it-py, CommonMark + tables; $...$ / $$...$$ protected from it)
-> KaTeX auto-render in a headless Chromium browser (Edge or Chrome) -> PDF.
KaTeX is loaded from the jsDelivr CDN, so an internet connection is needed.

Run: python tools/build_pdf.py
"""

import html
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
SRC, HTML_OUT, PDF_OUT = ROOT / "REPORT.md", ROOT / "build" / "REPORT.html", ROOT / "REPORT.pdf"

KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"
CSS = """
@page { size: A4; margin: 18mm 17mm 18mm 17mm; }
body { font-family: "Cambria", "Georgia", serif; font-size: 10.5pt; line-height: 1.42; color: #111;
       max-width: 100%; }
h1 { font-size: 17pt; text-align: center; margin: 0 0 4pt; line-height: 1.25; }
h1 + p { text-align: center; color: #444; margin-top: 0; }
h2 { font-size: 13pt; margin: 16pt 0 5pt; border-bottom: 0.6pt solid #999; padding-bottom: 2pt;
     break-after: avoid; }
h3 { font-size: 11.2pt; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 4pt 0 6pt; text-align: justify; hyphens: auto; }
ul, ol { margin: 3pt 0 6pt; padding-left: 18pt; }
li { margin: 1.5pt 0; }
table { border-collapse: collapse; margin: 6pt auto 9pt; font-size: 8.8pt; break-inside: avoid; }
th, td { border-top: 0.5pt solid #bbb; border-bottom: 0.5pt solid #bbb; padding: 2.5pt 6pt;
         vertical-align: top; }
th { background: #f1f1f1; }
code { font-family: Consolas, monospace; font-size: 8.8pt; background: #f4f4f4; padding: 0 2pt; }
pre code { display: block; padding: 5pt; }
img { display: block; max-width: 100%; margin: 6pt auto 2pt; break-inside: avoid; }
p.caption, p > em:only-child { font-size: 9pt; color: #333; }
hr { border: none; border-top: 0.6pt solid #999; margin: 10pt 0; }
.katex { font-size: 1.02em; }
"""


def protect_math(text):
    """Swap $$...$$ and $...$ for placeholders so Markdown does not mangle them."""
    store = []

    def keep(m):
        store.append(m.group(0))
        return f"KXMATH{len(store) - 1}KXEND"     # plain text: the Markdown parser leaves it alone

    text = re.sub(r"\$\$.+?\$\$", keep, text, flags=re.S)
    text = re.sub(r"(?<![\\$])\$(?!\s)(.+?)(?<![\s\\])\$", keep, text)
    return text, store


def main():
    md, store = protect_math(SRC.read_text(encoding="utf-8"))
    body = MarkdownIt("commonmark").enable("table").render(md)
    # inside maths, "\*" is only a Markdown escape (as in M^\*); KaTeX wants a plain "*"
    body = re.sub(r"KXMATH(\d+)KXEND",
                  lambda m: html.escape(store[int(m.group(1))].replace(r"\*", "*")), body)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>REPORT</title>
<link rel="stylesheet" href="{KATEX}/katex.min.css">
<script src="{KATEX}/katex.min.js"></script>
<script src="{KATEX}/contrib/auto-render.min.js"></script>
<style>{CSS}</style></head><body>{body}
<script>renderMathInElement(document.body, {{delimiters: [
  {{left: "$$", right: "$$", display: true}}, {{left: "$", right: "$", display: false}}],
  throwOnError: false}});</script></body></html>"""
    HTML_OUT.parent.mkdir(exist_ok=True)
    # image paths in REPORT.md are relative to the repo root; the HTML lives in build/
    page = page.replace('src="results/', 'src="../results/')
    HTML_OUT.write_text(page, encoding="utf-8")

    browsers = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                shutil.which("chromium"), shutil.which("google-chrome"), shutil.which("msedge")]
    exe = next((b for b in browsers if b and Path(b).exists()), None)
    if exe is None:
        sys.exit(f"no Chromium-based browser found; open {HTML_OUT} and print to PDF manually")
    PDF_OUT.unlink(missing_ok=True)
    profile = ROOT / "build" / "browser-profile"     # separate profile: a running browser cannot intercept
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--no-first-run",
                    f"--user-data-dir={profile}",
                    "--run-all-compositor-stages-before-draw", "--virtual-time-budget=15000",
                    f"--print-to-pdf={PDF_OUT}", HTML_OUT.as_uri()], check=True, timeout=180)
    # Edge's launcher can return before the headless renderer has finished writing
    deadline = time.time() + 120
    while time.time() < deadline and not (PDF_OUT.exists() and PDF_OUT.stat().st_size > 0):
        time.sleep(1)
    time.sleep(2)
    if not PDF_OUT.exists():
        sys.exit("browser exited without writing the PDF")
    print(f"wrote {PDF_OUT.relative_to(ROOT)} ({PDF_OUT.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
