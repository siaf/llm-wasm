#!/usr/bin/env python3
"""Render docs/white-paper.md to docs/white-paper.pdf with headless Chrome.

Usage: python3 scripts/white-paper/render.py   (needs `pip install markdown`; Chrome / Chromium found via $CHROME,
then the usual install paths)
"""
import html
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown

DOCS = Path(__file__).resolve().parents[2] / 'docs'
SRC = DOCS / 'white-paper.md'
OUT_PDF = DOCS / 'white-paper.pdf'
CHROME = os.environ.get('CHROME') or next((c for c in (
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    shutil.which('google-chrome'), shutil.which('chromium'), shutil.which('chrome'),
    r'C:\Program Files\Google\Chrome\Application\chrome.exe') if c and Path(c).exists()), None)

text = SRC.read_text()
meta = {}
m = re.match(r'^---\n(.*?)\n---\n', text, re.S)
if m:
    for line in m.group(1).splitlines():
        k, _, v = line.partition(':')
        meta[k.strip()] = v.strip().strip('"')
    text = text[m.end():]

# Markdown images with a caption -> <figure>
def fig(mm):
    alt, src = mm.group(1), mm.group(2)
    return f'\n<figure><img src="{src}" alt="{html.escape(alt)}"><figcaption>{html.escape(alt)}</figcaption></figure>\n'
text = re.sub(r'^!\[([^\]]*)\]\(([^)]+)\)\s*$', fig, text, flags=re.M)
# python-markdown nests list content only at 4-space indents; the source uses 2 (bullets) / 3 (numbered items)
in_code = False
lines = []
for ln in text.split('\n'):
    if ln.startswith('```'):
        in_code = not in_code
    if not in_code:
        mm = re.match(r'^( {2,3})(\S.*)$', ln)
        if mm:
            ln = '    ' + mm.group(2)
    lines.append(ln)
text = '\n'.join(lines)

body = markdown.markdown(text, extensions=['tables', 'fenced_code', 'toc', 'sane_lists'], output_format='html5')
title = html.escape(meta.get('title', 'llm.wasm'))
subtitle = html.escape(meta.get('subtitle', ''))
date = markdown.markdown(meta.get('date', '')).replace('<p>', '').replace('</p>', '')

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: "Charter", "Georgia", serif; font-size: 10.4pt; line-height: 1.45; color: #1f2328; max-width: 178mm; margin: 0 auto; }
h1, h2, h3 { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; color: #0b2545; line-height: 1.2; }
h2 { font-size: 15pt; margin-top: 1.4em; border-bottom: 1px solid #d0d7de; padding-bottom: 3px; break-after: avoid; }
h3 { font-size: 12pt; margin-top: 1.1em; break-after: avoid; }
.titleblock { text-align: left; margin: 0 0 1.2em 0; padding-bottom: 0.8em; border-bottom: 3px solid #0b2545; }
.titleblock h1 { font-size: 21pt; margin: 0 0 0.2em 0; }
.titleblock .sub { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; font-size: 12pt; color: #57606a; }
.titleblock .date { font-size: 9.5pt; color: #57606a; margin-top: 0.4em; }
table { border-collapse: collapse; width: 100%; font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; font-size: 8.3pt; margin: 0.6em 0 0.3em; break-inside: avoid; }
th, td { border-bottom: 1px solid #d8dee4; padding: 3px 5px; vertical-align: top; }
th { background: #f0f3f6; text-align: left; border-bottom: 1.5px solid #8c959f; }
tr:nth-child(even) td { background: #fafbfc; }
code { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 8.6pt; background: #f3f4f6; padding: 0 2px; border-radius: 3px; }
pre { background: #f6f8fa; border: 1px solid #d8dee4; padding: 8px; font-size: 7.8pt; overflow-x: auto; white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; padding: 0; }
figure { margin: 0.8em 0; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; font-size: 8.8pt; color: #57606a; margin-top: 2px; }
blockquote { margin: 0.6em 0; padding: 6px 12px; background: #fff8c5; border-left: 4px solid #d4a72c; font-size: 9.5pt; }
p em:only-child { font-size: 8.8pt; color: #57606a; }
strong { color: #0b2545; }
"""

page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><base href="{DOCS.as_uri()}/"><title>{title}</title><style>{CSS}</style></head>
<body><div class="titleblock"><h1>{title}</h1><div class="sub">{subtitle}</div><div class="date">{date}</div></div>
{body}</body></html>"""
if not CHROME:
    raise SystemExit('Chrome / Chromium not found: set $CHROME')
with tempfile.TemporaryDirectory() as tmp:
    out_html = Path(tmp) / 'white-paper.html'
    out_html.write_text(page)
    subprocess.run([CHROME, '--headless=new', '--disable-gpu', '--no-first-run', f'--user-data-dir={tmp}/profile',
                    '--no-pdf-header-footer', '--allow-file-access-from-files', f'--print-to-pdf={OUT_PDF}',
                    out_html.as_uri()], check=True, capture_output=True, timeout=120)
print('wrote', OUT_PDF.name, OUT_PDF.stat().st_size, 'bytes')
