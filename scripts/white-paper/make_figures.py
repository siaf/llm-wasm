#!/usr/bin/env python3
"""Figures for the llm.wasm white paper, generated only from files committed under results/.

Usage: python3 scripts/white-paper/make_figures.py [<repo-root> [<out-dir>]]   (defaults: the repo, docs/img/white-paper)

- fig-m4-ratios.svg      parsed from results/kit-2026-12-08-m4-consolidated-summary.md (Chrome vs native table)
- fig-m4-browsers.svg    parsed from the same file (Chrome column + "Other browsers" table)
- fig-qsa-depth.svg      parsed from results/qsa-depth-2026-12-08-m4.json and results/qsa-depth-2026-12-08.json
- fig-qwen4-steps.svg    before/after pairs from four A/B result files; each value is checked to occur in its file
- fig-architecture.svg   static diagram (no data)
No third-party packages; plain SVG.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'docs' / 'img' / 'white-paper'
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / 'results'

FONT = 'font-family="Helvetica, Arial, sans-serif"'
C = {  # one colour per engine family, used in every chart
    'wgpu': '#1f6feb', 'wasm': '#2da44e', 'native_gpu': '#8250df', 'native_cpu': '#9a6700',
    'grey': '#6e7781', 'light': '#d0d7de', 'dense': '#a8d5b5', 'densegpu': '#9ec5fe',
}


def esc(s):
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" {FONT}>'
            f'<title>{esc(title)}</title><rect width="{w}" height="{h}" fill="white"/>' + ''.join(body) + '</svg>\n')


def text(x, y, s, size=11, anchor='start', fill='#24292f', weight='normal', rotate=None):
    rot = f' transform="rotate({rotate} {x} {y})"' if rotate is not None else ''
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{fill}" '
            f'font-weight="{weight}"{rot}>{esc(s)}</text>')


def legend(x, y, items, step=150):
    out = []
    for i, (label, col, kind) in enumerate(items):
        xx = x + i * step
        if kind == 'line':
            out.append(f'<line x1="{xx}" y1="{y-4}" x2="{xx+18}" y2="{y-4}" stroke="{col}" stroke-width="2.5"/>')
        elif kind == 'dash':
            out.append(f'<line x1="{xx}" y1="{y-4}" x2="{xx+18}" y2="{y-4}" stroke="{col}" stroke-width="2.5" stroke-dasharray="5 3"/>')
        else:
            out.append(f'<rect x="{xx}" y="{y-10}" width="12" height="12" fill="{col}"/>')
        out.append(text(xx + 22, y, label, 11))
    return out


def md_table(path, header_startswith):
    """Rows (list of cell lists) of the first markdown table whose header starts with header_startswith."""
    lines = path.read_text().splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith('| ' + header_startswith):
            rows = []
            for r in lines[i + 2:]:
                if not r.startswith('|'):
                    break
                rows.append([c.strip() for c in r.strip('|').split('|')])
            return rows
    raise SystemExit(f'table "{header_startswith}" not found in {path}')


def pair(cell):
    """'327.5 / 2308' -> (327.5, 2308.0); missing -> (None, None)."""
    m = re.match(r'\**([\d.]+)\**\s*/\s*([\d.]+)', cell)
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def short(model):
    return model.replace('**', '').replace(' UD-Q4_K_M', '').replace('Qwen4-35B-A3B', 'Qwen4-35B-A3B')


# ---------------------------------------------------------------- fig 1: M4 ratios vs llama.cpp
SUMMARY = RES / 'kit-2026-12-08-m4-consolidated-summary.md'
rows = md_table(SUMMARY, 'model | llm.wasm CPU')
m4 = []
for r in rows:
    model = short(r[0])
    cpu, ncpu, gpu, metal = pair(r[1]), pair(r[2]), pair(r[4]), pair(r[5])
    m4.append(dict(model=model, cpu=cpu, ncpu=ncpu, gpu=gpu, metal=metal))


def label3(model):
    if model.startswith('Qwen4'):
        return ['Qwen4', '35B-A3B', 'UD-Q4_K_M']
    fam, rest = model.split('-', 1)
    size, quant = rest.split(' ')
    return [fam, size, quant]


def ratio_panel(x0, y0, w, h, metric, title):
    i = 0 if metric == 'decode' else 1
    vmax = 1.6
    body = [text(x0, y0 - 12, title, 13, weight='bold')]
    def ty(v):
        return y0 + h - v / vmax * h
    for v in (0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
        yy = ty(v)
        col = '#24292f' if v == 1.0 else C['light']
        dash = '' if v == 1.0 else ' stroke-dasharray="2 3"'
        body.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+w}" y2="{yy:.1f}" stroke="{col}" stroke-width="{1.4 if v == 1.0 else 1}"{dash}/>')
        body.append(text(x0 - 6, yy + 4, f'{v:.2f}×', 10, 'end', C['grey']))
    gw = w / len(m4)
    bw = gw * 0.32
    for k, d in enumerate(m4):
        gx = x0 + k * gw + gw * 0.15
        for j, (num, den, col) in enumerate(((d['gpu'], d['metal'], C['wgpu']), (d['cpu'], d['ncpu'], C['wasm']))):
            v = num[i] / den[i]
            bx = gx + j * (bw + 3)
            body.append(f'<rect x="{bx:.1f}" y="{ty(v):.1f}" width="{bw:.1f}" height="{y0 + h - ty(v):.1f}" fill="{col}"/>')
            body.append(text(bx + bw / 2, ty(v) - 3, f'{v:.2f}', 9, 'middle'))
        for li, part in enumerate(label3(d['model'])):
            body.append(text(gx + bw, y0 + h + 14 + li * 11, part, 9.5, 'middle'))
    return body


W, H = 980, 440
body = [text(20, 24, 'llm.wasm in Chrome 158 vs native llama.cpp b13041, Apple M4 Max, same session (main ece7e80)', 14, weight='bold'),
        text(20, 42, 'Ratio = llm.wasm tok/s ÷ llama.cpp tok/s. Above 1.0: llm.wasm faster. 128-token prompt, 128 greedy tokens. Source: results/kit-2026-12-08-m4-consolidated-summary.md', 10.5, fill=C['grey'])]
body += ratio_panel(60, 90, 400, 250, 'decode', 'Decode (tg128)')
body += ratio_panel(560, 90, 400, 250, 'prefill', 'Prefill (pp128)')
body += legend(60, 425, [('WebGPU ÷ llama.cpp Metal', C['wgpu'], 'box'), ('wasm CPU ÷ llama.cpp CPU', C['wasm'], 'box')], step=220)
(OUT / 'fig-m4-ratios.svg').write_text(svg(W, H, body, 'M4 Max ratios vs llama.cpp'))

# ---------------------------------------------------------------- fig 2: browsers (WebGPU + CPU decode)
other = md_table(SUMMARY, 'model | Safari WebGPU')
br = []
for d, r in zip(m4, other):
    assert short(r[0]) == d['model'], (r[0], d['model'])
    br.append(dict(model=d['model'], chrome_gpu=d['gpu'][0], safari_gpu=pair(r[1])[0], firefox_gpu=pair(r[3])[0],
                   chrome_cpu=d['cpu'][0], safari_cpu=pair(r[2])[0], firefox_cpu=pair(r[4])[0], native_metal=d['metal'][0]))
W, H = 980, 420
x0, y0, w, h = 60, 70, 900, 260
vmax = 400
body = [text(20, 24, 'Decode tok/s by browser, Apple M4 Max, main ece7e80 (Chrome 158, Safari 27.2, Firefox 161)', 14, weight='bold'),
        text(20, 42, 'Solid: WebGPU. Light: wasm CPU. Black tick: llama.cpp Metal. Missing bar = not run (Safari: >4 GiB without multi-memory; Qwen4 refused). Source: results/kit-2026-12-08-m4-consolidated-summary.md', 10.5, fill=C['grey'])]
def ty(v):
    return y0 + h - v / vmax * h
for v in range(0, vmax + 1, 100):
    body.append(f'<line x1="{x0}" y1="{ty(v):.1f}" x2="{x0+w}" y2="{ty(v):.1f}" stroke="{C["light"]}" stroke-dasharray="2 3"/>')
    body.append(text(x0 - 6, ty(v) + 4, v, 10, 'end', C['grey']))
gw = w / len(br)
bw = gw / 8.2
cols = {'chrome': '#1f6feb', 'safari': '#0a3069', 'firefox': '#bc4c00'}
for k, d in enumerate(br):
    gx = x0 + k * gw + gw * 0.08
    for j, b in enumerate(('chrome', 'safari', 'firefox')):
        for m, kind in enumerate(('gpu', 'cpu')):
            v = d[f'{b}_{kind}']
            bx = gx + (j * 2 + m) * (bw + 1.5)
            if v is None:
                body.append(text(bx + bw / 2, y0 + h - 4, '–', 10, 'middle', C['grey']))
                continue
            op = '1' if kind == 'gpu' else '0.38'
            body.append(f'<rect x="{bx:.1f}" y="{ty(v):.1f}" width="{bw:.1f}" height="{y0+h-ty(v):.1f}" fill="{cols[b]}" fill-opacity="{op}"/>')
    mx = d['native_metal']
    body.append(f'<line x1="{gx-2:.1f}" y1="{ty(mx):.1f}" x2="{gx + 6*(bw+1.5):.1f}" y2="{ty(mx):.1f}" stroke="#000" stroke-width="1.6"/>')
    label = d['model'].replace(' Q8_0', '\nQ8_0').replace(' Q4_K_M', '\nQ4_K_M').replace('Qwen4-35B-A3B', 'Qwen4-35B-A3B\nUD-Q4_K_M')
    for li, part in enumerate(label.split('\n')):
        body.append(text(gx + 3 * (bw + 1.5), y0 + h + 14 + li * 12, part, 9.5, 'middle'))
body += legend(60, 400, [('Chrome', cols['chrome'], 'box'), ('Safari', cols['safari'], 'box'), ('Firefox', cols['firefox'], 'box'), ('llama.cpp Metal', '#000', 'line')], step=140)
(OUT / 'fig-m4-browsers.svg').write_text(svg(W, H, body, 'Decode by browser on the M4 Max'))

# ---------------------------------------------------------------- fig 3: QSA decode vs depth
def depth_panel(x0, y0, w, h, fn, title, native_gpu_key, native_gpu_label, vmax):
    d = json.loads((RES / fn).read_text())
    series = {}
    for r in d['runs']:
        be = 'webgpu' if r['backend'].startswith('webgpu') else 'wasm'
        series.setdefault((be, r['mode']), []).append((r['depth'], r['decodeTokS']))
    series[('llama', 'cpu')] = [(p['depth'], p['decodeTokS']) for p in d['llama']['cpu']]
    series[('llama', native_gpu_key)] = [(p['depth'], p['decodeTokS']) for p in d['llama'][native_gpu_key]]
    depths = [2048, 4096, 8192, 16384]
    def tx(dep):
        return x0 + depths.index(dep) / (len(depths) - 1) * w
    def ty(v):
        return y0 + h - v / vmax * h
    body = [text(x0, y0 - 12, title, 12.5, weight='bold')]
    step = 10 if vmax <= 20 else 20
    for v in range(0, vmax + 1, step):
        body.append(f'<line x1="{x0}" y1="{ty(v):.1f}" x2="{x0+w}" y2="{ty(v):.1f}" stroke="{C["light"]}" stroke-dasharray="2 3"/>')
        body.append(text(x0 - 6, ty(v) + 4, v, 10, 'end', C['grey']))
    for dep in depths:
        body.append(text(tx(dep), y0 + h + 15, f'{dep // 1024}K', 10, 'middle', C['grey']))
    body.append(text(x0 + w / 2, y0 + h + 30, 'context depth (tokens)', 10, 'middle', C['grey']))
    style = {('webgpu', 'qsa'): (C['wgpu'], ''), ('webgpu', 'dense'): (C['wgpu'], '5 3'),
             ('wasm', 'qsa'): (C['wasm'], ''), ('wasm', 'dense'): (C['wasm'], '5 3'),
             ('llama', 'cpu'): (C['native_cpu'], ''), ('llama', native_gpu_key): (C['native_gpu'], '')}
    ends = []
    for key, pts in series.items():
        pts = sorted(p for p in pts if p[0] in depths)
        col, dash = style[key]
        path = ' '.join(f'{"M" if i == 0 else "L"}{tx(dp):.1f},{ty(v):.1f}' for i, (dp, v) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ''
        body.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="2.2"{da}/>')
        for dp, v in pts:
            body.append(f'<circle cx="{tx(dp):.1f}" cy="{ty(v):.1f}" r="2.6" fill="{col}"/>')
        ends.append([ty(pts[-1][1]) + 4, pts[-1][1], col])
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 11)
    for yy, v, col in ends:
        body.append(text(x0 + w + 6, yy, f'{v:.1f}', 9.5, fill=col))
    return body, native_gpu_label


W, H = 980, 420
body = [text(20, 24, 'Qwen4-35B-A3B UD-Q4_K_M: decode tok/s vs context depth, QSA sparse attention vs dense (MTP off)', 14, weight='bold'),
        text(20, 42, 'llm.wasm in Chrome; llama.cpp b13041 llama-bench -d D -n 32, same session per machine. Sources: results/qsa-depth-2026-12-08-m4.json, results/qsa-depth-2026-12-08.json', 10.5, fill=C['grey'])]
b1, _ = depth_panel(60, 90, 370, 240, 'qsa-depth-2026-12-08-m4.json', 'Apple M4 Max (measured before the GPU n-gram table)', 'metal', 'llama.cpp Metal', 80)
b2, _ = depth_panel(560, 90, 370, 240, 'qsa-depth-2026-12-08.json', 'AMD Ryzen AI 7 PRO 350 + Radeon 860M', 'vulkan', 'llama.cpp Vulkan', 20)
body += b1 + b2
body += legend(60, 392, [('WebGPU QSA', C['wgpu'], 'line'), ('WebGPU dense', C['wgpu'], 'dash'), ('wasm QSA', C['wasm'], 'line'),
                         ('wasm dense', C['wasm'], 'dash'), ('llama.cpp CPU', C['native_cpu'], 'line'), ('llama.cpp GPU (Metal / Vulkan)', C['native_gpu'], 'line')], step=128)
(OUT / 'fig-qsa-depth.svg').write_text(svg(W, H, body, 'QSA decode vs depth'))

# ---------------------------------------------------------------- fig 4: Qwen4 WebGPU decode on the M4, per change
# Each pair is one same-session A/B; the strings are checked against their files.
steps = [
    ('PLE rows: one multi-range request (e02977a)', 'kit-2026-12-08-m4-ple-reads.md', 49.8, 60.9),
    ('n-gram table on the GPU, MTP off (0885cb5)', 'kit-2026-12-08-m4-ple-table.md', 60.8, 73.8),
    ('adaptive MTP vs always-draft (6c9bf88)', 'kit-2026-12-08-m4-mtp-adaptive.md', 62.4, 70.4),
]
consolidated = ('consolidated run, ece7e80', 'kit-2026-12-08-m4-consolidated-summary.md', 73.2, 72.7)
for _, fn, a, b in steps + [consolidated]:
    t = (RES / fn).read_text()
    for v in (a, b):
        assert f'{v}' in t, f'{v} not in {fn}'
W, H = 980, 300
x0, y0, w = 330, 70, 600
vmax = 80
def tx(v):
    return x0 + v / vmax * w
body = [text(20, 24, 'Qwen4-35B-A3B WebGPU decode on the M4 Max (Chrome 158): each change as its own same-session A/B', 14, weight='bold'),
        text(20, 42, 'tok/s, median of 3 runs per arm, 2 interleaved passes. Light bar: before; dark: after. Sources: results/kit-2026-12-08-m4-{ple-reads,ple-table,mtp-adaptive,consolidated-summary}.md', 10.5, fill=C['grey'])]
for v in range(0, vmax + 1, 10):
    body.append(f'<line x1="{tx(v):.1f}" y1="{y0-6}" x2="{tx(v):.1f}" y2="{y0 + 4*48}" stroke="{C["light"]}" stroke-dasharray="2 3"/>')
    body.append(text(tx(v), y0 + 4 * 48 + 14, v, 10, 'middle', C['grey']))
for i, (label, fn, a, b) in enumerate(steps):
    yy = y0 + i * 48
    body.append(text(x0 - 10, yy + 18, label, 11, 'end'))
    body.append(f'<rect x="{x0}" y="{yy}" width="{tx(a)-x0:.1f}" height="14" fill="{C["densegpu"]}"/>')
    body.append(text(tx(a) + 4, yy + 11, f'{a}', 10))
    body.append(f'<rect x="{x0}" y="{yy+16}" width="{tx(b)-x0:.1f}" height="14" fill="{C["wgpu"]}"/>')
    body.append(text(tx(b) + 4, yy + 27, f'{b}  ({b/a:.2f}×)', 10, weight='bold'))
yy = y0 + 3 * 48
label, fn, ours, metal = consolidated
body.append(text(x0 - 10, yy + 18, 'consolidated run (ece7e80) vs llama.cpp Metal', 11, 'end'))
body.append(f'<rect x="{x0}" y="{yy}" width="{tx(ours)-x0:.1f}" height="14" fill="{C["wgpu"]}"/>')
body.append(text(tx(ours) + 4, yy + 11, f'llm.wasm {ours}', 10, weight='bold'))
body.append(f'<rect x="{x0}" y="{yy+16}" width="{tx(metal)-x0:.1f}" height="14" fill="{C["native_gpu"]}"/>')
body.append(text(tx(metal) + 4, yy + 27, f'llama.cpp Metal {metal}', 10))
(OUT / 'fig-qwen4-steps.svg').write_text(svg(W, H, body, 'Qwen4 WebGPU decode per change'))

# ---------------------------------------------------------------- fig 5: architecture
W, H = 980, 470
body = [text(20, 24, 'llm.wasm architecture (one page; no server-side inference)', 14, weight='bold')]
def box(x, y, w, h, title, sub='', fill='#f6f8fa', stroke='#8c959f'):
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}"/>',
           text(x + w / 2, y + (h / 2 if not sub else h / 2 - 4), title, 12, 'middle', weight='bold')]
    if sub:
        out.append(text(x + w / 2, y + h / 2 + 12, sub, 10, 'middle', C['grey']))
    return out
def arrow(x1, y1, x2, y2):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#57606a" stroke-width="1.4" marker-end="url(#a)"/>'
body.insert(0, '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#57606a"/></marker></defs>')
body += box(30, 50, 200, 50, 'GGUF file', 'HTTP Range / OPFS / local File')
body += box(30, 130, 200, 50, 'Loader + repack (JS)', 'header picks the wasm module')
body += box(30, 210, 200, 50, 'Tokenizer, template', 'sampler, grammar (JS)')
body += box(30, 290, 200, 50, 'Engine API', 'createEngine / generate')
body += box(30, 370, 200, 50, 'Chat UI, tools, MCP', 'vision, OPFS cache')
body += [arrow(130, 100, 130, 130), arrow(130, 180, 130, 210), arrow(130, 260, 130, 290), arrow(130, 370, 130, 340)]
body.append(text(375, 70, 'CPU backend (WAT, hand-written)', 12.5, 'middle', C['wasm'], 'bold'))
body += box(270, 85, 210, 50, 'Per-model wasm module', 'arch × quant set × SIMD tier', '#dafbe1', C['wasm'])
body += box(270, 160, 210, 50, 'int8 kernels', 'relaxed SIMD / SIMD128 / scalar', '#dafbe1', C['wasm'])
body += box(270, 235, 210, 50, 'Lockstep Web Workers', 'shared memory, atomic barriers', '#dafbe1', C['wasm'])
body += box(270, 310, 210, 50, 'Multi-memory', 'weights over N × 4 GiB memories', '#dafbe1', C['wasm'])
body.append(text(625, 70, 'GPU backend (WGSL, generated per file)', 12.5, 'middle', C['wgpu'], 'bold'))
body += box(520, 85, 210, 50, 'Whole forward pass', 'matvec, tiled matmul, attention', '#ddf4ff', C['wgpu'])
body += box(520, 160, 210, 50, 'Load-time autotune', 'matvec shape, prefill tiles', '#ddf4ff', C['wgpu'])
body += box(520, 235, 210, 50, 'Expert offload (MoE)', 'GPU cache of experts + RAM', '#ddf4ff', C['wgpu'])
body += box(520, 310, 210, 50, 'GPU n-gram table', 'pleGather on the device', '#ddf4ff', C['wgpu'])
body.append(text(865, 70, 'Model features (both backends)', 12.5, 'middle', '#24292f', 'bold'))
body += box(770, 85, 190, 50, 'Qwen3 / Qwen3.5 / Qwen4', 'dense, DeltaNet, 256-expert MoE')
body += box(770, 160, 190, 50, 'QSA sparse attention', 'context to 16K by default')
body += box(770, 235, 190, 50, 'MTP speculative decode', 'adaptive, output-preserving')
body += box(770, 310, 190, 50, 'Vision encoder', 'mmproj, image tokens')
body += [arrow(230, 315, 270, 260), arrow(230, 315, 520, 260)]
body.append(text(490, 445, 'Backend chosen at load (auto | wasm | webgpu). Tokenizer, sampler and loader are plain JS; no C, Rust or Emscripten.', 11, 'middle', C['grey']))
(OUT / 'fig-architecture.svg').write_text(svg(W, H, body, 'llm.wasm architecture'))

print('wrote', ', '.join(sorted(p.name for p in OUT.glob('fig-*.svg'))))
