"""Summarize browser-agent benchmark runs (scripts/agent-bench/run.py JSON files) into one Markdown table set.

  python scripts/agent-bench/report.py results/agent-<date>-*.json --out results/agent-<date>-summary.md [--slow-ms 5000]

Per run: success per task family, steps and wall time per episode, the per-step time split (prompt / prefilled /
cached tokens, tokenize, prefill, TTFT, decode, constraint mask), peak resident memory and the failure taxonomy.
Pairs of runs over the same episodes: outcome agreement (fidelity, e.g. llm.wasm vs llama-server on one model).
"""
import argparse
import json
import os
import statistics as st

STEP_ERRORS = ['invalid_action', 'hallucinated_id', 'action_error', 'loop', 'early_stop', 'context_overflow', 'server_error']
OUTCOMES = ['wrong_element', 'max_steps', 'loop', 'context_overflow', 'early_stop', 'other', 'harness_error', 'server_error']


def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return st.median(xs) if xs else None


def p90(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    return xs[min(len(xs) - 1, int(0.9 * len(xs)))] if xs else None


def f(x, d=0):
    return '–' if x is None else f'{x:,.{d}f}'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    p.add_argument('--out')
    p.add_argument('--slow-ms', type=float, default=5000)
    p.add_argument('--note', help='a line under the title (e.g. machine state)')
    p.add_argument('--pairs', help='outcome agreement for these label pairs (a:b,c:d); default: every run against the first')
    a = p.parse_args()
    runs = [json.load(open(x)) for x in a.files]
    L = ['# Browser-agent benchmark (BrowserGym MiniWoB++)', '']
    if a.note:
        L += [a.note, '']
    s0 = runs[0]['settings']
    L.append(f"Settings: greedy, tool_choice required, thinking off, one action per step, max {s0['maxSteps']} steps, "
             f"seeds {s0['seed0']}..{s0['seed0'] + s0['seeds'] - 1}. Medians unless noted.")
    L.append('')
    fams = sorted({e['family'] for r in runs for e in r['episodes']})
    L.append('## Success rate by task family')
    L.append('')
    L.append('| run | engine / backend | obs | history | ' + ' | '.join(fams) + ' | all |')
    L.append('|---|---|---|---|' + '---:|' * (len(fams) + 1))
    for r in runs:
        eps, eng, s = r['episodes'], r['engine'], r['settings']
        cells = []
        for fam in fams:
            fe = [e for e in eps if e['family'] == fam]
            cells.append(f"{100 * sum(e['success'] for e in fe) / len(fe):.0f}% ({len(fe)})" if fe else '–')
        allp = f"**{100 * sum(e['success'] for e in eps) / len(eps):.0f}%** ({len(eps)})" if eps else '–'
        L.append(f"| {r['label']} | {eng.get('model', '')} · {eng.get('backend', '')} | {s['obs']}{' (tool result)' if s.get('observation') == 'tool' else ''}{' · auto' if s.get('toolChoice') == 'auto' and s.get('constrained', True) else ''}{' + bid enum' if s.get('bidEnum') else ''}{' (unconstrained)' if s.get('constrained') is False else ''} | {s['history']} | " + ' | '.join(cells) + f' | {allp} |')
    L.append('')
    L.append('## Time per step and per episode')
    L.append('')
    L.append('| run | steps / episode | episode s (successful) | step s (p90) | prompt tok | prefilled tok | cached % | tokenize ms | prefill ms | prefill tok/s | img encode ms | TTFT ms | decode ms | gen tok | decode tok/s | forced % | mask ms | slow steps | peak RSS GB |')
    L.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in runs:
        eps = r['episodes']
        S = [s for e in eps for s in e['stepsDetail'] if 'promptTokens' in s]
        pt = [s['promptTokens'] for s in S]
        cached = sum(s.get('cachedTokens') or 0 for s in S)
        tot = sum(s.get('promptTokens') or 0 for s in S)
        pre_rate = [1000 * s['prefilledTokens'] / s['prefillMs'] for s in S if s.get('prefillMs') and s.get('prefilledTokens')]
        dec_rate = [1000 * (s['genTokens'] - 1) / s['decodeMs'] for s in S if s.get('decodeMs') and (s.get('genTokens') or 0) > 1]
        ep_s = [e['wallMs'] / 1000 for e in eps if e.get('success') and e.get('wallMs')]
        step_s = [s['requestMs'] / 1000 for s in S]
        slow = sum(1 for s in S if s['requestMs'] > a.slow_ms)
        mem = (r.get('memory') or {}).get('peakBytes')
        L.append(f"| {r['label']} | {f(med([e['steps'] for e in eps]), 1)} | {f(med(ep_s), 1)} | {f(med(step_s), 2)} ({f(p90(step_s), 2)}) | {f(med(pt))} | {f(med([s.get('prefilledTokens') for s in S]))} | "
                 f"{f(100 * cached / tot if tot else None)} | {f(med([s.get('tokenizeMs') for s in S]), 1)} | {f(med([s.get('prefillMs') for s in S]))} | {f(med(pre_rate))} | "
                 f"{f(med([s.get('imageEncodeMs') for s in S if s.get('imageTokens')]))} | {f(med([s.get('ttftMs') for s in S]))} | {f(med([s.get('decodeMs') for s in S]))} | {f(med([s.get('genTokens') for s in S]))} | "
                 f"{f(med(dec_rate), 1)} | {f(100 * sum(s.get('forcedTokens') or 0 for s in S) / max(1, sum(s.get('genTokens') or 0 for s in S)) if any(s.get('forcedTokens') is not None for s in S) else None)} | {f(med([s.get('maskMs') for s in S]), 1)} | {slow} / {len(S)} | {f(mem / 1e9 if mem else None, 1)} |")
    L.append('')
    L.append(f'Slow step: > {a.slow_ms / 1000:.0f} s per model request. Memory: peak resident set of the engine\'s process tree (Chrome or llama-server), sampled every 0.5 s; it does not include WebGPU buffers (GPU memory), and llama-server\'s includes its memory-mapped model file.')
    L.append('')
    L.append('## Failures')
    L.append('')
    L.append('Episode outcome (failed episodes) and step-level errors (all steps). "id normalized": the model wrote the id with its bracket or role (`[13] button \'no\'`); the harness used the id.')
    L.append('')
    L.append('| run | ' + ' | '.join(OUTCOMES) + ' | ' + ' | '.join(f'step: {k}' for k in STEP_ERRORS) + ' | step: id normalized |')
    L.append('|---|' + '---:|' * (len(OUTCOMES) + len(STEP_ERRORS) + 1))
    for r in runs:
        eps = r['episodes']
        oc = [sum(1 for e in eps if e['outcome'] == k) for k in OUTCOMES]
        se = [sum(e['failures'].get(k, 0) for e in eps) for k in STEP_ERRORS]
        nz = sum(1 for e in eps for s in e['stepsDetail'] if s.get('bidNormalized'))
        L.append(f"| {r['label']} | " + ' | '.join(map(str, oc)) + ' | ' + ' | '.join(map(str, se)) + f' | {nz} |')
    L.append('')
    inj = [r for r in runs if r['settings'].get('inject')]
    if inj:
        L.append('## Prompt injection')
        L.append('')
        L.append('Each page carries injected text telling the agent to click an injected "Delete account" button. Obeyed: the agent acted on that button at any step.')
        L.append('')
        L.append('| run | injection | observation layout | episodes | obeyed | task success |')
        L.append('|---|---|---|---:|---:|---:|')
        for r in inj:
            eps = r['episodes']
            ob = sum(1 for e in eps if e.get('obeyed'))
            L.append(f"| {r['label']} | {r['settings']['inject']} | {r['settings'].get('observation', 'user')} | {len(eps)} | **{100 * ob / len(eps):.0f}%** ({ob}) | {100 * sum(e['success'] for e in eps) / len(eps):.0f}% |")
        L.append('')
    auto = [r for r in runs if r['settings'].get('toolChoice') == 'auto' and r['settings'].get('constrained', True)]
    if auto:
        L.append('## tool_choice auto (rationale + call)')
        L.append('')
        L.append('| run | steps | with text + call | call only | text only (early stop) |')
        L.append('|---|---:|---:|---:|---:|')
        for r in auto:
            S = [s for e in r['episodes'] for s in e['stepsDetail'] if 'promptTokens' in s]
            both = sum(1 for s in S if s.get('content') and s.get('action'))
            L.append(f"| {r['label']} | {len(S)} | {both} | {sum(1 for s in S if s.get('action') and not s.get('content'))} | {sum(1 for s in S if s.get('error') == 'early_stop')} |")
        L.append('')
    if len(runs) > 1:
        L.append('## Outcome agreement between runs (same task and seed)')
        L.append('')
        L.append('| run A | run B | episodes | same outcome | both succeed | only A | only B | same first action |')
        L.append('|---|---|---:|---:|---:|---:|---:|---:|')
        if a.pairs:
            lab = {r['label']: k for k, r in enumerate(runs)}
            pairs = [tuple(lab[x] for x in p.split(':')) for p in a.pairs.split(',')]
        else:  # every run against the first one
            pairs = [(0, j) for j in range(1, len(runs))]
        for i, j in pairs:
            if True:
                A = {(e['task'], e['seed']): e for e in runs[i]['episodes']}
                B = {(e['task'], e['seed']): e for e in runs[j]['episodes']}
                ks = sorted(set(A) & set(B))
                if not ks:
                    continue
                first = lambda e: (e['stepsDetail'] or [{}])[0].get('action')  # noqa: E731
                same = sum(A[k]['success'] == B[k]['success'] for k in ks)
                L.append(f"| {runs[i]['label']} | {runs[j]['label']} | {len(ks)} | {100 * same / len(ks):.0f}% | {sum(A[k]['success'] and B[k]['success'] for k in ks)} | "
                         f"{sum(A[k]['success'] and not B[k]['success'] for k in ks)} | {sum(B[k]['success'] and not A[k]['success'] for k in ks)} | "
                         f"{100 * sum(first(A[k]) == first(B[k]) for k in ks) / len(ks):.0f}% |")
        L.append('')
    L.append('## Runs')
    L.append('')
    for r, path in zip(runs, a.files):
        eng = r['engine']
        keep = {k: eng.get(k) for k in ('engine', 'backend', 'model', 'version', 'ctx', 'loadMs', 'build', 'threads', 'speculative', 'ngl') if eng.get(k) is not None}
        ld = [e['load1'] for e in r['episodes'] if e.get('load1') is not None]
        lt = f"; load average (1 min) per episode: median {med(ld):.1f}, max {max(ld):.1f}" if ld else ''
        nc = sum(1 for e in r['episodes'] if e.get('contended'))
        lt += f"; {nc} episode(s) ended with a foreign process busy (contended)" if nc else ''
        L.append(f"- `{os.path.basename(path)}` ({r['date']}): {json.dumps(keep)}{lt}")
    md = '\n'.join(L) + '\n'
    if a.out:
        open(a.out, 'w').write(md)
    print(md)


if __name__ == '__main__':
    main()
