// Process-tree memory monitor (Windows: a PowerShell sampling loop; Linux: /proc).
//
//   const mon = await startMonitor({ root: pid, includeRoot: false });
//   const snap = await mon.sample();   // next snapshot {t, procs: [{pid, name, type, ws, priv, peak}], total}
//   const summary = await mon.stop();
//
// Windows numbers: WorkingSet64 (resident, incl. shared / file-backed pages such as an mmapped
// model), PrivateMemorySize64 (private commit) and PeakWorkingSet64 (exact, OS-tracked, per
// process). The process tree (descendants of `root`, minus `exclude` names) is re-read every
// `treeMs`; memory every `intervalMs`. `peak.wsSum` is the max over samples of the summed working
// sets (sampled: a lower bound of the true peak); `byProcess[i].peakWs` is exact per process.
// `names` mode (native engines): watch every process with one of these image names instead of a
// tree (cheap, no WMI; start the monitor before spawning the process so no sample is missed).
// `maxTreeRefreshes` stops re-reading the tree (WMI query, ~0.1 s CPU) once the browser is up.
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { readFileSync, readdirSync } from 'node:fs';

const PS_SCRIPT = String.raw`
param([int]$Root, [int]$IncludeRoot, [int]$IntervalMs, [int]$TreeMs, [string]$Exclude, [string]$Names, [int]$MaxTreeRefreshes)
$ErrorActionPreference = 'SilentlyContinue'
$ex = @($Exclude.ToLower().Split(',') | Where-Object { $_ })
$tree = @{}; $lastTree = [datetime]::MinValue; $refreshes = 0
$byName = @($Names.Split(',') | Where-Object { $_ })
function Refresh-Tree {
  $all = Get-CimInstance Win32_Process -Property ProcessId,ParentProcessId,Name,CommandLine
  $kids = @{}
  foreach ($p in $all) { $k = [int]$p.ParentProcessId; if (-not $kids.ContainsKey($k)) { $kids[$k] = @() }; $kids[$k] += $p }
  $out = @{}
  $stack = New-Object System.Collections.Stack
  if ($IncludeRoot) { foreach ($p in $all) { if ([int]$p.ProcessId -eq $Root) { $stack.Push($p) } } }
  else { foreach ($c in $kids[$Root]) { $stack.Push($c) } }
  while ($stack.Count) {
    $p = $stack.Pop()
    if ([int]$p.ProcessId -eq $PID) { continue }
    $name = ($p.Name -replace '\.exe$','').ToLower()
    $type = 'main'
    if ($p.CommandLine -match '--type=([\w-]+)') { $type = $Matches[1] }
    if ($p.CommandLine -match '--utility-sub-type=([\w.-]+)') { $type = $type + ':' + $Matches[1] }
    if (-not ($ex -contains $name)) { $out[[int]$p.ProcessId] = @{ name = $name; type = $type } }
    foreach ($c in $kids[[int]$p.ProcessId]) { $stack.Push($c) }
  }
  return $out
}
while ($true) {
  $now = Get-Date
  if ($byName.Count) {
    $tree = @{}
    foreach ($n in $byName) { foreach ($p in [System.Diagnostics.Process]::GetProcessesByName($n)) { $tree[[int]$p.Id] = @{ name = $n; type = 'main' } } }
  } elseif ((($now - $lastTree).TotalMilliseconds -ge $TreeMs) -and ($MaxTreeRefreshes -le 0 -or $refreshes -lt $MaxTreeRefreshes)) { $tree = Refresh-Tree; $lastTree = $now; $refreshes++ }
  $procs = @()
  foreach ($id in @($tree.Keys)) {
    $p = $null
    try { $p = [System.Diagnostics.Process]::GetProcessById($id) } catch { }
    if ($p) {
      $procs += @{ pid = $id; name = $tree[$id].name; type = $tree[$id].type; ws = $p.WorkingSet64; priv = $p.PrivateMemorySize64; peak = $p.PeakWorkingSet64; peakPriv = $p.PeakPagedMemorySize64 }
    }
  }
  $line = @{ t = [int64](($now.ToUniversalTime() - [datetime]'1970-01-01').TotalMilliseconds); procs = $procs } | ConvertTo-Json -Compress -Depth 4
  [Console]::Out.WriteLine($line)
  [Console]::Out.Flush()
  Start-Sleep -Milliseconds $IntervalMs
}
`;

function linuxSnapshot(root, includeRoot, exclude) {
  const procs = [];
  try {
    const kids = {}, info = {};
    for (const d of readdirSync('/proc')) {
      if (!/^\d+$/.test(d)) continue;
      try {
        const st = readFileSync(`/proc/${d}/stat`, 'utf8');
        const ppid = Number(st.slice(st.lastIndexOf(')') + 2).split(' ')[1]);
        const status = readFileSync(`/proc/${d}/status`, 'utf8');
        const kb = (k) => Number((new RegExp(`^${k}:\\s+(\\d+)`, 'm').exec(status) || [])[1] || 0) * 1024;
        const name = (/^Name:\s+(.*)$/m.exec(status) || [])[1] || '';
        const cmd = readFileSync(`/proc/${d}/cmdline`, 'utf8');
        const type = (/--type=([\w-]+)/.exec(cmd) || [])[1] || 'main';
        info[d] = { pid: Number(d), name, type, ws: kb('VmRSS'), priv: kb('RssAnon'), peak: kb('VmHWM'), peakPriv: 0 };
        (kids[ppid] ??= []).push(Number(d));
      } catch { /* raced with exit */ }
    }
    const stack = includeRoot ? [root] : [...(kids[root] || [])];
    while (stack.length) {
      const p = stack.pop();
      if (info[p] && !exclude.includes(info[p].name.toLowerCase())) procs.push(info[p]);
      stack.push(...(kids[p] || []));
    }
  } catch { /* no /proc */ }
  return { t: Date.now(), procs };
}

export async function startMonitor({
  root = process.pid, includeRoot = false,
  exclude = ['node', 'powershell', 'pwsh', 'conhost', 'cmd'], intervalMs = 200, treeMs = 1500,
  names = [], maxTreeRefreshes = 0,
} = {}) {
  const samples = [];
  const peakByPid = new Map();
  let wsSumPeak = 0, privSumPeak = 0, last = null;
  let waiters = [];
  const ingest = (s) => {
    s.procs = Array.isArray(s.procs) ? s.procs : s.procs ? [s.procs] : [];
    let ws = 0, priv = 0;
    for (const p of s.procs) {
      ws += p.ws; priv += p.priv;
      const prev = peakByPid.get(p.pid);
      peakByPid.set(p.pid, {
        pid: p.pid, name: p.name, type: p.type,
        peakWs: Math.max(prev?.peakWs ?? 0, p.peak || p.ws), peakPriv: Math.max(prev?.peakPriv ?? 0, p.peakPriv || p.priv),
        lastWs: p.ws, lastPriv: p.priv,
      });
    }
    s.total = { ws, priv };
    wsSumPeak = Math.max(wsSumPeak, ws);
    privSumPeak = Math.max(privSumPeak, priv);
    samples.push({ t: s.t, ws, priv });
    last = s;
    const w = waiters; waiters = [];
    for (const r of w) r(s);
  };

  let child = null, timer = null;
  if (process.platform === 'win32') {
    child = spawn('powershell.exe', ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-Command',
      `& { ${PS_SCRIPT} } -Root ${root} -IncludeRoot ${includeRoot ? 1 : 0} -IntervalMs ${intervalMs} -TreeMs ${treeMs} -Exclude '${exclude.join(',')}' -Names '${names.join(',')}' -MaxTreeRefreshes ${maxTreeRefreshes}`],
    { stdio: ['ignore', 'pipe', 'ignore'], windowsHide: true });
    createInterface({ input: child.stdout }).on('line', (line) => {
      try { ingest(JSON.parse(line)); } catch { /* partial line */ }
    });
  } else {
    timer = setInterval(() => {
      const s = linuxSnapshot(names.length ? 1 : root, names.length ? false : includeRoot, exclude);
      if (names.length) s.procs = s.procs.filter((p) => names.includes(p.name));
      ingest(s);
    }, intervalMs);
  }
  const next = (ms = 5000) => Promise.race([new Promise((r) => waiters.push(r)), new Promise((r) => setTimeout(() => r(null), ms))]);
  await next(20000); // PowerShell start-up

  return {
    /** Wait for the next sample (fresh numbers after an event); after the tree changes, call twice. */
    sample: () => next(),
    last: () => last,
    summary() {
      const byProcess = [...peakByPid.values()].sort((a, b) => b.peakWs - a.peakWs);
      return {
        samples: samples.length,
        peakWsSum: wsSumPeak, peakPrivSum: privSumPeak,
        // the biggest process: browser = the renderer holding the wasm memory; native = the process itself
        topPeakWs: byProcess[0]?.peakWs ?? 0, topPeakPriv: byProcess[0]?.peakPriv ?? 0, topType: byProcess[0]?.type ?? null,
        byProcess,
      };
    },
    async stop() {
      if (child) {
        if (child.exitCode == null) { const ex = new Promise((r) => child.once('exit', r)); child.kill(); await ex; }
      }
      if (timer) clearInterval(timer);
      return this.summary();
    },
  };
}

/** Totals of a snapshot, optionally only some process types (prefix match, e.g. ['renderer']). */
export function totals(s, types) {
  if (!s) return null;
  const ps = types ? s.procs.filter((p) => types.some((t) => String(p.type).startsWith(t))) : s.procs;
  return { ws: ps.reduce((a, p) => a + p.ws, 0), priv: ps.reduce((a, p) => a + p.priv, 0), n: ps.length };
}
