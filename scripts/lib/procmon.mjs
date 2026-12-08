// Process-tree memory monitor (Windows: a PowerShell sampling loop; Linux: /proc; macOS: ps + footprint).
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
// macOS numbers: ws = RSS (ps, resident incl. file-backed pages such as an mmapped model), priv = phys_footprint and
// peak = phys_footprint_peak (footprint(1): Activity Monitor's "Memory"; dirty + compressed memory incl. Metal / IOSurface
// allocations, so a GPU process's buffers count; exact, OS-tracked peak). footprint costs ~0.1 s per call, so it runs
// in the background every `footprintMs` and samples carry its latest values; the peak is exact regardless.
import { spawn, execFile } from 'node:child_process';
import { basename } from 'node:path';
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

const run = (cmd, args) => new Promise((resolve) => execFile(cmd, args, { maxBuffer: 64 << 20 }, (e, out) => resolve(e && !out ? '' : String(out))));
// footprint(1) output -> pid -> { foot, peak } (bytes)
function parseFootprint(text) {
  const out = new Map(), unit = { B: 1, KB: 1024, MB: 2 ** 20, GB: 2 ** 30 };
  let pid = null;
  for (const line of text.split('\n')) {
    const h = /\[(\d+)\]: \d+-bit\s+Footprint:/.exec(line);
    if (h) { pid = Number(h[1]); out.set(pid, { foot: 0, peak: 0 }); continue; }
    const m = /^\s+phys_footprint(_peak)?: ([\d.]+) (B|KB|MB|GB)/.exec(line);
    if (m && pid != null) out.get(pid)[m[1] ? 'peak' : 'foot'] = Math.round(Number(m[2]) * unit[m[3]]);
  }
  return out;
}
const SELF = ['ps', 'footprint']; // the monitor's own children
function darwinMonitor(root, includeRoot, exclude, names, footprintMs) {
  let feet = new Map(), busy = false, lastFoot = 0;
  return async () => {
    const [stat, cmds] = await Promise.all([run('ps', ['-axww', '-o', 'pid=,ppid=,rss=,comm=']), run('ps', ['-axww', '-o', 'pid=,args='])]);
    const info = {}, kids = {}, args = {};
    for (const l of cmds.split('\n')) { const m = /^\s*(\d+) (.*)$/.exec(l); if (m) args[m[1]] = m[2]; }
    for (const l of stat.split('\n')) {
      const m = /^\s*(\d+)\s+(\d+)\s+(\d+) (.*)$/.exec(l);
      if (!m) continue;
      const pid = Number(m[1]), ppid = Number(m[2]), name = basename(m[4]).trim();
      const cmd = args[m[1]] ?? '';
      const type = ((/--type=([\w-]+)/.exec(cmd) || [])[1] || 'main') + ((/--utility-sub-type=([\w.-]+)/.exec(cmd) || [])[1] ? `:${/--utility-sub-type=([\w.-]+)/.exec(cmd)[1]}` : '');
      info[pid] = { pid, name, type, ws: Number(m[3]) * 1024 };
      (kids[ppid] ??= []).push(pid);
    }
    let pids;
    if (names.length) pids = Object.values(info).filter((p) => names.includes(p.name)).map((p) => p.pid);
    else {
      pids = [];
      const stack = includeRoot ? [root] : [...(kids[root] || [])];
      while (stack.length) {
        const p = stack.pop();
        if (info[p] && !exclude.includes(info[p].name.toLowerCase()) && !SELF.includes(info[p].name)) pids.push(p);
        stack.push(...(kids[p] || []));
      }
    }
    if (pids.length && !busy && Date.now() - lastFoot >= footprintMs) {
      busy = true;
      const done = run('footprint', pids.map(String)).then((t) => { feet = parseFootprint(t); lastFoot = Date.now(); busy = false; });
      if (!lastFoot) await done; // the first sample waits for real numbers
    }
    const procs = pids.map((pid) => {
      const f = feet.get(pid);
      return { ...info[pid], priv: f?.foot ?? 0, peak: f?.peak ?? 0, peakPriv: f?.peak ?? 0 };
    });
    return { t: Date.now(), procs };
  };
}

export async function startMonitor({
  root = process.pid, includeRoot = false,
  exclude = ['node', 'powershell', 'pwsh', 'conhost', 'cmd'], intervalMs = 200, treeMs = 1500,
  names = [], maxTreeRefreshes = 0, footprintMs = 1000,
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
        sampledPeakWs: Math.max(prev?.sampledPeakWs ?? 0, p.ws), // max sampled ws (macOS: RSS, whose peak the OS doesn't track)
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
  } else if (process.platform === 'darwin') {
    const snap = darwinMonitor(root, includeRoot, exclude, names, footprintMs);
    let stopped = false, inFlight = false;
    timer = setInterval(async () => {
      if (inFlight || stopped) return;
      inFlight = true;
      try { const s = await snap(); if (!stopped) ingest(s); } finally { inFlight = false; }
    }, intervalMs);
    const clear = () => { stopped = true; };
    timer.stopDarwin = clear;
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
        topSampledPeakWs: byProcess[0]?.sampledPeakWs ?? 0,
        byProcess,
      };
    },
    async stop() {
      if (child) {
        if (child.exitCode == null) { const ex = new Promise((r) => child.once('exit', r)); child.kill(); await ex; }
      }
      if (timer) { timer.stopDarwin?.(); clearInterval(timer); }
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
