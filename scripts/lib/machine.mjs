// Machine description for benchmark results (zero dependencies; Windows, macOS, Linux).
// Everything is best effort: a probe that fails leaves its field null.
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import os from 'node:os';

const sh = (cmd, args, timeout = 15000) => {
  try { return execFileSync(cmd, args, { encoding: 'utf8', timeout, windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] }).trim(); } catch { return null; }
};
const ps = (script) => sh('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', script]);
const json = (s) => { try { return s ? JSON.parse(s) : null; } catch { return null; } };
const arr = (x) => (x == null ? [] : Array.isArray(x) ? x : [x]);

// hostname: the kit's machine label, never the real host name (P-amd-1: committed results must not name the machine;
// test/no-local-paths.test.js checks it)
export function describeMachine({ label } = {}) {
  const m = {
    hostname: label || 'machine', platform: process.platform, arch: process.arch, node: process.version,
    cpu: os.cpus()[0]?.model?.trim() ?? null, logicalCpus: os.cpus().length, physicalCores: null, coreTypes: null,
    ramBytes: os.totalmem(), memory: null, gpus: [], os: `${os.type()} ${os.release()}`, power: null, date: new Date().toISOString(),
  };
  if (process.platform === 'win32') {
    const w = json(ps(`$c = Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed;
      $o = Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,BuildNumber;
      $m = @(Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity,Speed,ConfiguredClockSpeed,SMBIOSMemoryType,PartNumber);
      $g = @(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,AdapterRAM);
      $b = Get-CimInstance Win32_Battery | Select-Object -First 1 BatteryStatus;
      @{ cpu = $c; os = $o; mem = $m; gpu = $g; battery = $b } | ConvertTo-Json -Depth 4 -Compress`));
    if (w) {
      m.cpu = w.cpu?.Name?.trim() ?? m.cpu;
      m.physicalCores = w.cpu?.NumberOfCores ?? null;
      m.cpuMaxMHz = w.cpu?.MaxClockSpeed ?? null;
      m.os = `${w.os?.Caption} ${w.os?.Version} (build ${w.os?.BuildNumber})`;
      const dimms = arr(w.mem);
      const types = { 26: 'DDR4', 34: 'DDR5', 35: 'LPDDR5', 30: 'LPDDR4', 24: 'DDR3' };
      m.memory = {
        modules: dimms.length, moduleBytes: dimms.map((d) => Number(d.Capacity)), mtPerS: dimms[0]?.ConfiguredClockSpeed || dimms[0]?.Speed || null,
        type: types[dimms[0]?.SMBIOSMemoryType] ?? (dimms[0]?.SMBIOSMemoryType != null ? `SMBIOS type ${dimms[0].SMBIOSMemoryType}` : null),
        part: dimms[0]?.PartNumber?.trim() ?? null,
        // DIMM count x 64-bit channel x MT/s: an upper bound, valid for one DIMM per channel (soldered LPDDR reports differently)
        theoreticalGBps: dimms.length && (dimms[0]?.ConfiguredClockSpeed || dimms[0]?.Speed) ? (dimms.length * 8 * (dimms[0].ConfiguredClockSpeed || dimms[0].Speed)) / 1000 : null,
      };
      m.gpus = arr(w.gpu).map((g) => ({ name: g.Name, driver: g.DriverVersion }));
      m.power = w.battery ? (w.battery.BatteryStatus === 1 ? 'battery' : 'AC') : 'AC (no battery)';
    }
    const nv = sh('nvidia-smi', ['--query-gpu=name,driver_version,memory.total,power.limit', '--format=csv,noheader']);
    if (nv) m.nvidia = nv.split(/\r?\n/).map((l) => l.trim());
  } else if (process.platform === 'darwin') {
    const n = (k) => { const v = sh('sysctl', ['-n', k]); return v == null ? null : Number(v) || v; };
    m.cpu = sh('sysctl', ['-n', 'machdep.cpu.brand_string']) ?? m.cpu;
    m.physicalCores = n('hw.physicalcpu');
    m.coreTypes = { performance: n('hw.perflevel0.physicalcpu'), efficiency: n('hw.perflevel1.physicalcpu') };
    m.ramBytes = n('hw.memsize') ?? m.ramBytes;
    m.os = `macOS ${sh('sw_vers', ['-productVersion'])} (${sh('sw_vers', ['-buildVersion'])})`;
    const hw = json(sh('system_profiler', ['SPHardwareDataType', 'SPDisplaysDataType', 'SPMemoryDataType', '-json'], 30000));
    if (hw) {
      const h = hw.SPHardwareDataType?.[0] ?? {};
      m.model = `${h.machine_name ?? ''} ${h.machine_model ?? ''}`.trim();
      m.chip = h.chip_type ?? null;
      m.memory = { type: hw.SPMemoryDataType?.[0]?.dimm_type ?? null, size: h.physical_memory ?? null };
      m.gpus = arr(hw.SPDisplaysDataType).map((g) => ({ name: g.sppci_model ?? g._name, cores: g.sppci_cores ?? null, metal: g.spdisplays_mtlgpufamilysupport ?? null }));
    }
    const batt = sh('pmset', ['-g', 'batt']);
    m.power = batt ? (/AC Power/.test(batt) ? 'AC' : 'battery') : null;
  } else {
    try { m.os = /PRETTY_NAME="([^"]+)"/.exec(readFileSync('/etc/os-release', 'utf8'))?.[1] ?? m.os; } catch { /* */ }
    const l = sh('lscpu', []);
    if (l) {
      const g = (k) => new RegExp(`^${k}:\\s*(.+)$`, 'm').exec(l)?.[1]?.trim();
      m.physicalCores = Number(g('Core\\(s\\) per socket')) * Number(g('Socket\\(s\\)')) || null;
    }
    const nv = sh('nvidia-smi', ['--query-gpu=name,driver_version,memory.total', '--format=csv,noheader']);
    if (nv) m.nvidia = nv.split(/\r?\n/);
    if (/microsoft/i.test(os.release())) m.virtualization = 'WSL2';
  }
  return m;
}

if (import.meta.url === `file://${process.argv[1]}` || process.argv[1]?.endsWith('machine.mjs')) console.log(JSON.stringify(describeMachine(), null, 2));
