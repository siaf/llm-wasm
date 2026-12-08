// Strip machine-specific absolute paths from benchmark output before it is written to results/ (committed):
// the repo root becomes "." and the user's home directory "~", in plain, JSON-escaped and file:/// forms.
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..', '..');

function forms(p) {
  const fwd = p.replaceAll('\\', '/');
  return [...new Set([
    'file:///' + fwd.replace(/^\//, ''), // file:///C:/Users/x/... or file:///home/x/...
    p.replaceAll('\\', '\\\\'), // JSON-escaped backslashes
    p, fwd,
  ])].filter((s) => s.length > 3);
}

const rules = [...forms(root).map((f) => [f, '.']), ...forms(homedir()).map((f) => [f, '~'])];

/** Replace absolute repo / home paths in a string (case-insensitive on Windows drive paths). */
export function scrubText(s) {
  for (const [from, to] of rules) {
    const re = new RegExp(from.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), process.platform === 'win32' ? 'gi' : 'g');
    s = s.replace(re, to);
  }
  return s;
}

/** JSON.stringify with scrubbed paths. */
export const scrubbedJson = (value, space = 1) => scrubText(JSON.stringify(value, null, space));
