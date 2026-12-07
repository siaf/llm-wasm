// Load dist/<name>.wasm (browser: fetch, Node: fs).
export async function loadWasmBytes(name) {
  const url = new URL(`../../dist/${name}.wasm`, import.meta.url);
  if (url.protocol === 'file:') {
    const { readFile } = await import('node:fs/promises');
    return new Uint8Array(await readFile(url));
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`fetch ${url}: ${res.status}`);
  return new Uint8Array(await res.arrayBuffer());
}

// ... as a compiled WebAssembly.Module
export async function loadWasm(name) {
  return WebAssembly.compile(await loadWasmBytes(name));
}