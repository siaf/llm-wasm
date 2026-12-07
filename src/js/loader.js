// Load dist/<name>.wasm as a compiled WebAssembly.Module (browser: fetch, Node: fs).
export async function loadWasm(name) {
  const url = new URL(`../../dist/${name}.wasm`, import.meta.url);
  if (url.protocol === 'file:') {
    const { readFile } = await import('node:fs/promises');
    return WebAssembly.compile(await readFile(url));
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`fetch ${url}: ${res.status}`);
  return WebAssembly.compile(await res.arrayBuffer());
}
