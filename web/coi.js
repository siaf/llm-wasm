// Cross-origin isolation on static hosts without COOP / COEP headers (GitHub Pages): register coi-sw.js (next to
// the page), which adds the headers, and reload once so the page runs under it. Does nothing when the server sends
// the headers itself (scripts/serve.mjs). If the page still isn't isolated after that one reload (no service
// workers, e.g. a private window), it stays single-threaded and the app shows its "Running single-threaded" banner.
(() => {
  const KEY = 'llmwasm.coi.reload';
  const store = (() => { try { return sessionStorage; } catch { return null; } })();
  if (self.crossOriginIsolated) { store?.removeItem(KEY); return; }
  if (!self.isSecureContext || !navigator.serviceWorker || !store) return;
  navigator.serviceWorker.register(new URL('coi-sw.js', document.baseURI)).then((reg) => {
    if (store.getItem(KEY)) return; // reloaded once already and still not isolated
    const reload = () => { store.setItem(KEY, '1'); location.reload(); };
    if (reg.active) reload(); // installed on an earlier visit, but this load bypassed it (hard reload)
    else navigator.serviceWorker.addEventListener('controllerchange', reload, { once: true });
  }).catch(() => { /* no coi-sw.js here, or service workers unavailable: single-threaded */ });
})();
