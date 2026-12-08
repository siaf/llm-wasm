// Storage quota preflight + errors for model downloads (src/js/model-cache.js, web/app.js). Loaded lazily, when a download starts.

// Storage quota (Firefox gives a fresh profile's site ~10 % of the disk, more once persisted): a download that can't
// fit is refused before it starts, and a QuotaExceededError while writing becomes the same error.
const QUOTA_MARGIN = (bytes) => 64 * 2 ** 20 + 0.02 * bytes;
/**
 * Does a download of `bytes` (the whole file; `have` of them already stored) fit the site's storage? est: { quota,
 * usage } (navigator.storage.estimate()). { ok, need (bytes + margin), quota, usage (by everything else), available
 * (quota - usage) }; ok: true when the quota is unknown.
 */
export function quotaVerdict(bytes, est = {}, { have = 0 } = {}) {
  const margin = QUOTA_MARGIN(bytes), need = Math.ceil(bytes + margin), quota = est.quota ?? null, usage = Math.max(0, (est.usage ?? 0) - have);
  const available = quota == null ? null : Math.max(0, quota - usage);
  return { ok: available == null || need <= available, need, quota, usage, available };
}
const GB = (b) => `${(b / 1e9).toFixed(b >= 10e9 ? 0 : 1)} GB`;
/** The storage error: error.code 'quota', error.quota = quotaVerdict(); message "needs X GB, this browser allows Y". */
export function quotaError(v, cause) {
  const msg = `Not enough storage: this model needs ${GB(v.need)}, this browser allows this site ${v.quota != null ? GB(v.quota) : 'less'}`
    + (v.quota != null && v.usage > 1e8 ? ` (${GB(v.usage)} already used by other downloaded models)` : '') + '.';
  return Object.assign(new Error(msg), { code: 'quota', quota: v, ...(cause && { cause }) });
}
export const isQuotaError = (e) => e?.code === 'quota' || e?.name === 'QuotaExceededError' || /quota/i.test(String(e?.message || ''));
/** Preflight: throws quotaError when `bytes` (`have` already stored) don't fit (no-op when the browser has no estimate()). */
export async function checkQuota(bytes, { have = 0, estimate = () => navigator.storage.estimate() } = {}) {
  let est;
  try { est = await estimate(); } catch { return null; }
  const v = quotaVerdict(bytes, est, { have });
  if (!v.ok) throw quotaError(v);
  return v;
}

/** A QuotaExceededError during the download as quotaError (the estimate now, `have` bytes of this file stored). */
export async function quotaFrom(total, have, cause) {
  let est = {};
  try { est = await navigator.storage.estimate(); } catch { /* none */ }
  return quotaError({ ...quotaVerdict(total, est, { have }), ok: false }, cause);
}
/** e as the quota error when it is one (a QuotaExceededError while writing), else e. */
export const asQuota = async (e, total, have) => (isQuotaError(e) && e.code !== 'quota' ? quotaFrom(total, have, e) : e);
