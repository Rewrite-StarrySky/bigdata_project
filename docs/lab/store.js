// The researcher's own runs, kept only in this browser (IndexedDB). Nothing is uploaded anywhere.
const DB = 'reclab', STORE = 'runs';
function open() {
  return new Promise((res, rej) => {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore(STORE, { keyPath: 'id' });
    r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
  });
}
async function tx(mode, f) {
  const db = await open();
  return new Promise((res, rej) => { const t = db.transaction(STORE, mode), q = f(t.objectStore(STORE)); t.oncomplete = () => res(q?.result); t.onerror = () => rej(t.error); });
}
export const saveRun = run => tx('readwrite', s => s.put(run));
export const deleteRun = id => tx('readwrite', s => s.delete(id));
export const allRuns = () => tx('readonly', s => s.getAll());

/** export/import: per-user arrays as plain arrays */
export function toJSON(runs) {
  return JSON.stringify({ reclab: 1, runs: runs.map(r => ({ ...r, perUser: Object.fromEntries(Object.entries(r.perUser).map(([k, v]) => [k, Array.from(v, x => +x.toPrecision(6))])) })) });
}
// An imported file may come from anyone: keep only well-formed fields, so nothing in it can reach the page as markup.
const KINDS = new Set(['base', 'rerank', 'upload']), str = v => (typeof v === 'string' ? v : ''), num = v => (typeof v === 'number' && Number.isFinite(v) ? v : null);
export function fromJSON(text) {
  const j = JSON.parse(text);
  if (!j || !j.reclab || !Array.isArray(j.runs)) throw new Error('not a RecLab export');
  return j.runs.filter(r => r && typeof r === 'object' && r.agg && typeof r.agg === 'object' && r.perUser && typeof r.perUser === 'object').map(r => ({
    ...r,
    id: typeof r.id === 'string' && /^[\w:.+@-]{1,120}$/.test(r.id) ? r.id : `upload:${Math.random().toString(36).slice(2)}`,
    name: str(r.name).slice(0, 200) || 'imported run', track: str(r.track), kind: KINDS.has(r.kind) ? r.kind : 'upload', local: r.local === true,
    created: typeof r.created === 'string' && /^\d{4}-\d{2}-\d{2}T[\d:.]+Z$/.test(r.created) ? r.created : new Date().toISOString(),
    url: typeof r.url === 'string' && /^https?:\/\//i.test(r.url) ? r.url : '',
    source: str(r.source), desc: str(r.desc), paramsText: str(r.paramsText), algo: str(r.algo), fitSec: num(r.fitSec), msPerUser: num(r.msPerUser),
    params: r.params && typeof r.params === 'object' ? r.params : undefined,
    agg: Object.fromEntries(Object.entries(r.agg).filter(([, v]) => num(v) !== null)),
    perUser: Object.fromEntries(Object.entries(r.perUser).filter(([, v]) => Array.isArray(v)).map(([k, v]) => [k, Float32Array.from(v, Number)])),
    exposure: Array.isArray(r.exposure) ? r.exposure.map(Number) : undefined,
    temporal: Array.isArray(r.temporal) ? r.temporal.map(x => (x && typeof x === 'object' ? x : null)) : undefined,
  }));
}
