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
export function fromJSON(text) {
  const j = JSON.parse(text);
  if (!j.reclab) throw new Error('not a RecLab export');
  return j.runs.map(r => ({ ...r, perUser: Object.fromEntries(Object.entries(r.perUser).map(([k, v]) => [k, Float32Array.from(v)])) }));
}
