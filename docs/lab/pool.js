// Worker pool for the parallel iALS fit (lab/ials_worker.js), used by the page's worker only. Each half-step's rows are
// split into contiguous blocks of about equal work, and every worker solves its block with ialsRows, the same code as
// the sequential fit, so the trained model is identical; only the waiting time changes.
export function makePool(n) {
  const ws = Array.from({ length: n }, () => new Worker(new URL('./ials_worker.js', import.meta.url), { type: 'module' }));
  const send = (w, msg, transfer) => new Promise((res, rej) => {
    w.onmessage = ({ data }) => (data.err ? rej(new Error('pool: ' + data.err)) : res(data));
    w.onerror = e => { e.preventDefault?.(); rej(new Error('pool: ' + (e.message || 'worker failed to start'))); };
    w.postMessage(msg, transfer);
  });
  let rows = null;
  return {
    size: n,
    setRows(r) { rows = r; for (const w of ws) for (const [key, c] of Object.entries(r)) w.postMessage({ type: 'rows', key, ptr: c.ptr, idx: c.idx }); },
    async ialsHalf(F, G, key, nF, GtG, d, p) {
      const c = rows[key], cost = f => (c.ptr[f + 1] - c.ptr[f]) * d * d / 2 + d * d * d / 6;
      let tot = 0; for (let f = 0; f < nF; f++) tot += cost(f);
      const cuts = [0]; let acc = 0;
      for (let f = 0; f < nF; f++) { acc += cost(f); while (cuts.length < ws.length && acc >= tot * cuts.length / ws.length) cuts.push(f + 1); }
      cuts.push(nF);
      await Promise.all(ws.map((w, k) => {
        const f0 = cuts[k], f1 = cuts[k + 1];
        if (f1 == null || f0 >= f1) return null;
        const blk = F.slice(f0 * d, f1 * d);
        return send(w, { type: 'half', key, G, GtG, f0, f1, d, alpha: p.alpha, reg: p.reg, F: blk }, [blk.buffer]).then(r => F.set(r.F, f0 * d));
      }));
    },
    close() { ws.forEach(w => w.terminate()); },
  };
}
