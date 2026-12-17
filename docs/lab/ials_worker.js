// One worker of the iALS pool (lab/pool.js): keeps the interaction rows and solves the block of rows it is sent.
import { ialsRows } from './algos.js';

const rows = {};
self.onmessage = ({ data: m }) => {
  try {
    if (m.type === 'rows') { const { ptr, idx } = m; rows[m.key] = { ptr, idx, row: f => idx.subarray(ptr[f], ptr[f + 1]) }; return; }
    ialsRows(m.G, m.GtG, rows[m.key], m.f0, m.f1, m.d, m.alpha, m.reg, m.F, m.f0);
    self.postMessage({ F: m.F }, [m.F.buffer]);
  } catch (e) { self.postMessage({ err: String(e.message || e) }); }
};
