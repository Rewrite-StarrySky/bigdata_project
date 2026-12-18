// RecLab data layer: parsing, the official preprocessing/splitting protocols, split checksum and dataset profile.
// Pure ES module: used by the web page (main thread / worker) and by Node (pipeline/lab_build.mjs).
//
// Protocol A ("time"): the rules of the course project's src/prep.py — drop duplicate (user,item) pairs keeping the
//   earliest, 10-core filter on users and items, global chronological 80/10/10 cut at the 80% and 90% timestamp
//   quantiles (linear interpolation, as pandas.Series.quantile), valid/test keep only users and items seen in train.
// Protocol B ("random"): same filtering, then a seeded shuffle (mulberry32, seed 2020) and an 80/10/10 cut by position.
// Internal ids: users and items seen in train, numbered in ascending order of their original ids.

export const PROTOCOLS = {
  time: { label: 'A · global time split 80/10/10', leak: false },
  random: { label: 'B · random split 80/10/10 (seed 2020)', leak: true },
};

// ------------------------------------------------------------------------------------------------ parsing
// Known raw formats. `cols` are 0-based positions of user, item, timestamp.
export const FORMATS = {
  'ml-1m': { label: 'MovieLens-1M ratings.dat (user::item::rating::timestamp)', sep: '::', header: false, cols: [0, 1, 3] },
  'ml-100k': { label: 'MovieLens-100K u.data (user item rating timestamp, tab)', sep: '\t', header: false, cols: [0, 1, 3] },
  'ml-csv': { label: 'MovieLens ratings.csv (userId,movieId,rating,timestamp)', sep: ',', header: true, cols: [0, 1, 3] },
  'presplit': { label: 'Pre-split file with header user,item,ts', sep: ',', header: true, cols: [0, 1, 2] },
};

export function guessFormat(fileName, firstLine) {
  const n = fileName.toLowerCase();
  if (n.endsWith('ratings.dat') || firstLine.includes('::')) return 'ml-1m';
  if (n.endsWith('u.data')) return 'ml-100k';
  if (/^userid,movieid,rating,timestamp/i.test(firstLine)) return 'ml-csv';
  if (/^user,item,ts\b/i.test(firstLine)) return 'presplit';
  return null;
}

// Generic CSV/TSV: find the columns by header name.
const NAMES = {
  user: ['user', 'user_id', 'userid', 'uid', 'customer_id', 'visitorid'],
  item: ['item', 'item_id', 'itemid', 'movie_id', 'movieid', 'product_id', 'productid', 'asin', 'iid'],
  ts: ['ts', 'timestamp', 'time', 'unix_time', 'unixtime', 'datetime', 'date'],
};
export function genericFormat(firstLine) {
  const sep = firstLine.includes('\t') ? '\t' : firstLine.includes(';') && !firstLine.includes(',') ? ';' : ',';
  const head = firstLine.split(sep).map(s => s.trim().replace(/^"|"$/g, '').toLowerCase());
  const find = k => head.findIndex(h => NAMES[k].includes(h));
  const cols = [find('user'), find('item'), find('ts')];
  if (cols.some(c => c < 0)) return null;
  return { label: `CSV with columns ${cols.map(c => head[c]).join(', ')}`, sep, header: true, cols };
}

// Timestamps: numbers are taken as they are (unix seconds). ISO dates ("2020-01-31" or "2020-01-31 10:00:00", no
// zone) are read as UTC and converted to unix seconds, the same as reclab.py; anything else is skipped.
const ISO = /^(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?))?(Z|[+-]\d{2}:?\d{2})?$/;
function toTs(s) {
  if (s === undefined || s === '') return NaN;
  const x = Number(s);
  if (Number.isFinite(x)) return x;
  const m = ISO.exec(s);
  if (!m) return NaN;
  const d = Date.parse(`${m[1]}T${m[2] || '00:00:00'}${m[3] || 'Z'}`);
  return Number.isFinite(d) ? Math.floor(d / 1000) : NaN;
}

/** Parse interaction rows. Returns codes for users/items (first-seen order) plus their original ids. */
export function parseInteractions(text, fmt) {
  const lines = text.split(/\r?\n/);
  const uMap = new Map(), iMap = new Map(), uIds = [], iIds = [];
  const U = new Int32Array(lines.length), I = new Int32Array(lines.length), T = new Float64Array(lines.length);
  let n = 0, bad = 0;
  const [cu, ci, ct] = fmt.cols;
  for (let k = fmt.header ? 1 : 0; k < lines.length; k++) {
    const line = lines[k];
    if (!line) continue;
    const f = line.split(fmt.sep);
    const us = f[cu]?.trim().replace(/^"|"$/g, ''), is = f[ci]?.trim().replace(/^"|"$/g, ''), t = toTs(f[ct]?.trim().replace(/^"|"$/g, ''));
    if (!us || !is || !Number.isFinite(t)) { bad++; continue; }
    let u = uMap.get(us); if (u === undefined) { u = uIds.length; uMap.set(us, u); uIds.push(us); }
    let i = iMap.get(is); if (i === undefined) { i = iIds.length; iMap.set(is, i); iIds.push(is); }
    U[n] = u; I[n] = i; T[n] = t; n++;
  }
  return { u: U.subarray(0, n), i: I.subarray(0, n), t: T.subarray(0, n), userIds: uIds, itemIds: iIds, skipped: bad };
}

// ------------------------------------------------------------------------------------------------ helpers
export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** pandas.Series.quantile(q), default linear interpolation. `sorted` ascending. */
export function quantile(sorted, q) {
  const pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.min(lo + 1, sorted.length - 1);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

// original ids in ascending order: numerically when every id is numeric (as pandas sorts integer ids), else as text
function idOrder(ids) {
  const numeric = ids.every(s => s !== '' && Number.isFinite(Number(s)));
  const ix = ids.map((_, k) => k);
  if (numeric) ix.sort((a, b) => Number(ids[a]) - Number(ids[b]));
  else ix.sort((a, b) => (ids[a] < ids[b] ? -1 : ids[a] > ids[b] ? 1 : 0));
  return ix;
}

// min / max without spreading (large arrays overflow the call stack)
export function minOf(a) { let m = Infinity; for (const x of a) if (x < m) m = x; return m; }
export function maxOf(a) { let m = -Infinity; for (const x of a) if (x > m) m = x; return m; }

function gini(x) {
  const s = Float64Array.from(x).sort(), n = s.length;
  let num = 0, den = 0;
  for (let j = 0; j < n; j++) { num += (2 * (j + 1) - n - 1) * s[j]; den += s[j]; }
  return den ? num / (n * den) : 0;
}

// ------------------------------------------------------------------------------------------------ preprocessing
/**
 * Apply a protocol to parsed rows. opts: { protocol: 'time'|'random'|'loo', k: 10, q: [0.8, 0.9], seed: 2020 }.
 * Returns a dataset: { protocol, nUsers, nItems, userIds, itemIds, train, valid, test, stats } where each split is
 * { u: Int32Array, i: Int32Array, t: Float64Array } in internal ids.
 */
export function preprocess(raw, opts = {}) {
  const { protocol = 'time', k = 10, q = [0.8, 0.9], seed = 2020, name = 'custom' } = opts;
  const n0 = raw.u.length, nUc = raw.userIds.length, nIc = raw.itemIds.length;
  // 1. chronological order (stable on file order), keep the first occurrence of each (user, item)
  const order = Array.from({ length: n0 }, (_, j) => j).sort((a, b) => raw.t[a] - raw.t[b] || a - b);
  const seen = new Set(), keep = [];
  for (const j of order) {
    const key = raw.u[j] * nIc + raw.i[j];
    if (!seen.has(key)) { seen.add(key); keep.push(j); }
  }
  // 2. k-core: repeat until every remaining user and item has >= k interactions
  let rows = keep;
  for (;;) {
    const cu = new Int32Array(nUc), ci = new Int32Array(nIc);
    for (const j of rows) { cu[raw.u[j]]++; ci[raw.i[j]]++; }
    const next = rows.filter(j => cu[raw.u[j]] >= k && ci[raw.i[j]] >= k);
    if (next.length === rows.length) break;
    rows = next;
  }
  // 3. split
  let tr, va, te, t1, t2;
  if (protocol === 'time') {
    const ts = Float64Array.from(rows, j => raw.t[j]).sort();
    t1 = quantile(ts, q[0]); t2 = quantile(ts, q[1]);
    tr = rows.filter(j => raw.t[j] <= t1); va = rows.filter(j => raw.t[j] > t1 && raw.t[j] <= t2); te = rows.filter(j => raw.t[j] > t2);
  } else if (protocol === 'random') {
    const r = rows.slice(), rnd = mulberry32(seed);
    for (let a = r.length - 1; a > 0; a--) { const b = Math.floor(rnd() * (a + 1)); [r[a], r[b]] = [r[b], r[a]]; }
    const c1 = Math.floor(0.8 * r.length), c2 = Math.floor(0.9 * r.length);
    tr = r.slice(0, c1); va = r.slice(c1, c2); te = r.slice(c2);
    t1 = maxOf(tr.map(j => raw.t[j])); t2 = maxOf(va.map(j => raw.t[j]));
  } else if (protocol === 'loo') {
    // per user, in time order (ties: file order): last interaction -> test, the one before -> valid, the rest -> train
    const last = new Int32Array(nUc).fill(-1), prev = new Int32Array(nUc).fill(-1);
    for (const j of rows) { prev[raw.u[j]] = last[raw.u[j]]; last[raw.u[j]] = j; }
    const role = new Map();
    for (let u = 0; u < nUc; u++) { if (prev[u] >= 0) role.set(prev[u], 1); if (last[u] >= 0) role.set(last[u], 2); }
    tr = rows.filter(j => !role.has(j)); va = rows.filter(j => role.get(j) === 1); te = rows.filter(j => role.get(j) === 2);
    t1 = maxOf(tr.map(j => raw.t[j])); t2 = maxOf(va.map(j => raw.t[j]));
  } else throw new Error(`unknown protocol ${protocol}`);
  // 4. ids from train, ascending original id
  const inU = new Uint8Array(nUc), inI = new Uint8Array(nIc);
  for (const j of tr) { inU[raw.u[j]] = 1; inI[raw.i[j]] = 1; }
  const uCodes = idOrder(raw.userIds).filter(c => inU[c]), iCodes = idOrder(raw.itemIds).filter(c => inI[c]);
  const uMap = new Int32Array(nUc).fill(-1), iMap = new Int32Array(nIc).fill(-1);
  uCodes.forEach((c, x) => { uMap[c] = x; }); iCodes.forEach((c, x) => { iMap[c] = x; });
  const mk = js => {
    const ok = js.filter(j => uMap[raw.u[j]] >= 0 && iMap[raw.i[j]] >= 0);
    return { u: Int32Array.from(ok, j => uMap[raw.u[j]]), i: Int32Array.from(ok, j => iMap[raw.i[j]]), t: Float64Array.from(ok, j => raw.t[j]) };
  };
  const ds = {
    name, protocol, nUsers: uCodes.length, nItems: iCodes.length,
    userIds: uCodes.map(c => raw.userIds[c]), itemIds: iCodes.map(c => raw.itemIds[c]),
    train: mk(tr), valid: mk(va), test: mk(te),
  };
  ds.stats = splitStats(ds, { raw_interactions: n0, after_kcore: rows.length, k_core: k, cut_train: t1, cut_valid: t2,
    time_start: minOf(rows.map(j => raw.t[j])), time_end: maxOf(rows.map(j => raw.t[j])) });
  return ds;
}

/** A dataset that is already split (e.g. the course project's data/<name>/{train,valid,test}.csv). */
export function fromPreSplit(parts, name = 'presplit') {
  const conv = p => ({ u: Int32Array.from(p.u, x => Number(p.userIds[x])), i: Int32Array.from(p.i, x => Number(p.itemIds[x])), t: Float64Array.from(p.t) });
  const train = conv(parts.train), valid = conv(parts.valid), test = conv(parts.test);
  let nU = 0, nI = 0;
  for (const s of [train, valid, test]) for (let j = 0; j < s.u.length; j++) { if (s.u[j] >= nU) nU = s.u[j] + 1; if (s.i[j] >= nI) nI = s.i[j] + 1; }
  const ds = { name, protocol: 'presplit', nUsers: nU, nItems: nI,
    userIds: Array.from({ length: nU }, (_, x) => String(x)), itemIds: Array.from({ length: nI }, (_, x) => String(x)), train, valid, test };
  const all = [train.t, valid.t, test.t].flatMap(a => [minOf(a), maxOf(a)]);
  ds.stats = splitStats(ds, { cut_train: maxOf(train.t), cut_valid: maxOf(valid.t), time_start: minOf(all), time_end: maxOf(all) });
  return ds;
}

const day = s => new Date(s * 1000).toISOString().slice(0, 10);

function splitStats(ds, extra) {
  const pop = new Float64Array(ds.nItems);
  for (const i of ds.train.i) pop[i]++;
  const sorted = Float64Array.from(pop).sort().reverse(), headN = Math.ceil(0.2 * ds.nItems);
  let headSum = 0, tot = 0;
  sorted.forEach((c, x) => { tot += c; if (x < headN) headSum += c; });
  const users = s => new Set(s.u).size;
  return {
    ...('raw_interactions' in extra ? { raw_interactions: extra.raw_interactions, after_kcore: extra.after_kcore, k_core: extra.k_core } : {}),
    users: ds.nUsers, items: ds.nItems, train: ds.train.u.length, valid: ds.valid.u.length, test: ds.test.u.length,
    valid_users: users(ds.valid), test_users: users(ds.test),
    density: ds.train.u.length / (ds.nUsers * ds.nItems),
    time_start: day(extra.time_start), cut_train: day(extra.cut_train), cut_valid: day(extra.cut_valid), time_end: day(extra.time_end),
    item_pop_gini: gini(pop), head20_share_of_train: headSum / tot,
  };
}

// ------------------------------------------------------------------------------------------------ checksum
/** SHA-256 over the canonical split text: per split a header line, then "user,item,ts" rows (original ids) sorted
 * by internal (user, item). Same definition in reclab.py, so a researcher can confirm they use the same split. */
export function canonicalText(ds) {
  const parts = [];
  for (const name of ['train', 'valid', 'test']) {
    const s = ds[name], ix = Array.from(s.u, (_, j) => j).sort((a, b) => s.u[a] - s.u[b] || s.i[a] - s.i[b]);
    parts.push(`#${name}\n`);
    for (const j of ix) parts.push(`${ds.userIds[s.u[j]]},${ds.itemIds[s.i[j]]},${s.t[j]}\n`);
  }
  return parts.join('');
}
export async function checksum(ds) {
  const buf = await globalThis.crypto.subtle.digest('SHA-256', new TextEncoder().encode(canonicalText(ds)));
  return Array.from(new Uint8Array(buf), b => b.toString(16).padStart(2, '0')).join('');
}

// ------------------------------------------------------------------------------------------------ profile
function avgRanks(x) {
  const ix = Array.from(x, (_, j) => j).sort((a, b) => x[a] - x[b]), r = new Float64Array(x.length);
  for (let a = 0; a < ix.length;) {
    let b = a; while (b + 1 < ix.length && x[ix[b + 1]] === x[ix[a]]) b++;
    for (let c = a; c <= b; c++) r[ix[c]] = (a + b) / 2 + 1;
    a = b + 1;
  }
  return r;
}
export function spearman(x, y) {
  const rx = avgRanks(x), ry = avgRanks(y), n = x.length;
  let mx = 0, my = 0; for (let j = 0; j < n; j++) { mx += rx[j]; my += ry[j]; } mx /= n; my /= n;
  let sxy = 0, sxx = 0, syy = 0;
  for (let j = 0; j < n; j++) { const a = rx[j] - mx, b = ry[j] - my; sxy += a * b; sxx += a * a; syy += b * b; }
  return sxy / Math.sqrt(sxx * syy);
}

/** Descriptive profile: sizes, long-tail curve, and how item popularity moves over time (the drift analysis of the
 * course project, src/h1_drift.py: equal-count windows over train, then valid and test; head = top 20% of items). */
export function profile(ds, nw = 10) {
  const ni = ds.nItems, tr = ds.train;
  const pop = new Float64Array(ni); for (const i of tr.i) pop[i]++;
  const curve = Float64Array.from(pop).sort().reverse();
  const first = new Float64Array(ni).fill(Infinity);
  for (let j = 0; j < tr.u.length; j++) if (tr.t[j] < first[tr.i[j]]) first[tr.i[j]] = tr.t[j];
  const ts = Float64Array.from(tr.t).sort(), edges = Array.from({ length: nw + 1 }, (_, k) => quantile(ts, k / nw));
  const wins = [];
  for (let k = 0; k < nw; k++) {
    const idx = [];
    for (let j = 0; j < tr.u.length; j++) { const t = tr.t[j]; if (t >= edges[k] && (k < nw - 1 ? t < edges[k + 1] : t <= edges[k + 1])) idx.push(tr.i[j]); }
    wins.push({ label: `T${k + 1}`, items: idx, ts: [edges[k], edges[k + 1]] });
  }
  for (const name of ['valid', 'test']) wins.push({ label: name, items: Array.from(ds[name].i), ts: [minOf(ds[name].t), maxOf(ds[name].t)] });
  const nh = Math.ceil(0.2 * ni), rows = [];
  let h0 = null;
  for (const w of wins) {
    const pw = new Float64Array(ni); for (const i of w.items) pw[i]++;
    const elig = [], a = [], b = [];
    for (let i = 0; i < ni; i++) if (first[i] <= w.ts[1]) { elig.push(i); a.push(pw[i]); b.push(pop[i]); }
    const head = new Set(Array.from(pw, (_, i) => i).sort((x, y) => pw[y] - pw[x] || x - y).slice(0, nh));
    if (!h0) h0 = head;
    let inter = 0; for (const i of head) if (h0.has(i)) inter++;
    rows.push({ window: w.label, start: day(w.ts[0]), end: day(w.ts[1]), interactions: w.items.length,
      head20_jaccard_vs_T1: inter / (2 * nh - inter), spearman_vs_trainpop: spearman(a, b) });
  }
  return { stats: ds.stats, popCurve: curve, drift: rows };
}
