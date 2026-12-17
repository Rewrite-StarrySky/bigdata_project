// RecLab web worker: holds the loaded dataset, runs built-in algorithms and scores uploaded lists, all locally.
import { parseInteractions, FORMATS, guessFormat, genericFormat, preprocess, fromPreSplit, checksum, profile } from './data.js';
import { context, analyze, readSubmission, timeSteps, userGroups, fingerprint, truthTailShare } from './core.js';
import { ALGOS, run, runAsync } from './algos.js';
import { makePool } from './pool.js';

// iALS trains on a pool of workers when the browser allows nested workers (identical model, less waiting);
// undefined = not tried yet, null = unavailable, and then everything runs here as before
let pool;
function getPool() {
  if (pool === undefined) {
    const n = Math.min(8, (self.navigator?.hardwareConcurrency || 2) - 1);
    try { pool = typeof Worker === 'function' && n >= 2 ? makePool(n) : null; } catch { pool = null; }
  }
  return pool;
}
async function runBest(spec, prog) {
  const P = getPool();
  try { return await runAsync(ctx, spec, 50, prog, P); } catch (e) {
    if (!P || !String(e.message).startsWith('pool: ')) throw e;
    P.close(); pool = null;                  // the pool failed (not the algorithm): fall back to running here
    return run(ctx, spec, 50, prog);
  }
}

let ds = null, ctx = null, steps = null, names = null;
const lists = new Map();          // run id -> { lists, L }

const post = (id, msg) => self.postMessage({ id, ...msg });
const progress = id => (phase, f) => post(id, { progress: { phase, f } });

// item titles: MovieLens movies.dat / u.item (raw ids), or a CSV whose name ends in titles.csv with columns item,title
// (ids as in the loaded files; this is how pre-split files with re-numbered ids get their titles back)
const TITLES = /(^|\/)[^/]*titles\.csv$/i;
function itemNames(files) {
  const t = files.find(x => TITLES.test(x.name));
  if (t) {
    const m = new Map();
    for (const line of t.text.replace(/^\uFEFF/, '').split(/\r?\n/).slice(1)) {
      const c = line.indexOf(','); if (c < 1) continue;
      let v = line.slice(c + 1).trim();
      if (v.length > 1 && v[0] === '"' && v.endsWith('"')) v = v.slice(1, -1).replace(/""/g, '"');
      m.set(line.slice(0, c).trim().replace(/^"|"$/g, ''), v);
    }
    return m.size ? m : null;
  }
  const f = files.find(x => /(^|\/)movies\.dat$/i.test(x.name) || /(^|\/)u\.item$/i.test(x.name));
  if (!f) return null;
  const m = new Map(), sep = /movies\.dat$/i.test(f.name) ? '::' : '|';
  for (const line of f.text.split(/\r?\n/)) { const p = line.split(sep); if (p.length > 1) m.set(p[0], p[1]); }
  return m;
}

function load({ files, protocol, format }) {
  const by = n => files.find(f => new RegExp(`(^|/)${n}\\.csv$`, 'i').test(f.name));
  let source;
  if (by('train') && by('valid') && by('test')) {
    const read = f => parseInteractions(f.text, FORMATS.presplit);
    ds = fromPreSplit({ train: read(by('train')), valid: read(by('valid')), test: read(by('test')) }, 'presplit');
    source = 'pre-split files (train/valid/test.csv)';
  } else {
    const f = files.find(x => /ratings\.dat$|u\.data$|ratings\.csv$/i.test(x.name)) || files.find(x => /\.(csv|tsv|txt|dat|data)$/i.test(x.name) && !TITLES.test(x.name));
    if (!f) throw new Error('no interaction file found (expected ratings.dat, u.data, ratings.csv or a CSV with user, item, timestamp columns)');
    const first = f.text.slice(0, f.text.indexOf('\n'));
    const key = format && format !== 'auto' ? format : guessFormat(f.name, first);
    const fmt = key ? FORMATS[key] : genericFormat(first);
    if (!fmt) throw new Error(`cannot recognise the columns of ${f.name}; the header needs user, item and timestamp columns`);
    const raw = parseInteractions(f.text, fmt);
    ds = preprocess(raw, { protocol, name: f.name });
    source = `${f.name} · ${fmt.label}${raw.skipped ? ` · ${raw.skipped} unreadable lines skipped` : ''}`;
  }
  names = itemNames(files);
  ctx = context(ds, 'test'); steps = timeSteps(ctx, 12); lists.clear();
  const pr = profile(ds), g = userGroups(ctx), curve = pr.popCurve, pts = [];
  for (let k = 0; k < 200; k++) { const j = Math.min(curve.length - 1, Math.round(k * (curve.length - 1) / 199)); pts.push([j, curve[j]]); }
  return { source, protocol: ds.protocol, stats: ds.stats, evalUsers: ctx.users.length, hasNames: !!names,
    fingerprint: fingerprint(ds.stats, ctx), truthTailShare: truthTailShare(ctx), userIds: Array.from(ctx.users, u => ds.userIds[u]),
    profile: { drift: pr.drift, popCurve: pts, longTailItems: ctx.longTail.reduce((a, b) => a + b, 0) },
    groups: { activity: Array.from(g.activity), profile: Array.from(g.profile), labels: g.labels, cuts: g.cuts },
    steps: steps.map(s => ({ start: new Date(s.start * 1000).toISOString().slice(0, 10), end: new Date(s.end * 1000).toISOString().slice(0, 10), users: s.rows.length })) };
}

function bundle(runId, l, L, extra) {
  lists.set(runId, { lists: l, L });
  const a = analyze(ctx, l, L, steps);
  return { ...extra, agg: a.agg, perUser: a.perUser, temporal: a.temporal, exposure: a.exposure, L };
}

function inspect({ runIds, row, K = 20 }) {
  const u = ctx.users[row], truth = new Set(ctx.truth.row(u)), seen = ctx.seen.row(u);
  const item = i => ({ id: ds.itemIds[i], name: names?.get(ds.itemIds[i]) || null, pop: ctx.pop[i], tail: !!ctx.longTail[i], hit: truth.has(i) });
  const recent = Array.from(seen).map(i => i);
  return {
    user: ds.userIds[u], row, nTrain: seen.length, nTest: truth.size,
    tailShare: seen.reduce((a, i) => a + ctx.longTail[i], 0) / seen.length,
    truth: Array.from(truth).slice(0, 40).map(item),
    profile: recent.slice(0, 40).map(item),
    lists: Object.fromEntries(runIds.filter(id => lists.has(id)).map(id => { const { lists: l, L } = lists.get(id); return [id, Array.from(l.subarray(row * L, row * L + K)).filter(i => i >= 0).map(item)]; })),
  };
}

self.onmessage = async ({ data: m }) => {
  try {
    if (m.type === 'load') { const r = load(m); post(m.id, { ok: { ...r, checksum: await checksum(ds) } }); }
    else if (m.type === 'run') {
      const r = await runBest(m.spec, progress(m.id));
      post(m.id, { ok: bundle(m.runId, r.lists, r.L, { fitSec: r.fitMs / 1000, msPerUser: r.msPerUser }) });
    } else if (m.type === 'submit') {
      const s = readSubmission(m.text, ctx);
      if (s.errors.length) post(m.id, { ok: { errors: s.errors, warnings: s.warnings } });
      else post(m.id, { ok: bundle(m.runId, s.lists, s.L, { warnings: s.warnings }) });
    } else if (m.type === 'inspect') post(m.id, { ok: inspect(m) });
    else if (m.type === 'algos') post(m.id, { ok: Object.fromEntries(Object.entries(ALGOS).map(([k, A]) => [k, { name: A.name, params: A.params, maxItems: A.maxItems || null }])) });
  } catch (e) { post(m.id, { err: String(e.message || e) }); }
};
