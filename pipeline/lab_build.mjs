// RecLab offline build (Node). Uses exactly the modules the web page uses (docs/lab/*.js).
//
//   node pipeline/lab_build.mjs --check              engine gate: evaluate the course project's lists (written by
//                                                    pipeline/group_lists.py) and compare with the Python metrics
//   node pipeline/lab_build.mjs --refs <track ...>   tune the built-in baselines on valid, refit on train+valid,
//                                                    evaluate on test, write docs/data/tracks/<track>/
//   node pipeline/lab_build.mjs --repro              reproduction gate: protocol A on the official ML-1M file must
//                                                    give exactly the project's split
//
// Data (never committed): --handoff <demo_handoff dir> for the project's splits, --datasets <dir> for official raw
// files (ml-1m/ratings.dat, ml-100k/u.data).
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { parseInteractions, FORMATS, fromPreSplit, preprocess, checksum, profile } from '../docs/lab/data.js';
import { context, evaluate, caseStudyMetrics, readSubmission, KS, timeSteps, userGroups, analyze, fingerprint, truthTailShare } from '../docs/lab/core.js';
import { ALGOS, RERANKERS, run } from '../docs/lab/algos.js';

const SELF = fileURLToPath(import.meta.url);
const REPO = path.resolve(path.dirname(SELF), '..');
const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const HANDOFF = (isMainThread ? arg('--handoff') : workerData.handoff) || path.resolve(REPO, '..', 'demo_handoff', 'demo_handoff');
const DATASETS = (isMainThread ? arg('--datasets') : workerData.datasets) || path.resolve(REPO, '..', 'datasets');
const OUT = path.join(REPO, 'docs', 'data', 'tracks');
const GROUP = path.join(REPO, 'pipeline', 'cache', 'group_lists');
const L = 50;

// ------------------------------------------------------------------------------------------------ tracks
// 'presplit' tracks read the project's split files (identical to protocol A on the raw file, which --repro verifies
// once the official file is available).
export const TRACKS = {
  'ml-1m.A': { dataset: 'MovieLens-1M', protocol: 'time', source: 'presplit:ml1m', raw: ['ml-1m', 'ratings.dat', 'ml-1m'],
    url: 'https://grouplens.org/datasets/movielens/1m/', license: 'GroupLens licence: download from GroupLens; redistribution not permitted' },
  'douban.A': { dataset: 'Douban (course project data)', protocol: 'time', source: 'presplit:douban', internal: true,
    license: 'Source and licence to be confirmed by the project group; internal track' },
  'ml-1m.B': { dataset: 'MovieLens-1M', protocol: 'random', source: 'raw', caseKey: 'ml1mB', raw: ['ml-1m', 'ratings.dat', 'ml-1m'], url: 'https://grouplens.org/datasets/movielens/1m/',
    license: 'GroupLens licence: download from GroupLens; redistribution not permitted' },
  'ml-100k.A': { dataset: 'MovieLens-100K', protocol: 'time', source: 'raw', raw: ['ml-100k', 'u.data', 'ml-100k'], url: 'https://grouplens.org/datasets/movielens/100k/',
    license: 'GroupLens licence: download from GroupLens; redistribution not permitted' },
  'ml-100k.B': { dataset: 'MovieLens-100K', protocol: 'random', source: 'raw', raw: ['ml-100k', 'u.data', 'ml-100k'], url: 'https://grouplens.org/datasets/movielens/100k/',
    license: 'GroupLens licence: download from GroupLens; redistribution not permitted' },
  'ml-1m.C': { dataset: 'MovieLens-1M', protocol: 'loo', source: 'raw', caseKey: 'ml1mC', raw: ['ml-1m', 'ratings.dat', 'ml-1m'], url: 'https://grouplens.org/datasets/movielens/1m/',
    license: 'GroupLens licence: download from GroupLens; redistribution not permitted' },
  'ml-100k.C': { dataset: 'MovieLens-100K', protocol: 'loo', source: 'raw', raw: ['ml-100k', 'u.data', 'ml-100k'], url: 'https://grouplens.org/datasets/movielens/100k/',
    license: 'GroupLens licence: download from GroupLens; redistribution not permitted' },
};

export function loadPreSplit(name) {
  const read = f => parseInteractions(fs.readFileSync(path.join(HANDOFF, 'data', name, f + '.csv'), 'utf8'), FORMATS.presplit);
  return fromPreSplit({ train: read('train'), valid: read('valid'), test: read('test') }, name);
}
function loadRaw(dir, file, fmt) {
  return parseInteractions(fs.readFileSync(path.join(DATASETS, dir, file), 'latin1'), FORMATS[fmt]);
}
export function loadTrack(id) {
  const T = TRACKS[id];
  if (T.source.startsWith('presplit:')) return loadPreSplit(T.source.split(':')[1]);
  const [dir, file, fmt] = T.raw;
  return preprocess(loadRaw(dir, file, fmt), { protocol: T.protocol, name: id });
}

// ------------------------------------------------------------------------------------------------ worker
const cache = new Map();
function ctxFor(track, stage) {
  const key = track + '|' + stage;
  if (!cache.has(key)) { if (!cache.has(track)) cache.set(track, loadTrack(track)); cache.set(key, context(cache.get(track), stage)); }
  return cache.get(key);
}
function job({ track, stage, spec }) {
  const ctx = ctxFor(track, stage), r = run(ctx, spec, L), ev = evaluate(ctx, r.lists, L);
  const res = { fitMs: r.fitMs, msPerUser: r.msPerUser, agg: ev.agg };
  if (stage === 'test') res.lists = r.lists;
  return res;
}
if (!isMainThread) parentPort.on('message', m => { try { parentPort.postMessage({ id: m.id, ok: job(m) }); } catch (e) { parentPort.postMessage({ id: m.id, err: String(e.stack || e) }); } });

function pool(n) {
  const ws = Array.from({ length: n }, () => new Worker(SELF, { workerData: { handoff: HANDOFF, datasets: DATASETS }, resourceLimits: { maxOldGenerationSizeMb: 4096 } }));
  const idle = [...ws], queue = [], pending = new Map(); let next = 0;
  const pump = () => { while (idle.length && queue.length) { const w = idle.pop(), q = queue.shift(); pending.set(q.msg.id, { ...q, w }); w.postMessage(q.msg); } };
  ws.forEach(w => w.on('message', m => { const p = pending.get(m.id); pending.delete(m.id); idle.push(p.w); m.err ? p.reject(new Error(m.err)) : p.resolve(m.ok); pump(); }));
  return { run: msg => new Promise((resolve, reject) => { queue.push({ msg: { ...msg, id: next++ }, resolve, reject }); pump(); }), close: () => ws.forEach(w => w.terminate()) };
}

// ------------------------------------------------------------------------------------------------ reference build
const grid = params => params.reduce((acc, p) => acc.flatMap(a => p.grid.map(v => ({ ...a, [p.key]: v }))), [{}]);
const SEL = 'NDCG@20';                                         // model selection metric on valid

async function refs(tracks) {
  const P = pool(Math.max(1, Math.min(os.cpus().length - 4, 12)));
  try {
    for (const track of tracks) {
      const t0 = Date.now(), ds = loadTrack(track), T = TRACKS[track];
      console.log(`== ${track}: ${ds.nUsers} users, ${ds.nItems} items`);
      // 1. tune every base algorithm on valid (fit on train), all grid points in parallel
      const bases = Object.entries(ALGOS).filter(([, A]) => !(A.maxItems && ds.nItems > A.maxItems));
      const tuned = {};
      await Promise.all(bases.map(async ([id, A]) => {
        const pts = grid(A.params);
        const res = await Promise.all(pts.map(params => P.run({ track, stage: 'valid', spec: { algo: id, params } }).then(r => ({ params, valid: r.agg[SEL], fitMs: r.fitMs }))));
        res.sort((a, b) => b.valid - a.valid);
        tuned[id] = { best: res[0].params, grid: res };
        console.log(`  tuned ${id}: ${JSON.stringify(res[0].params)} valid ${SEL} ${res[0].valid.toFixed(4)} (${pts.length} points)`);
      }));
      // 2. final runs on test (fit on train+valid). Re-rankers go on top of the best personalised base on valid.
      const personal = bases.filter(([id]) => ['itemknn', 'ials', 'ease'].includes(id)).map(([id]) => id).sort((a, b) => tuned[b].grid[0].valid - tuned[a].grid[0].valid)[0];
      const specs = bases.map(([id]) => ({ id, spec: { algo: id, params: tuned[id].best } }));
      for (const rid of Object.keys(RERANKERS)) for (const lam of RERANKERS[rid].params.find(p => p.key === 'lambda').grid)
        specs.push({ id: `${personal}+${rid}@${lam}`, spec: { algo: personal, params: tuned[personal].best, rerank: { id: rid, params: { lambda: lam } } } });
      const finals = await Promise.all(specs.map(s => P.run({ track, stage: 'test', spec: s.spec }).then(r => ({ ...s, ...r }))));
      // 3. the project's own lists, as case-study entries (presplit tracks: pipeline/group_lists.py; ML-1M B/C: models
      //    retrained on that split with the group's code, pipeline/protocol_lists.py)
      const ctx = context(ds, 'test');
      const extra = [];
      const key = T.caseKey || (T.source.startsWith('presplit:') && T.source.split(':')[1]);
      if (key && fs.existsSync(GROUP)) {
        for (const f of fs.readdirSync(GROUP).filter(f => f.startsWith(key + '_') && f.endsWith('.csv'))) {
          const sub = readSubmission(fs.readFileSync(path.join(GROUP, f), 'utf8'), ctx);
          if (sub.errors.length) throw new Error(f + ': ' + sub.errors[0]);
          extra.push({ id: 'case:' + f.slice(key.length + 1, -4), lists: sub.lists, L: sub.L });
        }
      }
      writeTrack(track, ds, ctx, tuned, finals, extra, personal);
      console.log(`  done in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
    }
  } finally { P.close(); }
}

const CASE_NAMES = { ddc: 'DDC (KDD 2026)', trp: 'TRP (ours)', 'ctrp0.25': 'C-TRP ρ=0.25 (ours)', 'ctrp0.5': 'C-TRP ρ=0.5 (ours)', 'ctrp1.0': 'C-TRP ρ=1.0 (ours)' };
function caseName(id) { const [bb, m] = id.slice(5).split('_'); const B = bb === 'mf' ? 'MF' : 'LightGCN'; return m === 'mf' ? `${B} (project)` : `${CASE_NAMES[m]} on ${B}`; }

function writeTrack(track, ds, ctx, tuned, finals, extra, personal) {
  const T = TRACKS[track], dir = path.join(OUT, track); fs.mkdirSync(dir, { recursive: true });
  const steps = timeSteps(ctx, 12), groups = userGroups(ctx), prof = profile(ds);
  const per = [], runs = [];
  const add = (meta, lists, Lr) => {
    const a = analyze(ctx, lists, Lr, steps), off = {};
    // published per-user arrays: every metric at K=20, accuracy also at K=10 and 50 (keeps the files small)
    for (const [k, arr] of Object.entries(a.perUser)) if (k.endsWith('@20') || /^(NDCG|Recall)@/.test(k)) { off[k] = per.length; per.push(arr); }
    runs.push({ ...meta, agg: a.agg, perUser: off, temporal: a.temporal, exposure: a.exposure });
  };
  for (const f of finals) {
    const [base, rr] = f.id.split('+'), A = ALGOS[base];
    add({ id: f.id, name: rr ? `${A.name} + ${RERANKERS[rr.split('@')[0]].name} λ=${rr.split('@')[1]}` : A.name, kind: rr ? 'rerank' : 'base',
      algo: base, rerank: rr ? { id: rr.split('@')[0], lambda: Number(rr.split('@')[1]) } : null,
      params: f.spec.params, tuning: rr ? null : tuned[base].grid.map(g => ({ params: g.params, valid: g.valid })),
      fitSec: f.fitMs / 1000, msPerUser: f.msPerUser, source: 'RecLab built-in, tuned on valid by ' + SEL }, f.lists, L);
  }
  const key = T.source.startsWith('presplit:') && T.source.split(':')[1], head = key && projectHead(ctx, key);
  for (const e of extra) add({ id: e.id, name: caseName(e.id), kind: 'case', source: T.caseKey ? 'Course project models retrained on this split with the group\'s code and settings (pipeline/protocol_lists.py, seed 0); not tuned by RecLab' : 'Course project lists (pipeline/group_lists.py, seed 0); not tuned by RecLab',
    caseStudy: caseStudyMetrics(ctx, e.lists, e.L, 20, head) }, e.lists, e.L);
  // per-user arrays: Float32, users in ctx.users order (ascending internal id = ascending original id)
  const buf = new Float32Array(per.length * ctx.users.length);
  per.forEach((a, k) => buf.set(a, k * ctx.users.length));
  fs.writeFileSync(path.join(dir, 'peruser.f32'), Buffer.from(buf.buffer));
  const curve = prof.popCurve, pts = [];
  for (let k = 0; k < 200; k++) { const j = Math.min(curve.length - 1, Math.round(k * (curve.length - 1) / 199)); pts.push([j, curve[j]]); }
  const meta = {
    id: track, dataset: T.dataset, protocol: T.protocol, internal: !!T.internal, url: T.url || null, license: T.license || null,
    built: new Date().toISOString().slice(0, 10), selection: `${SEL} on valid (fit on train), final fit on train+valid`,
    stats: ds.stats, evalUsers: ctx.users.length, Ks: KS, L, fingerprint: fingerprint(ds.stats, ctx), truthTailShare: truthTailShare(ctx),
    checksum: T.checksum || null,
    profile: { drift: prof.drift, popCurve: pts, longTailItems: ctx.longTail.reduce((a, b) => a + b, 0) },
    groups: { activity: Array.from(groups.activity), profile: Array.from(groups.profile), labels: groups.labels, cuts: groups.cuts },
    steps: steps.map(s => ({ start: new Date(s.start * 1000).toISOString().slice(0, 10), end: new Date(s.end * 1000).toISOString().slice(0, 10), users: s.rows.length })),
    personalBase: personal, runs,
  };
  fs.writeFileSync(path.join(dir, 'track.json'), JSON.stringify(meta, (k, v) => (typeof v === 'number' && !Number.isInteger(v) ? Number(v.toPrecision(7)) : v)));
  writeIndex();
}
function writeIndex() {
  const ids = fs.readdirSync(OUT).filter(d => fs.existsSync(path.join(OUT, d, 'track.json')));
  const list = ids.map(id => { const t = JSON.parse(fs.readFileSync(path.join(OUT, id, 'track.json'), 'utf8'));
    return { id, dataset: t.dataset, protocol: t.protocol, internal: t.internal, fingerprint: t.fingerprint, checksum: t.checksum, runs: t.runs.length, built: t.built }; });
  fs.writeFileSync(path.join(OUT, 'index.json'), JSON.stringify(list, null, 1));
}

// ------------------------------------------------------------------------------------------------ gates
// the project's tie order at the top-20% head boundary (see pipeline/common.py HEAD_TIES)
const HEAD_TIES = { ml1m: [1674, 2235, 3079], douban: [1097, 4358] };
function projectHead(ctx, name) {
  const pop = ctx.pop, ni = pop.length, nh = Math.ceil(0.2 * ni);
  const cut = Float64Array.from(pop).sort().reverse()[nh - 1], head = new Uint8Array(ni);
  for (let i = 0; i < ni; i++) if (pop[i] > cut) head[i] = 1;
  for (const i of HEAD_TIES[name]) head[i] = 1;
  let s = 0; for (const h of head) s += h;
  if (s !== nh) throw new Error('HEAD_TIES does not match the popularity counts');
  return head;
}

function check() {
  const expected = JSON.parse(fs.readFileSync(path.join(GROUP, 'expected.json'), 'utf8'));
  let worst = 0, fails = 0;
  for (const name of ['ml1m', 'douban']) {
    const t0 = Date.now(), ds = loadPreSplit(name), ctx = context(ds, 'test'), head = projectHead(ctx, name);
    console.log(`${name}: ${ds.nUsers} users, ${ds.nItems} items, ${ctx.users.length} test users (${Date.now() - t0} ms)`);
    for (const key of Object.keys(expected).filter(k => k.startsWith(name + '_'))) {
      const sub = readSubmission(fs.readFileSync(path.join(GROUP, key + '.csv'), 'utf8'), ctx);
      if (sub.errors.length) { console.log(key, 'SUBMISSION ERRORS', sub.errors); fails++; continue; }
      const ev = evaluate(ctx, sub.lists, sub.L), cs = caseStudyMetrics(ctx, sub.lists, sub.L, 20, head);
      const ours = { 'NDCG@20': ev.agg['NDCG@20'], 'Recall@20': ev.agg['Recall@20'], 'AvgPop@20': ev.agg['ARP@20'],
        'Coverage@20': ev.agg['Coverage@20'], 'TailRecall@20': cs['TailRecall@20'], 'HeadRatio@20': cs['HeadRatio@20'], 'HeadRatio_truth': cs.HeadRatio_truth };
      for (const [m, v] of Object.entries(ours)) {
        const ref = expected[key][m], tol = m === 'AvgPop@20' ? 1e-3 : 2e-6, d = Math.abs(v - ref);   // expected is rounded to 6 dp
        worst = Math.max(worst, m === 'AvgPop@20' ? d / ref : d);
        if (d > tol) { fails++; console.log(`FAIL ${key} ${m}: engine ${v} vs python ${ref}`); }
      }
    }
  }
  console.log(fails ? `GATE FAILED (${fails})` : `ENGINE GATE PASS (worst abs diff ${worst.toExponential(2)})`);
  process.exitCode = fails ? 1 : 0;
}

async function repro() {
  const ref = loadPreSplit('ml1m'), raw = loadRaw('ml-1m', 'ratings.dat', 'ml-1m');
  const ds = preprocess(raw, { protocol: 'time', name: 'ml-1m.A' });
  const want = JSON.parse(fs.readFileSync(path.join(HANDOFF, 'data', 'ml1m', 'stats.json'), 'utf8'));
  let fails = 0;
  for (const k of ['users', 'items', 'train', 'valid', 'test', 'after_kcore']) if (ds.stats[k] !== want[k]) { fails++; console.log(`FAIL ${k}: ${ds.stats[k]} vs ${want[k]}`); }
  for (const s of ['train', 'valid', 'test']) {           // row-by-row on internal ids
    const a = ds[s], b = ref[s], key = (x, j) => `${x.u[j]},${x.i[j]},${x.t[j]}`;
    const A = new Set(Array.from(a.u, (_, j) => key(a, j))); let miss = 0;
    for (let j = 0; j < b.u.length; j++) if (!A.has(key(b, j))) miss++;
    if (miss || a.u.length !== b.u.length) { fails++; console.log(`FAIL ${s}: ${miss} rows differ`); }
  }
  console.log('checksum', await checksum(ds));
  console.log(fails ? `REPRODUCTION GATE FAILED (${fails})` : 'REPRODUCTION GATE PASS: protocol A on ratings.dat = the project split');
  process.exitCode = fails ? 1 : 0;
}

if (isMainThread && process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  if (process.argv.includes('--check')) check();
  else if (process.argv.includes('--repro')) await repro();
  else if (process.argv.includes('--refs')) {
    const i = process.argv.indexOf('--refs'), list = process.argv.slice(i + 1).filter(a => !a.startsWith('--') && TRACKS[a]);
    await refs(list.length ? list : ['ml-1m.A', 'douban.A']);
  }
}
