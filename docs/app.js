// RecLab web app. Front: overview, benchmarks, reference leaderboard, metrics. Workspace: load data, run or submit,
// compare, report, inspect. All computation happens in this tab (docs/lab/*.js, shared with the Node build).
import { METRICS, KS } from './lab/core.js';
import { ALGOS, RERANKERS, defaults } from './lab/algos.js';
import { mean } from './lab/stats.js';
import { assess, compareMany, ci, pareto, fmtP, ALPHA } from './lab/report.js';
import { saveRun, deleteRun, allRuns, toJSON, fromJSON } from './lab/store.js';
import { unzip } from './lab/zip.js';

const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const fmt = (m, v) => (v == null || Number.isNaN(v) ? '?? : /^(ARP)/.test(m) ? v.toFixed(1) : /^(ACLT|Novelty)/.test(m) ? v.toFixed(3) : v.toFixed(4));
const pct = (x, d = 1) => `${x >= 0 ? '+' : ''}${(100 * x).toFixed(d)}%`;
const toast = msg => { const t = $('#toast'); t.textContent = msg; t.classList.add('on'); clearTimeout(toast.h); toast.h = setTimeout(() => t.classList.remove('on'), 3500); };
const PROTO = { time: 'A 繚 global time split 80/10/10', random: 'B 繚 random split 80/10/10 (seed 2020)', presplit: 'pre-split files' };
const COLS = {
  acc: ['NDCG', 'Recall', 'Precision', 'MRR', 'MAP', 'HR'],
  bias: ['NDCG', 'ARP', 'APLT', 'ACLT', 'Gini'],
  beyond: ['NDCG', 'Coverage', 'Novelty', 'Personalization', 'Gini'],
  all: ['NDCG', 'Recall', 'Precision', 'MRR', 'MAP', 'HR', 'ARP', 'APLT', 'ACLT', 'Gini', 'Coverage', 'Novelty', 'Personalization'],
};
const KIND = { base: 'baseline', rerank: 're-rank', case: 'course project', upload: 'submitted', local: 'built-in (yours)' };

const S = { index: [], trackId: null, track: null, tracks: new Map(), data: null, my: [], session: new Set(), mode: 'front', tab: 'overview',
  sort: { key: 'NDCG@20', dir: -1 }, evidence: null, split: 'chronological', inRow: 0, subText: null };

// ------------------------------------------------------------------------------------------------ worker
const W = new Worker('lab/worker.js', { type: 'module' });
let wid = 0; const wait = new Map();
W.onmessage = ({ data }) => { const p = wait.get(data.id); if (!p) return; if (data.progress) { p.prog?.(data.progress); return; } wait.delete(data.id); data.err ? p.rej(new Error(data.err)) : p.res(data.ok); };
const call = (msg, prog) => new Promise((res, rej) => { const id = ++wid; wait.set(id, { res, rej, prog }); W.postMessage({ ...msg, id }); });

// ------------------------------------------------------------------------------------------------ tracks
async function loadTrack(id) {
  if (S.tracks.has(id)) return S.tracks.get(id);
  const t = await (await fetch(`data/tracks/${id}/track.json`)).json();
  const buf = new Float32Array(await (await fetch(`data/tracks/${id}/peruser.f32`)).arrayBuffer()), n = t.evalUsers;
  for (const r of t.runs) r.perUser = Object.fromEntries(Object.entries(r.perUser).map(([k, o]) => [k, buf.subarray(o * n, (o + 1) * n)]));
  S.tracks.set(id, t);
  return t;
}
function customTrack() {
  const d = S.data;
  return { id: 'custom:' + d.fingerprint, dataset: 'Your loaded data', protocol: d.protocol, custom: true, stats: d.stats, evalUsers: d.evalUsers,
    groups: d.groups, steps: d.steps, truthTailShare: d.truthTailShare, profile: d.profile, runs: [], source: d.source };
}
const trackKey = () => S.track?.id;
const runsHere = (withCase = true) => [...(S.track?.runs || []).filter(r => withCase || r.kind !== 'case'), ...S.my.filter(r => r.track === trackKey())];
const findRun = id => runsHere().find(r => r.id === id);
async function setTrack(id) {
  S.trackId = id;
  S.track = id.startsWith('custom:') ? customTrack() : await loadTrack(id);
  $('#track').value = id;
  render();
}
function fillTrackSelect() {
  const opts = S.index.map(t => `<option value="${t.id}">${esc(t.dataset)} 繚 ${t.protocol === 'time' ? 'A' : 'B'}${t.internal ? ' (internal)' : ''}</option>`);
  if (S.data && !S.data.matched) opts.push(`<option value="custom:${S.data.fingerprint}">Your loaded data</option>`);
  $('#track').innerHTML = opts.join('');
  if (S.trackId) $('#track').value = S.trackId;
}

// ------------------------------------------------------------------------------------------------ charts (SVG)
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || mag * 10;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
const PALETTE = ['#ff8a3d', '#5b8cff', '#34c3d9', '#2fd07a', '#c97bff', '#e0b36a', '#ff6b8b', '#9aa6b8', '#7ee0b0', '#f2d35b'];
function chart({ series = [], points = [], xLabel = '', yLabel = '', xFmt = v => v, yFmt = v => v, xTicks = null, w = 900, h = 320, yZero = false, R = 200, logY = false, front = null }) {
  const ty = v => (logY ? Math.log10(Math.max(v, 0.5)) : v);
  const all = [...series.flatMap(s => s.pts), ...points.map(p => [p.x, p.y])].filter(p => p[1] != null);
  let x0 = Math.min(...all.map(p => p[0])), x1 = Math.max(...all.map(p => p[0])), y0 = Math.min(...all.map(p => ty(p[1]))), y1 = Math.max(...all.map(p => ty(p[1])));
  if (yZero) y0 = Math.min(0, y0);
  const py = (y1 - y0) * 0.08 || 0.01; y0 -= yZero ? 0 : py; y1 += py;
  const px = (x1 - x0) * 0.04 || 0.5; x0 -= px; x1 += px;
  const L = 70, T = 16, B = 50, Wd = w - L - R, H = h - T - B;
  const X = v => L + (v - x0) / (x1 - x0) * Wd, Y = v => T + (y1 - ty(v)) / (y1 - y0) * H;
  let g = '';
  const yt = logY ? niceTicks(y0, y1).filter(v => Number.isInteger(v)).map(v => 10 ** v) : niceTicks(y0, y1);
  for (const v of yt) g += `<line x1="${L}" x2="${L + Wd}" y1="${Y(v)}" y2="${Y(v)}" stroke="#2a3342"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${yFmt(v)}</text>`;
  for (const v of (xTicks || niceTicks(x0, x1, 8))) g += `<text x="${X(v)}" y="${T + H + 20}" text-anchor="middle">${xFmt(v)}</text>`;
  g += `<line x1="${L}" x2="${L + Wd}" y1="${T + H}" y2="${T + H}" stroke="#3a4558"/>`;
  g += `<text x="${L + Wd / 2}" y="${h - 6}" text-anchor="middle">${esc(xLabel)}</text><text transform="translate(16 ${T + H / 2}) rotate(-90)" text-anchor="middle">${esc(yLabel)}</text>`;
  if (front) { const f = points.filter(p => front.has(p.id)).sort((a, b) => a.x - b.x); if (f.length > 1) g += `<path d="${f.map((p, k) => `${k ? 'L' : 'M'}${X(p.x)},${Y(p.y)}`).join('')}" fill="none" stroke="#ff8a3d66" stroke-width="2" stroke-dasharray="6 4"/>`; }
  let ly = T + 8;
  for (const s of series) {
    const pts = s.pts.filter(p => p[1] != null);
    g += `<path d="${pts.map((p, k) => `${k ? 'L' : 'M'}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join('')}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2.5}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`;
    if (s.dots) for (const p of pts) g += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="3.2" fill="${s.color}"/>`;
    if (s.name) { g += `<line x1="${L + Wd + 14}" x2="${L + Wd + 34}" y1="${ly}" y2="${ly}" stroke="${s.color}" stroke-width="3" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/><text class="lbl" x="${L + Wd + 40}" y="${ly + 4}">${esc(s.name)}</text>`; ly += 20; }
  }
  for (const p of points) {
    g += `<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="${p.r || 6}" fill="${p.color}" ${p.ring ? 'stroke="#fff" stroke-width="2"' : ''}><title>${esc(p.label)}</title></circle>`;
    if (p.label && p.showLabel !== false) g += `<text class="lbl small" x="${X(p.x) + 9}" y="${Y(p.y) - 7}">${esc(p.label)}</text>`;
  }
  return `<svg viewBox="0 0 ${w} ${h}" role="img">${g}</svg>`;
}
function bars(groups, labels, { w = 640, h = 260, yFmt = v => v, colors = PALETTE, R = 170 } = {}) {
  const max = Math.max(...groups.flatMap(g => g.vals)) * 1.1 || 1, L = 60, T = 12, B = 40, Wd = w - L - R, H = h - T - B;
  const gw = Wd / labels.length, bw = Math.min(26, (gw - 10) / groups.length);
  let g = '';
  for (const v of niceTicks(0, max)) { const y = T + H - v / max * H; g += `<line x1="${L}" x2="${L + Wd}" y1="${y}" y2="${y}" stroke="#2a3342"/><text x="${L - 6}" y="${y + 4}" text-anchor="end">${yFmt(v)}</text>`; }
  labels.forEach((lab, j) => {
    g += `<text x="${L + gw * j + gw / 2}" y="${T + H + 18}" text-anchor="middle">${esc(lab)}</text>`;
    groups.forEach((s, k) => { const v = s.vals[j], x = L + gw * j + (gw - bw * groups.length) / 2 + k * bw, y = T + H - v / max * H;
      g += `<rect x="${x}" y="${y}" width="${bw - 2}" height="${T + H - y}" fill="${colors[k % colors.length]}"><title>${esc(s.name)} 繚 ${esc(lab)}: ${yFmt(v)}</title></rect>`; });
  });
  groups.forEach((s, k) => { g += `<rect x="${L + Wd + 14}" y="${T + 4 + k * 20}" width="14" height="10" fill="${colors[k % colors.length]}"/><text class="lbl" x="${L + Wd + 34}" y="${T + 13 + k * 20}">${esc(s.name)}</text>`; });
  return `<svg viewBox="0 0 ${w} ${h}" role="img">${g}</svg>`;
}

// ------------------------------------------------------------------------------------------------ front
function renderOverview() {
  const t = S.track; if (!t) return;
  const base = t.runs.filter(r => r.kind === 'base').sort((a, b) => b.agg['NDCG@20'] - a.agg['NDCG@20']);
  const nAlgo = Object.keys(ALGOS).length + Object.keys(RERANKERS).length;
  $('#ovtiles').innerHTML = [
    ['Tracks', S.index.length, S.index.map(x => x.dataset.split(' ')[0] + (x.protocol === 'time' ? ' A' : ' B')).join(' 繚 ')],
    ['Standard metrics', Object.keys(METRICS).length, 'at K = 10, 20, 50, each with its source'],
    ['Built-in baselines', nAlgo, 'tuned on valid; run them in your browser'],
    ['Your data', 'stays local', 'parsed, split and scored in this tab'],
  ].map(([k, v, s]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${esc(s)}</div></div>`).join('');
  const dr = t.profile?.drift || [], last = dr.find(d => d.window === 'test');
  $('#ovwhy').innerHTML = last ? `On <b>${esc(t.dataset)}</b>, only <b>${(100 * last.head20_jaccard_vs_T1).toFixed(0)}%</b> of the top-20% most popular items of the first training window are still in the top 20% in the test period (Jaccard), and the rank correlation between overall training popularity and test-period popularity is <b>${last.spearman_vs_trainpop.toFixed(2)}</b>. A random split hides this drift: test interactions come from the same period as training. That is why the official ranking uses the time-based protocol A.` : '';
  $('#ovchart').innerHTML = dr.length ? chart({ series: [
    { name: 'top-20% overlap with T1', color: '#34c3d9', dots: true, pts: dr.map((d, k) => [k + 1, d.head20_jaccard_vs_T1]) },
    { name: 'Spearman vs train popularity', color: '#ff8a3d', dots: true, pts: dr.map((d, k) => [k + 1, d.spearman_vs_trainpop]) }],
    xTicks: dr.map((_, k) => k + 1), xFmt: v => dr[v - 1]?.window ?? '', xLabel: 'time window (equal-size training windows, then valid, test)', yLabel: 'value', w: 760, h: 300, yFmt: v => v.toFixed(1) }) : '';
  $('#ovtable').innerHTML = `<table class="t"><tr><th>Baseline (${esc(t.dataset)}, ${t.protocol === 'time' ? 'A' : 'B'})</th><th>NDCG@20</th><th>Recall@20</th><th>APLT@20</th><th>Coverage@20</th></tr>${base.map(r =>
    `<tr><td>${esc(r.name)}</td><td>${fmt('N', r.agg['NDCG@20'])}</td><td>${fmt('R', r.agg['Recall@20'])}</td><td>${fmt('A', r.agg['APLT@20'])}</td><td>${fmt('C', r.agg['Coverage@20'])}</td></tr>`).join('')}</table>`;
}

function renderBenchmarks() {
  $('#tracklist').innerHTML = S.index.map(t => `<button class="trackcard ${t.id === S.trackId ? 'on' : ''}" data-track="${t.id}"><b>${esc(t.dataset)}</b><span>${PROTO[t.protocol]}</span><small>${t.runs} reference runs${t.internal ? ' 繚 internal' : ''}</small></button>`).join('');
  const t = S.track; if (!t || t.custom) { $('#trackdetail').innerHTML = t ? '<p class="note">Your loaded data has no reference runs; see the Data page for its profile.</p>' : ''; return; }
  const s = t.stats, curve = t.profile.popCurve;
  $('#trackdetail').innerHTML = `
    <h3>${esc(t.dataset)} 繚 ${PROTO[t.protocol]}</h3>
    ${t.internal ? `<p class="warn">Internal track: ${esc(t.license)}</p>` : `<p>Data: <a href="${t.url}" target="_blank" rel="noopener">${esc(t.url)}</a> 繚 ${esc(t.license)}</p>`}
    <div class="evgrid"><div>${statsTable(s, t)}</div>
    <div><h4>Long tail (items by training popularity, log scale)</h4><div class="chartbox">${chart({ series: [{ color: '#34c3d9', pts: curve.map(([j, c]) => [j + 1, c]) }], xLabel: 'item rank', yLabel: 'interactions', logY: true, w: 700, h: 260, R: 30, yFmt: v => v >= 1000 ? (v / 1000) + 'k' : v })}</div>
    <p class="foot">${t.profile.longTailItems} of ${s.items} items are long tail (outside the items that make up 80% of training interactions; Abdollahpouri et al. 2019).</p></div></div>
    <h4>Popularity drift</h4>${driftTable(t.profile.drift)}
    <p class="foot">Equal-size windows over the training data (T1?吋10), then valid and test. Overlap = Jaccard of each window's top-20% items with T1's; Spearman = rank correlation between the window's item counts and the overall training counts (items already seen).</p>
    <h4>Rules</h4><p>${protocolText(t.protocol)} Model selection for the reference runs: ${esc(t.selection)}. Built ${t.built}.</p>`;
}
function statsTable(s, t) {
  const rows = [['users', s.users], ['items', s.items], ['train / valid / test interactions', `${s.train.toLocaleString()} / ${s.valid.toLocaleString()} / ${s.test.toLocaleString()}`],
    ['evaluation users (test)', t.evalUsers ?? s.test_users], ['density of train', (100 * s.density).toFixed(2) + '%'], ['time span', `${s.time_start} ??${s.time_end}`],
    ['train ends / valid ends', `${s.cut_train} / ${s.cut_valid}`], ['Gini of item popularity (train)', s.item_pop_gini.toFixed(3)], ['share of train on top-20% items', (100 * s.head20_share_of_train).toFixed(1) + '%']];
  if (s.raw_interactions) rows.unshift(['raw interactions ??after dedupe and 10-core', `${s.raw_interactions.toLocaleString()} ??${s.after_kcore.toLocaleString()}`]);
  return `<table class="t txt">${rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('')}</table>`;
}
const driftTable = d => `<table class="t"><tr><th>window</th><th>from</th><th>to</th><th>interactions</th><th>top-20% overlap with T1</th><th>Spearman vs train popularity</th></tr>${d.map(r =>
  `<tr><td>${r.window}</td><td>${r.start}</td><td>${r.end}</td><td>${r.interactions.toLocaleString()}</td><td>${r.head20_jaccard_vs_T1.toFixed(3)}</td><td>${r.spearman_vs_trainpop.toFixed(3)}</td></tr>`).join('')}</table>`;
const protocolText = p => p === 'time' ? 'Duplicates (user, item) keep the earliest; iterative 10-core on users and items; train = interactions up to the 80% timestamp quantile, valid up to the 90% quantile, test after; valid and test keep only users and items seen in train. Fit on train to tune, refit on train + valid for test; mask every train + valid item of the user; rank all items.'
  : p === 'random' ? 'Same filtering as A, then a seeded shuffle (mulberry32, seed 2020) and an 80/10/10 cut by position. Comparable with papers that use random splits, but future interactions leak into training.' : '';

function renderLeaderboard() {
  const t = S.track; if (!t) return;
  const K = $('#lbk').value, cols = COLS[$('#lbcols').value].map(m => `${m}@${K}`), showCase = $('#lbcase').checked;
  const runs = runsHere().filter(r => showCase || r.kind !== 'case');
  const key = cols.includes(S.sort.key) ? S.sort.key : `NDCG@${K}`, dir = METRICS[key.split('@')[0]].higher ? -1 : 1;
  void dir;
  runs.sort((a, b) => ((b.agg[key] ?? -Infinity) - (a.agg[key] ?? -Infinity)) * (METRICS[key.split('@')[0]].higher ? 1 : -1) * (S.sort.dir === -1 ? 1 : -1));
  $('#lblead').innerHTML = t.custom ? 'Your loaded data: only your own runs are listed.' :
    `${esc(t.dataset)} 繚 ${PROTO[t.protocol]} 繚 ${t.evalUsers.toLocaleString()} test users 繚 full ranking over ${t.stats.items.toLocaleString()} items. Baselines tuned on valid (${esc(t.selection)}).`;
  const head = `<tr><th>#</th><th>Method</th><th>type</th>${cols.map(c => `<th class="sortable ${c === key ? 'sorted' : ''}" data-sort="${c}" title="${esc(METRICS[c.split('@')[0]].def)}">${c}${METRICS[c.split('@')[0]].higher ? ' ?? : ' ??}</th>`).join('')}<th>train time</th></tr>`;
  const body = runs.map((r, k) => {
    const ciTxt = r.perUser[key] ? (() => { const [lo, hi] = ci(r.perUser[key]); return `<small> 簣${((hi - lo) / 2).toFixed(4)}</small>`; })() : '';
    return `<tr class="${r.kind}"><td>${k + 1}</td><td title="${esc(r.source || '')}">${esc(r.name)}${r.params && r.kind !== 'case' ? `<div class="sub">${esc(Object.entries(r.params).filter(([p]) => p !== 'seed').map(([p, v]) => `${p}=${v}`).join(', '))}</div>` : ''}</td>
      <td><span class="kind ${r.kind}">${KIND[r.kind] || r.kind}</span></td>${cols.map(c => `<td>${fmt(c, r.agg[c])}${c === key ? ciTxt : ''}</td>`).join('')}<td>${r.fitSec != null ? r.fitSec.toFixed(1) + ' s' : '??}</td></tr>`;
  }).join('');
  $('#lbtable').innerHTML = `<table class="t lb">${head}${body}</table>`;
  $('#lbfoot').innerHTML = `${t.custom ? '' : 'Course-project entries are the project\'s own lists (MF / LightGCN backbones, seed 0), scored by this engine; they were not tuned by the platform. '}Train time is measured on the build machine (Node, one thread) for built-in runs.`;
}

function renderMetrics() {
  const groups = {};
  for (const [k, m] of Object.entries(METRICS)) (groups[m.group] ||= []).push([k, m]);
  $('#metrictable').innerHTML = Object.entries(groups).map(([g, ms]) => `<h4>${g}</h4><table class="t txt"><tr><th>metric</th><th>better</th><th>definition</th><th>source</th></tr>${ms.map(([k, m]) =>
    `<tr><td><b>${k}@K</b></td><td>${m.higher ? 'higher' : 'lower'}</td><td>${esc(m.def)}</td><td>${esc(m.src)}</td></tr>`).join('')}</table>`).join('') +
    `<p class="foot">Per-user metrics are averaged over test users; Coverage, Gini and Personalization are computed over all lists at once. Long tail ?: items outside the most popular items that together account for 80% of training interactions. Novelty of items never seen in training is 0. ILD (intra-list diversity) is not offered because it needs item features that not every dataset has.</p>`;
  $('#protocols').innerHTML = ['time', 'random'].map(p => `<p><b>${PROTO[p]}.</b> ${protocolText(p)}</p>`).join('') +
    '<p><b>Tracks with time steps.</b> For every run the report also computes the same metrics on each of 12 equal-length periods of the test window (a static list, scored against each period\'s interactions), to show how accuracy changes as popularity moves.</p>';
}

// ------------------------------------------------------------------------------------------------ workspace: data
async function readFiles(fileList) {
  const out = [];
  for (const f of fileList) {
    if (/\.zip$/i.test(f.name)) {
      const ents = await unzip(await f.arrayBuffer(), n => /(ratings\.dat|movies\.dat|u\.data|u\.item|ratings\.csv|movies\.csv|(train|valid|test)\.csv)$/i.test(n));
      for (const [n, b] of Object.entries(ents)) out.push({ name: n, text: new TextDecoder('latin1').decode(b) });
    } else out.push({ name: f.name, text: await f.text() });
  }
  return out;
}
async function loadData(fileList) {
  $('#datainfo').innerHTML = '<p class="note">Reading and splitting??/p>';
  try {
    const files = await readFiles(fileList), t0 = performance.now();
    const d = await call({ type: 'load', files, protocol: $('#protocol').value, format: $('#format').value });
    d.ms = performance.now() - t0;
    const m = S.index.find(t => t.fingerprint === d.fingerprint && (t.protocol === d.protocol || d.protocol === 'presplit'));
    d.matched = m?.id || null;
    S.data = d; S.session.clear(); S.inRow = 0;
    fillTrackSelect();
    await setTrack(d.matched || 'custom:' + d.fingerprint);
    renderData();
    toast(d.matched ? `Matches the reference track ${m.dataset} (${m.protocol === 'time' ? 'A' : 'B'})` : 'Loaded as your own data (no reference track matches)');
  } catch (e) { $('#datainfo').innerHTML = `<p class="err">${esc(e.message)}</p>`; }
}
function renderData() {
  const d = S.data; if (!d) { $('#datainfo').innerHTML = ''; return; }
  const ref = d.matched && S.index.find(t => t.id === d.matched);
  const cs = ref?.checksum ? (ref.checksum === d.checksum ? '<span class="pos">??identical to the official split</span>' : '<span class="neg">??differs from the official checksum</span>') : '';
  $('#datainfo').innerHTML = `
    <div class="panel"><p><b>${esc(d.source)}</b> 繚 ${PROTO[d.protocol]} 繚 read and split in ${(d.ms / 1000).toFixed(1)} s</p>
    <p>Split checksum (SHA-256): <code class="hash">${d.checksum}</code> ${cs}</p>
    <p>${d.matched ? `This split has the same sizes as the reference track <b>${esc(ref.dataset)} 繚 ${ref.protocol === 'time' ? 'A' : 'B'}</b>, so your runs are compared user-by-user with its reference runs.` : 'No reference track has these sizes: your runs are compared with the built-in baselines you run on this data.'}
    ${d.hasNames ? ' Item titles found and shown in the Inspector.' : ''}</p></div>
    <div class="evgrid"><div><h4>Split</h4>${statsTable(d.stats, d)}</div><div><h4>Popularity drift</h4>${driftTable(d.profile.drift)}</div></div>`;
  renderRunNeeds();
}

// ------------------------------------------------------------------------------------------------ workspace: run / submit
function renderRunNeeds() {
  const ok = !!S.data;
  $('#runneeds').innerHTML = ok ? `Data: <b>${esc(S.data.source)}</b> 繚 ${S.data.evalUsers.toLocaleString()} test users${S.data.matched ? ` 繚 track ${esc(S.track.dataset)}` : ''}.` : 'Load a dataset first (step 1). Scoring needs the split to check ids and mask training items.';
  $('#a_go').disabled = !ok; $('#s_go').disabled = !ok || !S.subText;
}
function renderAlgoForm() {
  const id = $('#a_algo').value, A = ALGOS[id], ref = S.track?.runs?.find(r => r.id === id);
  const vals = { ...defaults(A.params), ...(ref?.params || {}) };
  $('#a_params').innerHTML = A.params.map(p => `<label>${p.key} <input data-p="${p.key}" type="number" step="any" value="${vals[p.key]}"></label>`).join('') +
    (ref ? `<div class="hint">prefilled with the values tuned on valid for this track</div>` : '');
  const c = A.card;
  $('#a_card').innerHTML = `<details open class="card2"><summary>About ${esc(A.name)}</summary><p>${esc(c.idea)}</p><p class="note">${esc(c.role)}</p>
    <p><b>By design, strengths:</b> ${c.strengths.map(esc).join('; ')}.<br><b>By design, weaknesses:</b> ${c.weaknesses.map(esc).join('; ')}.<br><b>Cost:</b> ${esc(c.cost)}</p>
    ${c.refs.length ? `<p class="foot">${c.refs.map(esc).join('<br>')}</p>` : ''}</details>`;
}
async function runBuiltin() {
  const algo = $('#a_algo').value, A = ALGOS[algo];
  if (A.maxItems && S.data.stats.items > A.maxItems) { toast(`${A.name} is offered only up to ${A.maxItems} items`); return; }
  const params = Object.fromEntries($$('#a_params [data-p]').map(i => [i.dataset.p, Number(i.value)]));
  const rr = $('#a_rr').value, lam = Number($('#a_lam').value);
  const spec = { algo, params, rerank: rr ? { id: rr, params: { lambda: lam } } : null };
  const runId = `local:${algo}${rr ? '+' + rr + '@' + lam : ''}:${Date.now().toString(36)}`;
  $('#a_go').disabled = true; $('#a_out').innerHTML = '<div class="progress"><div></div></div><p class="note" id="a_phase">starting??/p>';
  try {
    const r = await call({ type: 'run', spec, runId }, p => { $('#a_phase').textContent = `${p.phase} ${(100 * p.f).toFixed(0)}%`; $('#a_out .progress div').style.width = `${(p.phase === 'fit' ? 70 : 70 + 30) * p.f}%`; });
    const run = { id: runId, name: `${A.name}${rr ? ` + ${RERANKERS[rr].name} 弇=${lam}` : ''} (yours)`, kind: rr ? 'rerank' : 'base', local: true, algo, params, rerank: spec.rerank,
      track: trackKey(), created: new Date().toISOString(), source: 'built-in algorithm run in this browser', ...r };
    await addRun(run); S.session.add(runId);
    $('#a_out').innerHTML = `<p class="pos">Done: NDCG@20 ${fmt('N', r.agg['NDCG@20'])} 繚 APLT@20 ${fmt('A', r.agg['APLT@20'])} 繚 training ${r.fitSec.toFixed(1)} s 繚 ${r.msPerUser.toFixed(2)} ms/user</p><button data-report="${runId}">Open report ??/button>`;
  } catch (e) { $('#a_out').innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  $('#a_go').disabled = false;
}
async function submitLists() {
  const name = $('#s_name').value.trim() || 'My method', runId = `upload:${Date.now().toString(36)}`;
  $('#s_go').disabled = true; $('#s_out').innerHTML = '<p class="note">Checking and scoring??/p>';
  try {
    const r = await call({ type: 'submit', text: S.subText, runId });
    if (r.errors) { $('#s_out').innerHTML = `<p class="err">The file was not scored:</p><ul class="errs">${r.errors.map(e => `<li>${esc(e)}</li>`).join('')}</ul>`; return; }
    const t = Number($('#s_time').value);
    const run = { id: runId, name, kind: 'upload', track: trackKey(), created: new Date().toISOString(), url: $('#s_url').value.trim(), desc: $('#s_desc').value.trim(),
      paramsText: $('#s_params').value.trim(), tunedOnValid: $('#s_valid').checked, fitSec: t > 0 ? t : null, declaredCost: true,
      source: `submitted lists${$('#s_valid').checked ? ', declared tuned on valid only' : ', tuning not declared'}`, ...r };
    await addRun(run); S.session.add(runId);
    $('#s_out').innerHTML = `${r.warnings.map(w => `<p class="note">${esc(w)}</p>`).join('')}<p class="pos">Scored: NDCG@20 ${fmt('N', r.agg['NDCG@20'])} 繚 Recall@20 ${fmt('R', r.agg['Recall@20'])} 繚 APLT@20 ${fmt('A', r.agg['APLT@20'])}</p><button data-report="${runId}">Open report ??/button>`;
  } catch (e) { $('#s_out').innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  finally { $('#s_go').disabled = false; }
}
async function addRun(run) { await saveRun(run); S.my = await allRuns(); }

// ------------------------------------------------------------------------------------------------ workspace: runs
function renderRuns() {
  const runs = runsHere();
  $('#r_hint').textContent = `${S.my.filter(r => r.track === trackKey()).length} of your runs on this track 繚 ${S.my.length} in total`;
  $('#runtable').innerHTML = `<table class="t"><tr><th>Method</th><th>type</th><th>NDCG@20</th><th>Recall@20</th><th>APLT@20</th><th>Coverage@20</th><th>added</th><th></th></tr>${runs.map(r =>
    `<tr class="${r.kind}"><td>${esc(r.name)}${r.url ? ` <a href="${esc(r.url)}" target="_blank" rel="noopener">??/a>` : ''}</td><td><span class="kind ${r.kind}">${KIND[r.kind] || r.kind}</span></td><td>${fmt('N', r.agg['NDCG@20'])}</td><td>${fmt('R', r.agg['Recall@20'])}</td>
     <td>${fmt('A', r.agg['APLT@20'])}</td><td>${fmt('C', r.agg['Coverage@20'])}</td><td>${r.created ? r.created.slice(0, 10) : 'reference'}</td>
     <td><button data-report="${r.id}">report</button>${r.created ? ` <button data-del="${r.id}" title="delete from this browser">??/button>` : ''}</td></tr>`).join('')}</table>`;
}

// ------------------------------------------------------------------------------------------------ workspace: report
function renderReport() {
  const runs = runsHere(), sel = $('#rp_run');
  const cur = sel.value && runs.some(r => r.id === sel.value) ? sel.value : (S.my.filter(r => r.track === trackKey()).at(-1)?.id || runs[0]?.id);
  sel.innerHTML = runs.map(r => `<option value="${r.id}">${esc(r.name)} 繚 ${KIND[r.kind] || r.kind}</option>`).join('');
  if (cur) sel.value = cur;
  const A = findRun(cur), t = S.track;
  if (!A) { $('#rp_body').innerHTML = '<p class="note">No runs on this track yet.</p>'; return; }
  const test = $('#rp_test').value, refs = runsHere(false).filter(r => r.id !== A.id);
  const platform = (t.runs || []).filter(r => r.kind !== 'case' && r.id !== A.id);   // prefer the platform's tuned baselines
  const as = assess(A, platform.length ? platform : refs, t, test), B = as.baseline;
  const card = A.algo && ALGOS[A.algo]?.card;
  const others = refs.filter(r => r.kind === 'base' || r.kind === 'rerank').sort((a, b) => b.agg['NDCG@20'] - a.agg['NDCG@20']);
  const cmpMetrics = ['NDCG@20', 'Recall@20', 'MRR@20', 'APLT@20', 'ARP@20', 'Novelty@20'];
  const cmp = compareMany(A, others, cmpMetrics, test);
  S.lastReport = { A, as, cmp, t };
  // tiles
  const tiles = ['NDCG@20', 'Recall@20', 'APLT@20', 'Coverage@20'].map(m => { const v = A.agg[m], c = A.perUser[m] ? ci(A.perUser[m]) : null;
    return `<div class="tile"><div class="k">${m}</div><div class="v">${fmt(m, v)}</div><div class="s">${c ? `95% CI ${fmt(m, c[0])} ??${fmt(m, c[1])}` : 'list-level metric'}${B ? ` 繚 ${esc(B.name)} ${fmt(m, B.agg[m])}` : ''}</div></div>`; }).join('');
  // strengths & weaknesses
  const sw = as.items.map(i => `<li class="${i.kind}"><b>${esc(i.title)}</b><br><span>${esc(i.text)}</span></li>`).join('');
  // comparison table
  const ctab = `<table class="t"><tr><th>against</th>${cmpMetrics.map(m => `<th>${m}</th>`).join('')}</tr>${others.map(o => `<tr><td>${esc(o.name)}</td>${cmpMetrics.map(m => {
    const r = cmp.find(x => x.against === o && x.metric === m); if (!r) return '<td>??/td>';
    const good = (METRICS[m.split('@')[0]].higher ? r.diff > 0 : r.diff < 0), sig = r.pAdj < ALPHA;
    return `<td class="${sig ? (good ? 'pos' : 'neg') : ''}" title="${fmtP(r.pAdj)} (Holm)">${pct(r.rel)}${sig ? ' *' : ''}</td>`; }).join('')}</tr>`).join('')}</table>
    <p class="foot">Relative difference of the mean (this run vs the row). * = significant at 帢 = ${ALPHA} after Holm correction over all ${cmp.length} comparisons (${test === 't' ? 'paired t-test' : 'Wilcoxon signed-rank'}, ${t.evalUsers.toLocaleString()} users). Hover a cell for the adjusted p-value.</p>`;
  // trade-off
  const all = runsHere(true), pts = all.map((r, k) => ({ id: r.id, x: r.agg['APLT@20'], y: r.agg['NDCG@20'], label: r.name, color: r.id === A.id ? '#ff8a3d' : r.kind === 'case' ? '#c97bff' : r.kind === 'rerank' ? '#34c3d9' : '#9aa6b8', r: r.id === A.id ? 9 : 6, ring: r.id === A.id, showLabel: r.id === A.id || r.kind === 'base' }));
  const front = pareto(pts, true);
  // slices
  const seg = Object.entries(t.groups.labels).map(([key, labels]) => {
    const grp = t.groups[key], cols = [A, ...(B ? [B] : [])];
    const vals = cols.map(r => ({ name: r.name, vals: labels.map((_, gi) => { const a = r.perUser['NDCG@20'], xs = []; grp.forEach((x, j) => { if (x === gi) xs.push(a[j]); }); return xs.length ? mean(xs) : 0; }) }));
    const n = labels.map((_, gi) => grp.filter(x => x === gi).length);
    return `<div><h4>NDCG@20 by ${key === 'activity' ? 'user activity (tertiles of training interactions)' : 'taste profile (share of short-head items: niche 20% / diverse / blockbuster 20%)'}</h4><div class="chartbox">${bars(vals, labels.map((l, k) => `${l} (n=${n[k]})`), { yFmt: v => v.toFixed(2), h: 240 })}</div></div>`;
  }).join('');
  // exposure
  const ex = bars([A, ...(B ? [B] : [])].filter(r => r.exposure).map(r => ({ name: r.name, vals: r.exposure })), ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'], { yFmt: v => (100 * v).toFixed(0) + '%', h: 240 });
  // temporal
  const steps = t.steps || [], tser = [A, ...(B ? [B] : []), ...refs.filter(r => r.algo === 'mostpop' && r !== B)].filter(r => r.temporal).map((r, k) => ({ name: r.name, color: [PALETTE[0], PALETTE[1], PALETTE[7]][k], dots: true,
    pts: r.temporal.map((x, s) => [s + 1, x && steps[s]?.users >= 30 ? x.NDCG : null]) }));
  $('#rp_body').innerHTML = `
    <div class="runhead"><h3>${esc(A.name)}</h3><span class="kind ${A.kind}">${KIND[A.kind] || A.kind}</span><span class="note">${esc(A.source || '')}${A.paramsText ? ' 繚 ' + esc(A.paramsText) : ''}${A.url ? ` 繚 <a href="${esc(A.url)}" target="_blank" rel="noopener">link</a>` : ''}</span></div>
    <div class="tiles">${tiles}</div>
    <div class="evgrid"><div><h3>Measured strengths and weaknesses</h3>${B ? `<p class="note">Compared with the strongest reference baseline on NDCG@20, <b>${esc(B.name)}</b>, on the same ${t.evalUsers.toLocaleString()} test users. Each statement is generated by a fixed rule from the numbers shown.</p>` : '<p class="note">Run at least one built-in baseline on this data to get comparisons.</p>'}<ul class="sw">${sw}</ul></div>
    <div><h3>By design</h3>${card ? `<p>${esc(card.idea)}</p><p><b>Strengths:</b> ${card.strengths.map(esc).join('; ')}.</p><p><b>Weaknesses:</b> ${card.weaknesses.map(esc).join('; ')}.</p><p class="foot">${card.refs.map(esc).join('<br>')}</p>` : A.desc ? `<p>${esc(A.desc)}</p><p class="foot">as described by the submitter</p>` : '<p class="note">No design description for this run.</p>'}</div></div>
    <h3>Against every reference run</h3>${others.length ? ctab : '<p class="note">No other runs on this track.</p>'}
    <h3>Accuracy vs popularity bias</h3><div class="chartbox">${chart({ points: pts, front, xLabel: 'APLT@20 (share of long-tail items in the lists) ??, yLabel: 'NDCG@20', w: 900, h: 380, R: 30, xFmt: v => v.toFixed(2), yFmt: v => v.toFixed(3) })}</div>
    <p class="foot">Orange: this run 繚 grey: baselines 繚 blue: re-ranked 繚 purple: course-project entries. Dashed line: Pareto front (no run is better on both axes).</p>
    <h3>Who gains, who loses</h3><div class="evgrid">${seg}</div>
    <div class="evgrid"><div><h3>Exposure by item popularity decile</h3><div class="chartbox">${ex}</div><p class="foot">Share of all top-20 slots going to each decile of items ranked by training popularity (1 = most popular 10%).</p></div>
    <div><h3>Over the test period</h3><div class="chartbox">${tser.length ? chart({ series: tser, xTicks: steps.map((_, k) => k + 1), xFmt: v => steps[v - 1]?.start.slice(2, 7) ?? '', xLabel: 'test period, 12 equal steps (start month)', yLabel: 'NDCG@20', w: 640, h: 260, yFmt: v => v.toFixed(2), R: 170 }) : ''}</div><p class="foot">The same lists scored against each step's interactions; steps with fewer than 30 users are left out.</p></div></div>`;
}
function exportReport(kind) {
  const R = S.lastReport; if (!R) return;
  const { A, as, cmp, t } = R;
  let text, mime, ext;
  if (kind === 'md') {
    const ms = ['NDCG', 'Recall', 'Precision', 'MRR', 'MAP', 'HR', 'ARP', 'APLT', 'ACLT', 'Gini', 'Coverage', 'Novelty', 'Personalization'];
    text = `# RecLab report: ${A.name}\n\nTrack: ${t.dataset} 繚 ${PROTO[t.protocol]} 繚 ${t.evalUsers} test users 繚 full ranking\n\n` +
      `| metric | @10 | @20 | @50 |\n|---|---|---|---|\n` + ms.map(m => `| ${m} | ${KS.map(k => fmt(m, A.agg[`${m}@${k}`])).join(' | ')} |`).join('\n') +
      `\n\n## Measured strengths and weaknesses (vs ${as.baseline?.name ?? '??})\n\n` + as.items.map(i => `- **${i.kind}: ${i.title}.** ${i.text}`).join('\n') +
      `\n\n## Significance (Holm-adjusted p-values)\n\n| against | metric | this | other | rel. diff | p (Holm) |\n|---|---|---|---|---|---|\n` +
      cmp.map(r => `| ${r.against.name} | ${r.metric} | ${fmt(r.metric, r.a)} | ${fmt(r.metric, r.b)} | ${pct(r.rel)} | ${r.pAdj < 0.001 ? '<0.001' : r.pAdj.toFixed(3)} |`).join('\n') +
      `\n\nGenerated by RecLab on ${new Date().toISOString().slice(0, 10)}.\n`;
    mime = 'text/markdown'; ext = 'md';
  } else {
    text = 'run,track,metric,value\n' + Object.entries(A.agg).map(([m, v]) => `"${A.name}",${t.id},${m},${v}`).join('\n') + '\n';
    mime = 'text/csv'; ext = 'csv';
  }
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], { type: mime })); a.download = `reclab_${A.name.replace(/\W+/g, '_')}.${ext}`; a.click();
}

// ------------------------------------------------------------------------------------------------ workspace: inspector
async function renderInspector() {
  const ok = S.data && S.session.size;
  const runs = runsHere().filter(r => S.session.has(r.id));
  if (!ok) { $('#in_runs').innerHTML = ''; $('#in_user').innerHTML = ''; $('#in_body').innerHTML = '<p class="note">Load a dataset and make at least one run (built-in or submitted) in this session.</p>'; return; }
  const checked = new Set($$('#in_runs input:checked').map(i => i.value));
  $('#in_runs').innerHTML = runs.map((r, k) => `<label><input type="checkbox" value="${r.id}" ${checked.size ? (checked.has(r.id) ? 'checked' : '') : k < 3 ? 'checked' : ''}> ${esc(r.name)}</label>`).join('');
  const sel = $$('#in_runs input:checked').map(i => i.value);
  let order = S.data.userIds.map((_, j) => j);
  if ($('#in_order').value === 'diff' && sel.length >= 2) { const a = findRun(sel[0]).perUser['NDCG@20'], b = findRun(sel[1]).perUser['NDCG@20']; order.sort((x, y) => Math.abs(b[y] - a[y]) - Math.abs(b[x] - a[x])); }
  if (!order.includes(S.inRow)) S.inRow = order[0];
  $('#in_user').innerHTML = order.slice(0, 500).map(j => `<option value="${j}">${esc(S.data.userIds[j])}</option>`).join('');
  $('#in_user').value = S.inRow;
  const v = await call({ type: 'inspect', runIds: sel, row: S.inRow });
  const item = i => `<span class="it ${i.hit ? 'hit' : ''} ${i.tail ? 'tail' : 'head'}" title="${esc(i.id)} 繚 ${i.pop} training interactions">${esc(i.name || '#' + i.id)}</span>`;
  $('#in_body').innerHTML = `<p>User <b>${esc(v.user)}</b> 繚 ${v.nTrain} train+valid interactions, ${(100 * v.tailShare).toFixed(0)}% long tail 繚 ${v.nTest} test interactions</p>
    <h4>Actually interacted with in the test period</h4><div class="items">${v.truth.map(item).join('')}</div>
    ${sel.map(id => { const r = findRun(id), l = v.lists[id] || [], h = l.filter(i => i.hit).length;
      return `<h4>${esc(r.name)} 繚 top 20 繚 ${h} hit${h === 1 ? '' : 's'} 繚 NDCG@20 ${fmt('N', r.perUser['NDCG@20'][S.inRow])}</h4><div class="items">${l.map(item).join('')}</div>`; }).join('')}
    <h4>Profile (first 40 training items)</h4><div class="items">${v.profile.map(item).join('')}</div>
    <p class="foot">Green outline = in the user's test interactions 繚 blue = long-tail item 繚 grey = short-head item.</p>`;
}

// ------------------------------------------------------------------------------------------------ case study
function mdTable(tb, highlight = /TRP/) {
  if (!tb) return '';
  return `<table class="t"><tr>${tb.cols.map(c => `<th>${esc(c)}</th>`).join('')}</tr>${tb.rows.map(r =>
    `<tr class="${highlight.test(r[0]) ? 'ours' : ''}">${r.slice(0, tb.cols.length).map(c => `<td>${esc(c)}</td>`).join('')}</tr>`).join('')}</table>`;
}
async function renderCase() {
  if (!S.evidence) S.evidence = await (await fetch('data/evidence.json')).json();
  const EV = S.evidence, ds = $('#c_ds').value, h = EV.h1[ds], idx = h.window.map((_, k) => k + 1);
  const ser = [['cos_to_global', 'direction similarity', '#5b8cff'], ['spearman_proj_vs_windowpop', 'ranking power', '#ff8a3d'], ['head20_jaccard_vs_T1', 'top-20% overlap', '#34c3d9']];
  $('#h1chart').innerHTML = chart({ series: ser.map(([k, n, c]) => ({ name: n, color: c, dots: true, pts: idx.map((x, k2) => [x, h[k][k2]]) })),
    xTicks: idx, xFmt: v => h.window[v - 1], xLabel: 'time window (T1 ??T10 = training, then valid, test)', yLabel: 'value', w: 760, h: 330, yFmt: v => v.toFixed(2) });
  $('#h1foot').textContent = 'direction similarity = cosine(window popularity direction, global direction) 繚 ranking power = Spearman(global direction, the window\'s popularity) 繚 overlap = Jaccard of top-20% items with T1. Source: results/h1_*.csv.';
  const runs = EV.tmall.runs.filter(r => r.split === S.split), main = runs.find(r => r.seed === 2020 && r.mf_reg === 0);
  $$('#split button').forEach(b => b.classList.toggle('on', b.dataset.split === S.split));
  $('#tmallbig').innerHTML = `<span class="${main.change >= 0 ? 'pos' : 'neg'}">${pct(main.change)}</span><small>DDC vs MF, MRR@10, paper's unregularized MF, seed 2020 繚 same code and data, only the split differs</small>`;
  $('#tmalltable').innerHTML = `<table class="t"><tr><th>MF setting</th><th>seed</th><th>MF</th><th>DDC</th><th>change</th></tr>${runs.map(r =>
    `<tr><td>${r.mf_reg ? 'L2 reg ' + r.mf_reg : 'no reg (paper)'}</td><td>${r.seed}</td><td>${r.mf_mrr10.toFixed(4)}</td><td>${r.ddc_mrr10.toFixed(4)}</td><td class="${r.change >= 0 ? 'pos' : 'neg'}">${pct(r.change)}</td></tr>`).join('')}</table>
    <p class="foot">${esc(EV.tmall.metric)}. ${S.split === 'random' ? 'Only seed 2020 was run with the random split. The DDC paper reports about +13%.' : 'Mean over the 3 seeds: ' + [0, 0.001].map(reg => {
      const c = runs.filter(r => r.mf_reg === reg).map(r => r.change); return `${reg ? 'L2 reg' : 'no reg'} ${pct(mean(c))}`; }).join(', ') + '.'}</p>`;
  const F = EV.tables.final, key = Object.keys(F).find(k => (ds === 'ml1m') === /MovieLens/.test(k));
  $('#finaltable').innerHTML = `<p class="foot">${esc(key)} 繚 source results/final.md</p>` + mdTable(F[key]);
  $('#gentable').innerHTML = mdTable(EV.tables.generality.table, /TRP/) + '<p class="foot">source results/generality.md</p>';
  const tid = ds === 'ml1m' ? 'ml-1m.A' : 'douban.A';
  if (S.index.some(t => t.id === tid)) {
    const t = await loadTrack(tid), cs = t.runs.filter(r => r.caseStudy);
    $('#casediag').innerHTML = `<table class="t"><tr><th>${esc(t.dataset)} (seed 0)</th><th>NDCG@20</th><th>APLT@20</th><th>TailRecall@20</th><th>HeadRatio@20</th><th>HeadGap</th></tr>${cs.map(r =>
      `<tr class="${/ours/.test(r.name) ? 'ours' : ''}"><td>${esc(r.name)}</td><td>${fmt('N', r.agg['NDCG@20'])}</td><td>${fmt('A', r.agg['APLT@20'])}</td><td>${r.caseStudy['TailRecall@20'].toFixed(4)}</td><td>${r.caseStudy['HeadRatio@20'].toFixed(3)}</td><td>${r.caseStudy.HeadGap.toFixed(3)}</td></tr>`).join('')}</table>
      <p class="foot">Head = top 20% of items by training popularity (the project's definition, which differs from the platform's 80%-of-interactions short head). HeadRatio of users' actual test interactions: ${cs[0]?.caseStudy.HeadRatio_truth.toFixed(3) ?? '??}.</p>`;
  }
}

// ------------------------------------------------------------------------------------------------ navigation
const FRONT = ['overview', 'benchmarks', 'leaderboard', 'metrics'], BACK = ['data', 'run', 'runs', 'report', 'inspector', 'case'];
function show(tab) {
  S.tab = tab; S.mode = FRONT.includes(tab) ? 'front' : 'back';
  document.body.classList.toggle('back', S.mode === 'back');
  $('#modebtn').textContent = S.mode === 'back' ? '??Public site' : 'Workspace ??;
  $$('#tabs button').forEach(b => b.classList.toggle('on', b.dataset.tab === tab));
  $$('.tab').forEach(s => s.classList.toggle('on', s.id === 'tab-' + tab));
  const h = S.mode === 'back' ? `#workspace/${tab}` : `#${tab}`;
  if (location.hash !== h) history.replaceState(null, '', h);
  render();
}
function render() {
  ({ overview: renderOverview, benchmarks: renderBenchmarks, leaderboard: renderLeaderboard, metrics: renderMetrics, data: renderData,
    run: () => { renderRunNeeds(); renderAlgoForm(); }, runs: renderRuns, report: renderReport, inspector: renderInspector, case: renderCase }[S.tab])?.();
}
function fromHash() {
  const h = location.hash.replace(/^#/, ''), tab = h.startsWith('workspace/') ? h.slice(10) : h;
  return [...FRONT, ...BACK].includes(tab) ? tab : 'overview';
}

$('#tabs').addEventListener('click', e => { const b = e.target.closest('button[data-tab]'); if (b) show(b.dataset.tab); });
$('#modebtn').onclick = () => show(S.mode === 'back' ? 'overview' : 'data');
$('#track').onchange = e => setTrack(e.target.value);
document.addEventListener('click', async e => {
  const g = e.target.closest('[data-go]'); if (g) { const v = g.dataset.go; show(v.startsWith('back:') ? v.slice(5) : v); }
  const tr = e.target.closest('[data-track]'); if (tr) await setTrack(tr.dataset.track);
  const so = e.target.closest('[data-sort]'); if (so) { S.sort = { key: so.dataset.sort, dir: S.sort.key === so.dataset.sort ? -S.sort.dir : -1 }; renderLeaderboard(); }
  const rp = e.target.closest('[data-report]'); if (rp) { show('report'); $('#rp_run').value = rp.dataset.report; renderReport(); }
  const dl = e.target.closest('[data-del]'); if (dl) { await deleteRun(dl.dataset.del); S.my = await allRuns(); renderRuns(); }
  const sp = e.target.closest('#split button'); if (sp) { S.split = sp.dataset.split; renderCase(); }
});
['#lbk', '#lbcols', '#lbcase'].forEach(s => $(s).addEventListener('change', renderLeaderboard));
['#rp_run', '#rp_test'].forEach(s => $(s).addEventListener('change', renderReport));
$('#rp_md').onclick = () => exportReport('md'); $('#rp_csv').onclick = () => exportReport('csv');
$('#c_ds').onchange = renderCase;
$('#files').onchange = e => e.target.files.length && loadData(e.target.files);
const drop = $('#drop');
drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', e => { e.preventDefault(); drop.classList.remove('over'); if (e.dataTransfer.files.length) loadData(e.dataTransfer.files); });
$('#a_algo').onchange = renderAlgoForm; $('#a_go').onclick = runBuiltin;
$('#s_file').onchange = async e => { const f = e.target.files[0]; if (!f) return; S.subText = await f.text(); $('#s_fname').textContent = `${f.name} 繚 ${(f.size / 1024).toFixed(0)} KB`; renderRunNeeds(); };
$('#s_go').onclick = submitLists;
$('#r_export').onclick = () => { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([toJSON(S.my)], { type: 'application/json' })); a.download = 'reclab_runs.json'; a.click(); };
$('#r_import').onchange = async e => { const f = e.target.files[0]; if (!f) return; try { for (const r of fromJSON(await f.text())) await saveRun(r); S.my = await allRuns(); renderRuns(); toast('Runs imported'); } catch (err) { toast(err.message); } };
$('#in_user').onchange = e => { S.inRow = Number(e.target.value); renderInspector(); };
$('#in_prev').onclick = () => { const o = $$('#in_user option'), k = o.findIndex(x => Number(x.value) === S.inRow); if (k > 0) { S.inRow = Number(o[k - 1].value); renderInspector(); } };
$('#in_next').onclick = () => { const o = $$('#in_user option'), k = o.findIndex(x => Number(x.value) === S.inRow); if (k < o.length - 1) { S.inRow = Number(o[k + 1].value); renderInspector(); } };
$('#in_runs').addEventListener('change', renderInspector); $('#in_order').onchange = renderInspector;
window.addEventListener('hashchange', () => show(fromHash()));

// ------------------------------------------------------------------------------------------------ start
(async () => {
  try {
    S.index = (await (await fetch('data/tracks/index.json')).json()).sort((a, b) => (a.internal ? 1 : 0) - (b.internal ? 1 : 0) || a.id.localeCompare(b.id));
    S.my = await allRuns().catch(() => []);
    $('#a_algo').innerHTML = Object.entries(ALGOS).map(([k, A]) => `<option value="${k}">${esc(A.name)}</option>`).join('');
    fillTrackSelect();
    await setTrack(S.index[0].id);
    show(fromHash());
  } catch (e) { $('#loading').textContent = 'Could not load the platform data: ' + e.message; return; }
  $('#loading').classList.add('off');
})();
