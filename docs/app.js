// RecLab web app. Front: overview, benchmarks, reference leaderboard, metrics. Workspace: load data, run or submit,
// compare, report, inspect. All computation happens in this tab (docs/lab/*.js, shared with the Node build).
import { METRICS, KS } from './lab/core.js';
import { ALGOS, RERANKERS, defaults } from './lab/algos.js';
import { mean } from './lab/stats.js';
import { assess, compareMany, ci, pareto, fmtP, ALPHA } from './lab/report.js';
import { saveRun, deleteRun, allRuns, toJSON, fromJSON } from './lab/store.js';
import { unzip } from './lab/zip.js';
import { tr, T, getLang, setLang, applyStatic, trMsg, METRIC_ZH, GROUP_ZH, srcZh, cardFor } from './i18n.js';

const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const fmt = (m, v) => (v == null || Number.isNaN(v) ? '—' : /^(ARP)/.test(m) ? v.toFixed(1) : /^(ACLT|Novelty)/.test(m) ? v.toFixed(3) : v.toFixed(4));
const pct = (x, d = 1) => `${x >= 0 ? '+' : ''}${(100 * x).toFixed(d)}%`;
const toast = msg => { const t = $('#toast'); t.textContent = msg; t.classList.add('on'); clearTimeout(toast.h); toast.h = setTimeout(() => t.classList.remove('on'), 3500); };
const PROTO = { get time() { return tr('A · global time split 80/10/10', 'A · 全域時間切分 80/10/10'); }, get random() { return tr('B · random split 80/10/10 (seed 2020)', 'B · 隨機切分 80/10/10（seed 2020）'); },
  get loo() { return tr('C · leave-last-out per user', 'C · 每位使用者留最後一筆'); },
  get presplit() { return tr('pre-split files', '已切分好的檔案'); } };
const COLS = {
  acc: ['NDCG', 'Recall', 'Precision', 'MRR', 'MAP', 'HR'],
  bias: ['NDCG', 'ARP', 'APLT', 'ACLT', 'Gini'],
  beyond: ['NDCG', 'Coverage', 'Novelty', 'Personalization', 'Gini'],
  fair: ['NDCG', 'PopRSP', 'PopREO', 'UGF', 'Gini'],
  all: ['NDCG', 'Recall', 'Precision', 'MRR', 'MAP', 'HR', 'ARP', 'APLT', 'ACLT', 'Gini', 'Coverage', 'Novelty', 'Personalization', 'PopRSP', 'PopREO', 'UGF'],
};
const KIND = { get base() { return tr('baseline', '基準方法'); }, get rerank() { return tr('re-rank', '重排序'); }, get case() { return tr('course project', '課程專題'); },
  get upload() { return tr('submitted', '提交'); }, get local() { return tr('built-in (yours)', '內建（你的）'); } };
const LEG = () => [[KIND.base, C.grey], [tr('re-ranked', '重排序'), C.s3], [KIND.case, C.s2]];
const CI = () => tr('95% CI', '95% 信賴區間');
const mdef = m => tr(METRICS[m].def, METRIC_ZH[m] || METRICS[m].def);
const PHASE = p => tr(p, { fit: '擬合', recommend: '產生推薦', score: '評分' }[p] || p);
const SLOW = new Set(['ials', 'ease']);
const vis = sel => [...document.querySelectorAll(sel)].find(e => e.getClientRects().length) || null;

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
  return { id: 'custom:' + d.fingerprint, get dataset() { return tr('Your loaded data', '你載入的資料'); }, protocol: d.protocol, custom: true, stats: d.stats, evalUsers: d.evalUsers,
    groups: d.groups, steps: d.steps, truthTailShare: d.truthTailShare, profile: d.profile, runs: [], source: d.source };
}
const trackKey = () => S.track?.id;
const dataTrack = () => S.data ? (S.data.matched || 'custom:' + S.data.fingerprint) : null;   // runs always belong to the loaded data's track
const offTrack = () => !!S.data && trackKey() !== dataTrack();
const trackName = id => id?.startsWith('custom:') ? tr('Your loaded data', '你載入的資料') : T(S.index.find(t => t.id === id)?.dataset || id || '');
const offTrackHTML = () => `<div class="callout"><b>${tr('The loaded data belongs to another track.', '載入的資料屬於另一個評測軌。')}</b> ${tr(`Your data is <b>${esc(trackName(dataTrack()))}</b>, but <b>${esc(trackName(trackKey()))}</b> is selected. Runs, submissions and the Inspector work on the data's own track.`, `你的資料屬於 <b>${esc(trackName(dataTrack()))}</b>，但目前選的是 <b>${esc(trackName(trackKey()))}</b>。執行、提交與逐使用者檢視都要在資料所屬的評測軌上進行。`)} <button class="primary" data-track="${dataTrack()}">${tr(`Switch to ${esc(trackName(dataTrack()))}`, `切換到 ${esc(trackName(dataTrack()))}`)}</button></div>`;
const nameLocal = r => { if (r.local) r.name = r.name.replace(/( \(yours\)|（你的）)$/, '') + tr(' (yours)', '（你的）'); return r; };
const loadMy = async () => { S.my = (await allRuns()).map(nameLocal); };
const PL = p => p === 'time' ? 'A' : p === 'random' ? 'B' : p === 'loo' ? 'C' : tr('pre-split', '已切分');
const runsHere = (withCase = true) => [...(S.track?.runs || []).filter(r => withCase || r.kind !== 'case'), ...S.my.filter(r => r.track === trackKey())];
const findRun = id => runsHere().find(r => r.id === id);
async function setTrack(id) {
  S.trackId = id;
  S.track = id.startsWith('custom:') ? customTrack() : await loadTrack(id);
  $('#track').value = id;
  render();
}
function fillTrackSelect() {
  const opts = S.index.map(t => `<option value="${t.id}">${esc(T(t.dataset))} · ${PL(t.protocol)}${t.internal ? tr(' (internal)', '（內部）') : ''}</option>`);
  if (S.data && !S.data.matched) opts.push(`<option value="custom:${S.data.fingerprint}">${tr('Your loaded data', '你載入的資料')}</option>`);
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
// Validated light palette (dataviz reference, categorical slots 1-3) + neutral grey; see style.css.
const C = { s1: '#257de0', s2: '#f47230', s3: '#00b894', grey: '#98a2b3', grid: '#eaecf0', axis: '#c2c2c2', ink: '#191919', ink2: '#667085', good: '#0aac23', bad: '#dc3c3d' };
const PALETTE = [C.s1, C.s2, C.s3, C.grey];
const KIND_COLOR = { base: C.grey, rerank: C.s3, case: C.s2, upload: C.s1, local: C.s1 };
const kindColor = r => (r.local || r.kind === 'upload') ? C.s1 : KIND_COLOR[r.kind] || C.grey;
const tipAttr = s => `data-tip="${esc(s)}"`;
const legendHTML = items => `<div class="legend">${items.map(([n, c, line]) => `<span><i class="${line ? 'ln' : ''}" style="background:${c}"></i>${esc(n)}</span>`).join('')}</div>`;
function chart({ series = [], points = [], xLabel = '', yLabel = '', xFmt = v => v, yFmt = v => v, xTicks = null, w = 900, h = 320, yZero = false, R = 24, logY = false, front = null, area = false }) {
  const ty = v => (logY ? Math.log10(Math.max(v, 0.5)) : v);
  const all = [...series.flatMap(s => s.pts), ...points.map(p => [p.x, p.y])].filter(p => p[1] != null);
  let x0 = Math.min(...all.map(p => p[0])), x1 = Math.max(...all.map(p => p[0])), y0 = Math.min(...all.map(p => ty(p[1]))), y1 = Math.max(...all.map(p => ty(p[1])));
  if (yZero) y0 = Math.min(0, y0);
  const py = (y1 - y0) * 0.08 || 0.01; y0 -= yZero ? 0 : py; y1 += py;
  const px = (x1 - x0) * 0.04 || 0.5; x0 -= px; x1 += px;
  const L = 58, T = 12, B = 44, Wd = w - L - R, H = h - T - B;
  const X = v => L + (v - x0) / (x1 - x0) * Wd, Y = v => T + (y1 - ty(v)) / (y1 - y0) * H;
  let g = '';
  const yt = logY ? niceTicks(y0, y1).filter(v => Number.isInteger(v)).map(v => 10 ** v) : niceTicks(y0, y1);
  for (const v of yt) g += `<line x1="${L}" x2="${L + Wd}" y1="${Y(v)}" y2="${Y(v)}" stroke="${C.grid}"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${yFmt(v)}</text>`;
  const xs = xTicks || niceTicks(x0, x1, 8);
  for (const v of xs) g += `<text x="${X(v)}" y="${T + H + 18}" text-anchor="middle">${xFmt(v)}</text>`;
  g += `<line x1="${L}" x2="${L + Wd}" y1="${T + H}" y2="${T + H}" stroke="${C.axis}"/>`;
  g += `<text x="${L + Wd / 2}" y="${h - 4}" text-anchor="middle">${esc(xLabel)}</text><text transform="translate(13 ${T + H / 2}) rotate(-90)" text-anchor="middle">${esc(yLabel)}</text>`;
  if (front) { const f = points.filter(p => front.has(p.id)).sort((a, b) => a.x - b.x); if (f.length > 1) g += `<path d="${f.map((p, k) => `${k ? 'L' : 'M'}${X(p.x)},${Y(p.y)}`).join('')}" fill="none" stroke="${C.ink2}" stroke-opacity=".5" stroke-width="1.5" stroke-dasharray="5 4"/>`; }
  // hover columns: one per x tick, listing every series' value there
  if (series.length && xTicks) {
    const step = xs.length > 1 ? (X(xs[1]) - X(xs[0])) : Wd;
    for (const v of xs) {
      const rows = series.filter(s => s.name).map(s => { const p = s.pts.find(q => q[0] === v); return p && p[1] != null ? `${s.name}: ${yFmt2(p[1])}` : null; }).filter(Boolean);
      if (rows.length) g += `<rect class="hit" x="${X(v) - step / 2}" y="${T}" width="${step}" height="${H}" fill="transparent" ${tipAttr(`${xFmt(v)}\n${rows.join('\n')}`)}/>`;
    }
  }
  for (const s of series) {
    const pts = s.pts.filter(p => p[1] != null);
    const d = pts.map((p, k) => `${k ? 'L' : 'M'}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join('');
    if (area && pts.length) g += `<path d="${d}L${X(pts.at(-1)[0]).toFixed(1)},${T + H}L${X(pts[0][0]).toFixed(1)},${T + H}Z" fill="${s.color}" fill-opacity=".10" pointer-events="none"/>`;
    g += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" stroke-linejoin="round" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''} pointer-events="none"/>`;
    if (s.dots) for (const p of pts) g += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="4" fill="${s.color}" stroke="#fff" stroke-width="1.5" pointer-events="none"/>`;
  }
  for (const p of points) g += `<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="${p.r || 5.5}" fill="${p.color}" fill-opacity="${p.ring ? 1 : .85}" stroke="#fff" stroke-width="${p.ring ? 2.5 : 1.5}" ${tipAttr(p.tip || p.label)}/>`;
  // labels: ringed points first, then top to bottom; a label that would overlap a placed one tries the left side, else is dropped (tooltip keeps it)
  const placed = [], hit = (a, b) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
  for (const p of points.filter(q => q.label && q.showLabel !== false).sort((a, b) => (b.ring ? 1 : 0) - (a.ring ? 1 : 0) || b.y - a.y)) {
    const wd = p.label.length * 6.1, cx = X(p.x), cy = Y(p.y);
    const opts = [{ x: cx + 9, y: cy - 16, a: 'start' }, { x: cx - 9 - wd, y: cy - 16, a: 'end' }, { x: cx + 9, y: cy + 2, a: 'start' }, { x: cx - 9 - wd, y: cy + 2, a: 'end' }];
    const o = opts.find(o => o.x > L - 4 && o.x + wd < w - 2 && !placed.some(b => hit({ x: o.x, y: o.y, w: wd, h: 13 }, b)));
    if (!o) continue;
    placed.push({ x: o.x, y: o.y, w: wd, h: 13 });
    g += `<text class="lbl small" x="${o.a === 'start' ? o.x : o.x + wd}" y="${o.y + 10}" text-anchor="${o.a}" pointer-events="none">${esc(p.label)}</text>`;
  }
  return `<svg viewBox="0 0 ${w} ${h}" role="img">${g}</svg>`;
}
const tick = v => String(+v.toPrecision(6));
const yFmt2 = v => Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : v.toFixed(4);
const barPath = (x, y, wd, ht, r = 3) => { r = Math.min(r, wd / 2, ht); return `M${x},${y + ht}V${y + r}Q${x},${y} ${x + r},${y}H${x + wd - r}Q${x + wd},${y} ${x + wd},${y + r}V${y + ht}Z`; };
function bars(groups, labels, { w = 640, h = 260, yFmt = v => v, colors = PALETTE, yLabel = '' } = {}) {
  const max = Math.max(...groups.flatMap(g => g.vals)) * 1.1 || 1, L = 56, T = 10, B = 34, R = 10, Wd = w - L - R, H = h - T - B;
  const gw = Wd / labels.length, bw = Math.min(34, (gw - 14) / groups.length);
  let g = '';
  for (const v of niceTicks(0, max)) { const y = T + H - v / max * H; g += `<line x1="${L}" x2="${L + Wd}" y1="${y}" y2="${y}" stroke="${C.grid}"/><text x="${L - 6}" y="${y + 4}" text-anchor="end">${yFmt(v)}</text>`; }
  g += `<line x1="${L}" x2="${L + Wd}" y1="${T + H}" y2="${T + H}" stroke="${C.axis}"/>`;
  if (yLabel) g += `<text transform="translate(12 ${T + H / 2}) rotate(-90)" text-anchor="middle">${esc(yLabel)}</text>`;
  labels.forEach((lab, j) => {
    g += `<text x="${L + gw * j + gw / 2}" y="${T + H + 18}" text-anchor="middle">${esc(lab)}</text>`;
    const tip = `${lab}\n` + groups.map(s => `${s.name}: ${yFmt(s.vals[j])}`).join('\n');
    g += `<rect class="hit" x="${L + gw * j}" y="${T}" width="${gw}" height="${H}" fill="transparent" ${tipAttr(tip)}/>`;
    groups.forEach((s, k) => { const v = s.vals[j], x = L + gw * j + (gw - bw * groups.length) / 2 + k * bw, y = T + H - v / max * H;
      if (v > 0) g += `<path d="${barPath(x + 1, y, bw - 2, T + H - y)}" fill="${s.color || colors[k % colors.length]}" pointer-events="none"/>`; });
  });
  const leg = groups.length > 1 ? legendHTML(groups.map((s, k) => [s.name, s.color || colors[k % colors.length]])) : '';
  return leg + `<svg viewBox="0 0 ${w} ${h}" role="img">${g}</svg>`;
}
// Horizontal ranked bars with optional 95% interval whiskers. rows: {label, v, lo, hi, color, tip, bold}
function hbars(rows, { w = 640, fmt = v => v.toFixed(4), rowH = 26, labelW = 190, xMax = null } = {}) {
  const max = xMax ?? (Math.max(...rows.map(r => r.hi ?? r.v)) * 1.08 || 1), L = labelW, R = 64, T = 4, B = 22, Wd = w - L - R, h = T + rows.length * rowH + B;
  const X = v => L + v / max * Wd;
  let g = '';
  for (const v of niceTicks(0, max, 5)) g += `<line x1="${X(v)}" x2="${X(v)}" y1="${T}" y2="${h - B}" stroke="${C.grid}"/><text x="${X(v)}" y="${h - 6}" text-anchor="middle">${tick(v)}</text>`;
  rows.forEach((r, k) => {
    const y = T + k * rowH, bh = Math.min(14, rowH - 8), yb = y + (rowH - bh) / 2;
    const lab = r.label.length > 30 ? r.label.slice(0, 29) + '…' : r.label;
    g += `<rect class="hit" x="0" y="${y}" width="${w}" height="${rowH}" fill="transparent" ${tipAttr(r.tip || `${r.label}: ${fmt(r.v)}`)}/>`;
    g += `<text x="${L - 10}" y="${y + rowH / 2 + 4}" text-anchor="end" class="${r.bold ? 'lbl' : ''}" pointer-events="none">${esc(lab)}</text>`;
    g += `<path d="M${L},${yb}H${Math.max(L, X(r.v) - 3)}Q${X(r.v)},${yb} ${X(r.v)},${yb + 3}V${yb + bh - 3}Q${X(r.v)},${yb + bh} ${Math.max(L, X(r.v) - 3)},${yb + bh}H${L}Z" fill="${r.color || C.s1}" pointer-events="none"/>`;
    if (r.lo != null) g += `<path d="M${X(r.lo)},${y + rowH / 2}H${X(r.hi)}M${X(r.lo)},${y + rowH / 2 - 4}v8M${X(r.hi)},${y + rowH / 2 - 4}v8" stroke="${C.ink}" stroke-opacity=".55" stroke-width="1.2" pointer-events="none"/>`;
    g += `<text class="val" x="${X(r.hi ?? r.v) + 6}" y="${y + rowH / 2 + 4}" pointer-events="none">${fmt(r.v)}</text>`;
  });
  g += `<line x1="${L}" x2="${L}" y1="${T}" y2="${h - B}" stroke="${C.axis}"/>`;
  return `<svg viewBox="0 0 ${w} ${h}" role="img">${g}</svg>`;
}
// Dot strip: one row per group, every value a dot, the chosen one highlighted. rows: {label, vals: [{v, tip, on}]}
function strips(rows, { w = 640, rowH = 30, labelW = 120, fmt = v => v.toFixed(4), xLabel = '' } = {}) {
  const vs = rows.flatMap(r => r.vals.map(x => x.v)), lo = Math.min(...vs), hi = Math.max(...vs), pad = (hi - lo) * 0.06 || 0.001;
  const x0 = lo - pad, x1 = hi + pad, L = labelW, R = 20, T = 4, B = 36, Wd = w - L - R, h = T + rows.length * rowH + B, X = v => L + (v - x0) / (x1 - x0) * Wd;
  let g = '';
  for (const v of niceTicks(x0, x1, 6)) g += `<line x1="${X(v)}" x2="${X(v)}" y1="${T}" y2="${h - B}" stroke="${C.grid}"/><text x="${X(v)}" y="${h - B + 16}" text-anchor="middle">${tick(v)}</text>`;
  g += `<text x="${L + Wd / 2}" y="${h - 4}" text-anchor="middle">${esc(xLabel)}</text>`;
  rows.forEach((r, k) => {
    const y = T + k * rowH + rowH / 2;
    g += `<line x1="${L}" x2="${L + Wd}" y1="${y}" y2="${y}" stroke="${C.grid}"/><text x="${L - 10}" y="${y + 4}" text-anchor="end" class="lbl">${esc(r.label)}</text>`;
    for (const x of [...r.vals].sort((a, b) => a.on - b.on)) g += `<circle cx="${X(x.v)}" cy="${y}" r="${x.on ? 6.5 : 4.5}" fill="${x.on ? C.s1 : C.grey}" fill-opacity="${x.on ? 1 : .55}" stroke="#fff" stroke-width="1.5" ${tipAttr(x.tip)}/>`;
  });
  return `<svg viewBox="0 0 ${w} ${h}" role="img">${g}</svg>`;
}
const splitBar = s => { const tot = s.train + s.valid + s.test, seg = [[tr('train', '訓練'), s.train, C.s1], [tr('valid', '驗證'), s.valid, C.s3], [tr('test', '測試'), s.test, C.s2]];
  return `<div class="splitbar">${seg.map(([n, v, c]) => `<div style="flex:${v};background:${c}" ${tipAttr(`${n}: ${v.toLocaleString()} ${tr('interactions', '筆互動')} (${(100 * v / tot).toFixed(1)}%)`)}>${v / tot > 0.07 ? `${n} ${(100 * v / tot).toFixed(0)}%` : ''}</div>`).join('')}</div>` +
    legendHTML(seg.map(([n, v, c]) => [`${n} ${v.toLocaleString()}`, c])); };
// Random sits far to the right (APLT ~0.7) and squeezes every other run into a corner: leave it out of scatter plots, say so.
// accuracy (y) against a second metric (x); x defaults to APLT. Random is left out: it sits far from everything else.
function scatterPts(runs, K, { self = null, xm = 'APLT', ym = 'NDCG' } = {}) {
  const X = `${xm}@${K}`, Y = `${ym}@${K}`;
  const out = runs.filter(r => r.agg[X] != null && r.agg[Y] != null && (r.algo !== 'random' || r.id === self));
  const left = runs.filter(r => r.algo === 'random' && r.id !== self && r.agg[X] != null);
  const pts = out.map(r => ({ id: r.id, x: r.agg[X], y: r.agg[Y], label: r.name, color: r.id === self ? C.s1 : (self && kindColor(r) === C.s1 ? C.grey : kindColor(r)),
    r: r.id === self ? 8 : 5.5, ring: r.id === self || (!self && (r.local || r.kind === 'upload')), tip: `${r.name} (${KIND[r.kind] || esc(r.kind)})\n${Y} ${fmt(ym, r.agg[Y])} · ${X} ${fmt(xm, r.agg[X])}` }));
  const front = pareto(pts, METRICS[xm].higher);
  for (const p of pts) p.showLabel = p.id === self || front.has(p.id);
  const names = left.map(r => `${r.name} (${Y} ${fmt(ym, r.agg[Y])}, ${X} ${fmt(xm, r.agg[X])})`).join(', ');
  const note = left.length ? tr(`${names} is left out of the chart for scale; it is in the table.`, `${names} 為了圖表比例沒有畫出，數字在表格中。`) : '';
  return { pts, front, note };
}
const ciOf = (r, key) => r.perUser?.[key] ? ci(r.perUser[key]) : null;

// tooltip
const tipEl = document.getElementById('tip');
document.addEventListener('mousemove', e => {
  const t = e.target.closest?.('[data-tip]');
  if (!t) { tipEl.classList.remove('on'); return; }
  tipEl.textContent = t.dataset.tip; tipEl.classList.add('on');
  const r = tipEl.getBoundingClientRect(), x = Math.min(e.clientX + 14, innerWidth - r.width - 8), y = e.clientY + 16 + r.height > innerHeight ? e.clientY - r.height - 10 : e.clientY + 16;
  tipEl.style.left = x + 'px'; tipEl.style.top = y + 'px';
});

// ------------------------------------------------------------------------------------------------ front
function renderOverview() {
  const t = S.track; if (!t) return;
  const base = t.runs.filter(r => r.kind === 'base').sort((a, b) => b.agg['NDCG@20'] - a.agg['NDCG@20']);
  const nAlgo = Object.keys(ALGOS).length + Object.keys(RERANKERS).length, st = t.stats || {};
  $('#ovtiles').innerHTML = [
    [tr('Tracks', '評測軌'), S.index.length, S.index.map(x => x.dataset.split(' ')[0] + ' ' + PL(x.protocol)).join(' · ')],
    [tr('Standard metrics', '標準指標'), Object.keys(METRICS).length, tr('at K = 10, 20, 50, each with its source', 'K = 10、20、50，每個都附出處')],
    [tr('Built-in baselines', '內建基準方法'), nAlgo, tr('tuned on valid; run them in your browser', '已在驗證集上調參，可在瀏覽器中執行')],
    [tr('Reference runs', '參考結果'), t.runs?.length ?? 0, `${tr('on ', '')}${T(t.dataset)} · ${PL(t.protocol)}`],
    [tr('Test users', '測試使用者'), (t.evalUsers ?? 0).toLocaleString(), tr(`full ranking over ${(st.items ?? 0).toLocaleString()} items`, `對全部 ${(st.items ?? 0).toLocaleString()} 個品項排序`)],
  ].map(([k, v, s]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${esc(s)}</div></div>`).join('');
  $('#ovsub').textContent = tr(`NDCG@20 on ${T(t.dataset)} (protocol ${PL(t.protocol)}), mean over ${(t.evalUsers ?? 0).toLocaleString()} test users with 95% bootstrap interval.`,
    `${T(t.dataset)}（協定 ${PL(t.protocol)}）上的 NDCG@20：${(t.evalUsers ?? 0).toLocaleString()} 位測試使用者的平均，附 95% bootstrap 信賴區間。`);
  $('#ovbars').innerHTML = base.length ? hbars(base.map((r, k) => { const c = ciOf(r, 'NDCG@20');
    return { label: r.name, v: r.agg['NDCG@20'], lo: c?.[0], hi: c?.[1], color: k === 0 ? C.s1 : C.grey, bold: k === 0, tip: `${r.name}\nNDCG@20 ${fmt('N', r.agg['NDCG@20'])}${c ? `\n${CI()} ${fmt('N', c[0])} – ${fmt('N', c[1])}` : ''}` }; }), { labelW: 110, w: 560 }) : '';
  const dr = t.profile?.drift || [], last = dr.find(d => d.window === 'test');
  $('#ovwhy').innerHTML = last ? tr(`On <b>${esc(t.dataset)}</b>, only <b>${(100 * last.head20_jaccard_vs_T1).toFixed(0)}%</b> of the top-20% most popular items of the first training window are still in the top 20% in the test period (Jaccard), and the rank correlation between overall training popularity and test-period popularity is <b>${last.spearman_vs_trainpop.toFixed(2)}</b>. A random split hides this drift: test interactions come from the same period as training. That is why the official ranking uses the time-based protocol A.`,
    `在 <b>${esc(t.dataset)}</b> 上，第一個訓練時間窗中前 20% 熱門的品項，到了測試期只有 <b>${(100 * last.head20_jaccard_vs_T1).toFixed(0)}%</b> 仍在前 20%（Jaccard）；整體訓練熱門度與測試期熱門度的等級相關為 <b>${last.spearman_vs_trainpop.toFixed(2)}</b>。隨機切分會掩蓋這種漂移，因為測試互動和訓練資料來自同一段時間。所以官方排名採用時間切分的協定 A。`) : '';
  $('#ovchart').innerHTML = dr.length ? driftChart(dr, 560, 270) : '';
  const sc = scatterPts(t.runs || [], 20);
  $('#ovscatter').innerHTML = sc.pts.length ? legendHTML(LEG()) + chart({ points: sc.pts, front: sc.front, xLabel: tr('APLT@20 (share of long-tail items) →', 'APLT@20（長尾品項占比）→'), yLabel: 'NDCG@20', w: 720, h: 330, R: 150, xFmt: v => v.toFixed(2), yFmt: v => v.toFixed(3) }) + `<p class="foot">${tr('Labelled: runs on the Pareto front (dashed). ', '有標名稱的是 Pareto 前緣（虛線）上的執行。')}${esc(sc.note)}</p>` : '';
  $('#ovtable').innerHTML = `<table class="t"><tr><th>${tr('Baseline', '基準方法')}</th><th>NDCG@20</th><th>Recall@20</th><th>APLT@20</th><th>Cov@20</th></tr>${base.map(r =>
    `<tr><td><span class="swatch" style="background:${C.grey}"></span>${esc(r.name)}</td><td>${fmt('N', r.agg['NDCG@20'])}</td><td>${fmt('R', r.agg['Recall@20'])}</td><td>${fmt('A', r.agg['APLT@20'])}</td><td>${fmt('C', r.agg['Coverage@20'])}</td></tr>`).join('')}</table>`;
}
const driftChart = (dr, w = 760, h = 300) => { const n1 = tr('top-20% overlap with T1', '與 T1 的前 20% 重疊率'), n2 = tr('Spearman vs train popularity', '與訓練熱門度的 Spearman 相關');
  return legendHTML([[n1, C.s1, 1], [n2, C.s2, 1]]) + chart({ series: [
    { name: n1, color: C.s1, dots: true, pts: dr.map((d, k) => [k + 1, d.head20_jaccard_vs_T1]) },
    { name: n2, color: C.s2, dots: true, pts: dr.map((d, k) => [k + 1, d.spearman_vs_trainpop]) }],
    xTicks: dr.map((_, k) => k + 1), xFmt: v => dr[v - 1]?.window ?? '', xLabel: tr('time window (equal-size training windows, then valid, test)', '時間窗（等大小的訓練時間窗，接著是驗證期、測試期）'), yLabel: tr('value', '數值'), w, h, yFmt: v => v.toFixed(1) }); };
function profileCards(s, t, profile) {
  const tiles = [[tr('Users', '使用者'), s.users.toLocaleString()], [tr('Items', '品項'), s.items.toLocaleString()], [tr('Interactions', '互動數'), (s.train + s.valid + s.test).toLocaleString()], [tr('Test users', '測試使用者'), (t.evalUsers ?? s.test_users).toLocaleString()],
    [tr('Density', '密度'), (100 * s.density).toFixed(2) + '%'], [tr('Popularity Gini', '熱門度 Gini'), s.item_pop_gini.toFixed(3)]];
  const curve = profile?.popCurve;
  return `<div class="tiles">${tiles.map(([k, v]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('')}</div>
    <div class="grid2">
      <div class="card"><h3>${tr('Split composition', '切分組成')}</h3><p class="sub">${s.time_start} → ${s.time_end} · ${tr(`train ends ${s.cut_train} · valid ends ${s.cut_valid}`, `訓練集到 ${s.cut_train} · 驗證集到 ${s.cut_valid}`)}</p>${splitBar(s)}
        <details class="more"><summary>${tr('All split statistics', '完整切分統計')}</summary>${statsTable(s, t)}</details></div>
      ${curve ? `<div class="card"><h3>${tr('Long tail', '長尾')}</h3><p class="sub">${tr(`Items ranked by training popularity, log scale. ${profile.longTailItems.toLocaleString()} of ${s.items.toLocaleString()} items are long tail (outside the items making up 80% of training interactions; Abdollahpouri et al. 2019).`, `品項依訓練熱門度排序，對數刻度。${s.items.toLocaleString()} 個品項中有 ${profile.longTailItems.toLocaleString()} 個是長尾（不在占訓練互動 80% 的熱門品項內；Abdollahpouri et al. 2019）。`)}</p>
        <div class="chartbox">${chart({ series: [{ color: C.s1, pts: curve.map(([j, c]) => [j + 1, c]) }], area: true, xLabel: tr('item rank', '品項排名'), yLabel: tr('interactions', '互動數'), logY: true, w: 560, h: 240, yFmt: v => v >= 1000 ? (v / 1000) + 'k' : v })}</div></div>` : '<div></div>'}
    </div>
    <div class="card"><h3>${tr('Popularity drift', '熱門度漂移')}</h3><p class="sub">${tr("Equal-size windows over the training data (T1…T10), then valid and test. Overlap = Jaccard of each window's top-20% items with T1's; Spearman = rank correlation between the window's item counts and the overall training counts (items already seen).", '把訓練資料切成等大小的時間窗（T1…T10），接著是驗證期與測試期。重疊率 = 每個時間窗前 20% 品項與 T1 前 20% 品項的 Jaccard；Spearman = 該時間窗品項次數與整體訓練次數的等級相關（只計已出現過的品項）。')}</p>
      <div class="chartbox">${driftChart(profile.drift, 900, 280)}</div><details class="more"><summary>${tr('Drift table', '漂移明細表')}</summary>${driftTable(profile.drift)}</details></div>`;
}

function renderBenchmarks() {
  $('#tracklist').innerHTML = S.index.map(t => `<button class="trackcard ${t.id === S.trackId ? 'on' : ''}" data-track="${t.id}"><b>${esc(T(t.dataset))}</b><span>${PROTO[t.protocol]}</span><small>${tr(`${t.runs} reference runs`, `${t.runs} 個參考結果`)}${t.internal ? tr(' · internal', ' · 內部') : ''}</small></button>`).join('');
  const t = S.track; if (!t || t.custom) { $('#trackdetail').innerHTML = t ? `<p class="note">${tr('Your loaded data has no reference runs; see the Data page for its profile.', '你載入的資料沒有參考結果；資料概況請看「1 · 資料」頁。')}</p>` : ''; return; }
  const s = t.stats;
  const tuned = t.runs.filter(r => r.kind === 'base' && r.tuning?.length > 1);
  $('#trackdetail').innerHTML = `
    <h3>${esc(T(t.dataset))} · ${PROTO[t.protocol]}</h3>
    ${t.internal ? `<p class="warn">${tr('Internal track:', '內部評測軌：')} ${esc(T(t.license))}</p>` : `<p class="note">${tr('Data:', '資料：')} <a href="${t.url}" target="_blank" rel="noopener">${esc(t.url)}</a> · ${esc(T(t.license))}</p>`}
    ${profileCards(s, t, t.profile)}
    ${tuned.length ? `<div class="card" style="margin-top:1rem"><h3>${tr('Hyper-parameter search on valid', '在驗證集上的超參數搜尋')}</h3><p class="sub">${tr("Every grid point's NDCG@20 on valid (fit on train); the blue dot is the setting chosen for the reference run. Hover a dot for its parameters.", '每個網格點在驗證集上的 NDCG@20（在訓練集上擬合）；藍點是參考結果採用的設定。滑鼠移到點上可看參數。')}</p>
      <div class="chartbox">${strips(tuned.map(r => ({ label: r.name, vals: r.tuning.map(g => ({ v: g.valid, on: JSON.stringify(g.params) === JSON.stringify(r.params),
        tip: `${r.name}\n${Object.entries(g.params).filter(([p]) => p !== 'seed').map(([p, v]) => `${p}=${v}`).join(', ')}\n${tr('valid', '驗證集')} NDCG@20 ${g.valid.toFixed(4)}` })) })), { w: 900, xLabel: tr('NDCG@20 on valid', '驗證集上的 NDCG@20') })}</div></div>` : ''}
    <div class="panel"><h3>${tr('Rules', '規則')}</h3><p style="margin:0">${protocolText(t.protocol)} ${tr('Model selection for the reference runs:', '參考結果的模型選擇：')} ${esc(T(t.selection))}${tr(`. Built ${t.built}.`, `。建置日期 ${t.built}。`)}</p></div>`;
}
function statsTable(s, t) {
  const rows = [[tr('users', '使用者'), s.users], [tr('items', '品項'), s.items], [tr('train / valid / test interactions', '訓練／驗證／測試互動數'), `${s.train.toLocaleString()} / ${s.valid.toLocaleString()} / ${s.test.toLocaleString()}`],
    [tr('evaluation users (test)', '評測使用者（測試）'), t.evalUsers ?? s.test_users], [tr('density of train', '訓練集密度'), (100 * s.density).toFixed(2) + '%'], [tr('time span', '時間範圍'), `${s.time_start} → ${s.time_end}`],
    [tr('train ends / valid ends', '訓練集結束／驗證集結束'), `${s.cut_train} / ${s.cut_valid}`], [tr('Gini of item popularity (train)', '品項熱門度 Gini（訓練集）'), s.item_pop_gini.toFixed(3)], [tr('share of train on top-20% items', '前 20% 品項占訓練互動的比例'), (100 * s.head20_share_of_train).toFixed(1) + '%']];
  if (s.raw_interactions) rows.unshift([tr('raw interactions → after dedupe and 10-core', '原始互動數 → 去重與 10-core 過濾後'), `${s.raw_interactions.toLocaleString()} → ${s.after_kcore.toLocaleString()}`]);
  return `<table class="t txt">${rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('')}</table>`;
}
const driftTable = d => `<table class="t"><tr><th>${tr('window', '時間窗')}</th><th>${tr('from', '起')}</th><th>${tr('to', '迄')}</th><th>${tr('interactions', '互動數')}</th><th>${tr('top-20% overlap with T1', '與 T1 的前 20% 重疊率')}</th><th>${tr('Spearman vs train popularity', '與訓練熱門度的 Spearman 相關')}</th></tr>${d.map(r =>
  `<tr><td>${r.window}</td><td>${r.start}</td><td>${r.end}</td><td>${r.interactions.toLocaleString()}</td><td>${r.head20_jaccard_vs_T1.toFixed(3)}</td><td>${r.spearman_vs_trainpop.toFixed(3)}</td></tr>`).join('')}</table>`;
const protocolText = p => p === 'time' ? tr('Duplicates (user, item) keep the earliest; iterative 10-core on users and items; train = interactions up to the 80% timestamp quantile, valid up to the 90% quantile, test after; valid and test keep only users and items seen in train. Fit on train to tune, refit on train + valid for test; mask every train + valid item of the user; rank all items.',
    '重複的（使用者, 品項）只保留最早一筆；對使用者與品項反覆做 10-core 過濾；訓練集 = 時間戳 80% 分位數以前的互動，驗證集到 90% 分位數，之後為測試集；驗證集與測試集只保留訓練集中出現過的使用者與品項。在訓練集上擬合以調參，測試時在訓練集＋驗證集上重新擬合；排除使用者所有訓練＋驗證品項；對所有品項排序。')
  : p === 'random' ? tr('Same filtering as A, then a seeded shuffle (mulberry32, seed 2020) and an 80/10/10 cut by position. Comparable with papers that use random splits, but future interactions leak into training.',
    '過濾方式與 A 相同，接著用固定種子洗牌（mulberry32，seed 2020），依位置切成 80/10/10。可和使用隨機切分的論文比較，但未來的互動會洩漏進訓練資料。')
  : p === 'loo' ? tr('Same filtering as A, then for each user, in time order: the last interaction is test, the one before is valid, the rest is train (ties keep file order); valid and test keep only users and items seen in train. The usual protocol of sequential recommendation papers. Each user is cut at a different time, so another user\'s later interactions can be in training.',
    '過濾方式與 A 相同，接著對每位使用者依時間排序：最後一筆是測試、前一筆是驗證、其餘是訓練（同時間依檔案順序）；驗證與測試只保留訓練中出現過的使用者與品項。這是序列推薦論文常用的協定。每位使用者的切點時間不同，所以其他使用者較晚的互動可能出現在訓練資料中。') : '';

function renderLeaderboard() {
  const t = S.track; if (!t) return;
  const K = $('#lbk').value, cols = COLS[$('#lbcols').value].map(m => `${m}@${K}`), showCase = $('#lbcase').checked;
  const runs = runsHere().filter(r => showCase || r.kind !== 'case');
  const sm = S.sort.key.split('@')[0], key = cols.includes(`${sm}@${K}`) ? `${sm}@${K}` : `NDCG@${K}`;   // changing K keeps the metric
  if (key !== S.sort.key) S.sort = { key, dir: key.startsWith(sm + '@') ? S.sort.dir : -1 };
  const sgn = (METRICS[key.split('@')[0]].higher ? 1 : -1) * (S.sort.dir === -1 ? 1 : -1);
  runs.sort((a, b) => { const x = a.agg[key], y = b.agg[key]; return x == null ? (y == null ? 0 : 1) : y == null ? -1 : (y - x) * sgn; });   // runs without this metric always last
  $('#lblead').innerHTML = t.custom ? tr('Your loaded data: only your own runs are listed.', '你載入的資料：只列出你自己的執行。') :
    tr(`${esc(T(t.dataset))} · ${PROTO[t.protocol]} · ${t.evalUsers.toLocaleString()} test users · full ranking over ${t.stats.items.toLocaleString()} items. Baselines tuned on valid (${esc(t.selection)}).`,
      `${esc(T(t.dataset))} · ${PROTO[t.protocol]} · ${t.evalUsers.toLocaleString()} 位測試使用者 · 對全部 ${t.stats.items.toLocaleString()} 個品項排序。基準方法在驗證集上調參（${esc(T(t.selection))}）。`);
  const head = `<tr><th>#</th><th>${tr('Method', '方法')}</th><th>${tr('type', '類型')}</th>${cols.map(c => `<th class="sortable ${c === key ? 'sorted' : ''}" data-sort="${c}" title="${esc(mdef(c.split('@')[0]))}">${c}${METRICS[c.split('@')[0]].higher ? ' ↓' : ' ↑'}</th>`).join('')}<th>${tr('train time', '訓練時間')}</th></tr>`;
  const body = runs.map((r, k) => {
    const ciTxt = r.perUser[key] ? (() => { const [lo, hi] = ci(r.perUser[key]); return `<small> ±${((hi - lo) / 2).toFixed(4)}</small>`; })() : '';
    return `<tr class="${r.kind}"><td>${k + 1}</td><td title="${esc(T(r.source || ''))}">${esc(r.name)}${r.params && r.kind !== 'case' ? `<div class="sub">${esc(Object.entries(r.params).filter(([p]) => p !== 'seed').map(([p, v]) => `${p}=${v}`).join(', '))}</div>` : ''}</td>
      <td><span class="kind ${r.kind}">${KIND[r.kind] || esc(r.kind)}</span></td>${cols.map(c => `<td>${fmt(c, r.agg[c])}${c === key ? ciTxt : ''}</td>`).join('')}<td>${r.fitSec != null ? r.fitSec.toFixed(1) + ' s' : '—'}</td></tr>`;
  }).join('');
  $('#lbtable').innerHTML = `<table class="t lb">${head}${body}</table>`;
  const m = key.split('@')[0], hi = METRICS[m].higher;
  $('#lbcharttitle').textContent = `${key} · ${hi ? '▲ high' : '▼ low'}`;
  $('#lbchart').innerHTML = legendHTML([...LEG(), [tr('yours', '你的'), C.s1]]) + hbars(runs.filter(r => r.agg[key] != null).map(r => { const c = ciOf(r, key);
    return { label: r.name, v: r.agg[key], lo: c?.[0], hi: c?.[1], color: kindColor(r), tip: `${r.name} (${KIND[r.kind] || esc(r.kind)})\n${key} ${fmt(m, r.agg[key])}${c ? `\n${CI()} ${fmt(m, c[0])} – ${fmt(m, c[1])}` : ''}` }; }),
    { w: 760, rowH: 22, labelW: 230, fmt: v => fmt(m, v) });
  // the scatter follows the sorted metric: an accuracy metric goes on y (against APLT), any other metric goes on x (against NDCG)
  const acc = METRICS[m].group === 'Accuracy', xm = acc ? 'APLT' : m, ym = acc ? m : 'NDCG', xhi = METRICS[xm].higher;
  const sc = scatterPts(runs, K, { xm, ym });
  $('#lbscattertitle').textContent = tr(`${ym} vs ${xm}`, `${ym} vs ${xm}`);
  $('#lbscattersub').textContent = tr(`${ym}@${K} against ${xm}@${K} (${xhi ? 'higher' : 'lower'} is better, so the best corner is top-${xhi ? 'right' : 'left'}). Follows the sorted column. Dashed: Pareto front.`,
    `${ym}@${K} 對 ${xm}@${K}（${xm} ${xhi ? '越高越好' : '越低越好'}，所以最好的位置在${xhi ? '右' : '左'}上角）。跟著排序的欄位變。虛線：Pareto 前緣。`);
  $('#lbscatter').innerHTML = sc.pts.length ? chart({ points: sc.pts, front: sc.front, xLabel: `${xm}@${K} ${xhi ? '→' : '← ' + tr('better', '較好')}`, yLabel: `${ym}@${K}`, w: 520, h: 400, R: 130,
    xFmt: v => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2)), yFmt: v => v.toFixed(3) }) + `<p class="foot">${tr('Labelled: Pareto front. ', '有標名稱的是 Pareto 前緣上的執行。')}${esc(sc.note)}</p>` : '';
  $('#lbfoot').innerHTML = `${t.custom ? '' : tr("Course-project entries are the project's own lists (MF / LightGCN backbones, seed 0), scored by this engine; they were not tuned by the platform. ", '課程專題的結果是專題自己產生的清單（MF／LightGCN 骨幹，seed 0），由本引擎評分；平台沒有替它們調參。')}${tr('Train time is measured on the build machine (Node, one thread) for built-in runs.', '內建方法的訓練時間是在建置機器上量測的（Node，單執行緒）。')}`;
}

function renderMetrics() {
  const groups = {};
  for (const [k, m] of Object.entries(METRICS)) (groups[m.group] ||= []).push([k, m]);
  $('#metrictable').innerHTML = Object.entries(groups).map(([g, ms]) => `<h4>${tr(g, GROUP_ZH[g] || g)}</h4><div class="tablewrap"><table class="t txt"><tr><th>${tr('metric', '指標')}</th><th>${tr('better', '方向')}</th><th>${tr('definition', '定義')}</th><th>${tr('source', '出處')}</th></tr>${ms.map(([k, m]) =>
    `<tr><td><b>${k}@K</b></td><td>${m.higher ? '▲ high' : '▼ low'}</td><td>${esc(mdef(k))}</td><td>${esc(tr(m.src, srcZh(m.src)))}</td></tr>`).join('')}</table></div>`).join('') +
    `<p class="foot">${tr('Per-user metrics are averaged over test users; Coverage, Gini and Personalization are computed over all lists at once. Long tail Γ: items outside the most popular items that together account for 80% of training interactions. Novelty of items never seen in training is 0. ILD (intra-list diversity) is not offered because it needs item features that not every dataset has.', '逐使用者的指標對測試使用者取平均；Coverage、Gini 與 Personalization 則一次對所有清單計算。長尾 Γ：合計占訓練互動 80% 的熱門品項以外的品項。訓練中從未出現的品項 Novelty 為 0。不提供 ILD（清單內多樣性），因為它需要不是每個資料集都有的品項特徵。')}</p>`;
  $('#protocols').innerHTML = ['time', 'random', 'loo'].map(p => `<p><b>${PROTO[p]}${tr('.', '。')}</b> ${protocolText(p)}</p>`).join('') +
    `<p><b>${tr('Tracks with time steps.', '有時間步的評測軌。')}</b> ${tr("For every run the report also computes the same metrics on each of 12 equal-length periods of the test window (a static list, scored against each period's interactions), to show how accuracy changes as popularity moves.", '每個執行的報表也會把測試期等分成 12 段，在每一段上計算相同的指標（同一份靜態清單，對該段的互動評分），呈現熱門度移動時準確度如何變化。')}</p>`;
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
  $('#datainfo').innerHTML = `<p class="note">${tr('Reading and splitting…', '讀取與切分中…')}</p>`;
  try {
    const files = await readFiles(fileList), t0 = performance.now();
    const d = await call({ type: 'load', files, protocol: $('#protocol').value, format: $('#format').value });
    d.ms = performance.now() - t0;
    const m = S.index.find(t => t.fingerprint === d.fingerprint && (t.protocol === d.protocol || d.protocol === 'presplit'));
    d.matched = m?.id || null;
    S.data = d; S.session.clear(); S.inRow = 0; S.inSel = null; S.inOrder = null; S.outA = S.outS = null;
    fillTrackSelect();
    await setTrack(d.matched || 'custom:' + d.fingerprint);
    renderData();
    toast(d.matched ? tr(`Matches the reference track ${m.dataset} (${PL(m.protocol)})`, `與參考評測軌 ${m.dataset}（${PL(m.protocol)}）相符`) : tr('Loaded as your own data (no reference track matches)', '已載入為你自己的資料（沒有相符的參考評測軌）'));
  } catch (e) { $('#datainfo').innerHTML = `<p class="err">${esc(trMsg(e.message))}</p>`; }
}
function renderData() {
  const d = S.data; if (!d) { $('#datainfo').innerHTML = ''; return; }
  const ref = d.matched && S.index.find(t => t.id === d.matched);
  const cs = ref?.checksum ? (ref.checksum === d.checksum ? `<span class="pos">${tr('✓ identical to the official split', '✓ 與官方切分完全相同')}</span>` : `<span class="neg">${tr('✗ differs from the official checksum', '✗ 與官方檢查碼不同')}</span>`) : '';
  $('#datainfo').innerHTML = `
    <div class="panel"><p style="margin-top:0"><b>${esc(trMsg(d.source))}</b> · ${PROTO[d.protocol]} · ${tr(`read and split in ${(d.ms / 1000).toFixed(1)} s`, `讀取與切分耗時 ${(d.ms / 1000).toFixed(1)} 秒`)}</p>
    <p>${tr('Split checksum (SHA-256):', '切分檢查碼（SHA-256）：')} <code class="hash">${d.checksum}</code> ${cs}</p>
    <p style="margin-bottom:0">${d.matched ? tr(`This split has the same sizes as the reference track <b>${esc(ref.dataset)} · ${PL(ref.protocol)}</b>, so your runs are compared user-by-user with its reference runs.`, `這個切分與參考評測軌 <b>${esc(ref.dataset)} · ${PL(ref.protocol)}</b> 大小相同，你的執行會和它的參考結果逐使用者比較。`) : tr('No reference track has these sizes: your runs are compared with the built-in baselines you run on this data.', '沒有大小相同的參考評測軌：你的執行只會和你在這份資料上執行的內建基準方法比較。')}
    ${d.hasNames ? tr(' Item titles found and shown in the Inspector.', '已找到品項名稱，會顯示在逐使用者檢視中。') : ''}</p></div>
    ${profileCards(d.stats, d, d.profile)}`;
  renderRunNeeds();
}

// ------------------------------------------------------------------------------------------------ workspace: run / submit
function renderRunNeeds() {
  if (offTrack()) { $('#runneeds').innerHTML = offTrackHTML(); $('#a_go').disabled = $('#s_go').disabled = true; return; }
  const ok = !!S.data;
  $('#runneeds').innerHTML = ok ? tr(`Data: <b>${esc(trMsg(S.data.source))}</b> · ${S.data.evalUsers.toLocaleString()} test users${S.data.matched ? ` · track ${esc(T(S.track.dataset))}` : ''}.`, `資料：<b>${esc(trMsg(S.data.source))}</b> · ${S.data.evalUsers.toLocaleString()} 位測試使用者${S.data.matched ? ` · 評測軌 ${esc(T(S.track.dataset))}` : ''}。`) :
    `<div class="callout"><b>${tr('Load a dataset first.', '請先載入資料集。')}</b> ${tr('Scoring needs the split to check ids and mask training items.', '評分需要切分資料來檢查 id 並排除訓練品項。')} <button class="primary" data-go="back:data">${tr('Go to 1 · Data', '前往 1 · 資料')}</button> <a href="#" data-guide="g-data">${tr('where to get the file', '到哪裡取得檔案')}</a></div>`;
  $('#a_go').disabled = !ok || S.busy; $('#s_go').disabled = !ok || !S.subText || S.busy;
}
function renderAlgoForm() {
  const id = $('#a_algo').value, A = ALGOS[id], ref = S.track?.runs?.find(r => r.id === id), key = `${id}|${trackKey()}`;
  const typed = key === S.formKey ? Object.fromEntries($$('#a_params [data-p]').map(i => [i.dataset.p, i.value])) : {};   // keep what the user typed across re-renders
  const vals = { ...defaults(A.params), ...(ref?.params || {}), ...typed }; S.formKey = key;
  $('#a_params').innerHTML = A.params.map(p => `<label>${p.key} <input data-p="${p.key}" type="number" step="any" value="${vals[p.key]}"></label>`).join('') +
    (ref ? `<div class="hint">${tr('prefilled with the values tuned on valid for this track', '已預填這個評測軌在驗證集上調好的值')}</div>` : '');
  // how long to expect: the last run of this algorithm in this browser, else a note for the algorithms that train a model
  const last = S.my.filter(r => r.track === trackKey() && r.algo === id && r.fitSec != null).reduce((x, r) => (!x || r.created > x.created ? r : x), null);
  $('#a_eta').innerHTML = last ? tr(`Last time in this browser: training took ${last.fitSec.toFixed(1)} s.`, `上次在這個瀏覽器：訓練花了 ${last.fitSec.toFixed(1)} 秒。`)
    : SLOW.has(id) ? tr('Trains a model in your browser: on MovieLens-1M this can take tens of seconds, depending on your computer. The remaining time is shown while it runs.', '會在你的瀏覽器裡訓練模型：在 MovieLens-1M 上可能需要數十秒，視電腦而定。執行時會顯示預估剩餘時間。') : '';
  const c = cardFor(id, A.card);
  $('#a_card').innerHTML = `<details open class="card2"><summary>${tr(`About ${esc(A.name)}`, `關於 ${esc(A.name)}`)}</summary><p>${esc(c.idea)}</p><p class="note">${esc(c.role)}</p>
    <p><b>${tr('By design, strengths:', '設計上的優點：')}</b> ${c.strengths.map(esc).join(tr('; ', '；'))}${tr('.', '。')}<br><b>${tr('By design, weaknesses:', '設計上的弱點：')}</b> ${c.weaknesses.map(esc).join(tr('; ', '；'))}${tr('.', '。')}<br><b>${tr('Cost:', '計算成本：')}</b> ${esc(c.cost)}</p>
    ${c.refs.length ? `<p class="foot">${c.refs.map(esc).join('<br>')}</p>` : ''}</details>`;
}
async function runBuiltin() {
  const algo = $('#a_algo').value, A = ALGOS[algo];
  if (A.maxItems && S.data.stats.items > A.maxItems) { toast(tr(`${A.name} is offered only up to ${A.maxItems} items`, `${A.name} 只在 ${A.maxItems} 個品項以內提供`)); return; }
  const params = Object.fromEntries($$('#a_params [data-p]').map(i => [i.dataset.p, Number(i.value)]));
  const rr = $('#a_rr').value, lam = Number($('#a_lam').value);
  const spec = { algo, params, rerank: rr ? { id: rr, params: { lambda: lam } } : null };
  const runId = `local:${algo}${rr ? '+' + rr + '@' + lam : ''}:${Date.now().toString(36)}`;
  S.busy = true; S.outA = null; $('#a_go').disabled = $('#s_go').disabled = true; $('#a_out').innerHTML = `<div class="progress"><div></div></div><p class="note" id="a_phase">${tr('starting…', '啟動中…')}</p>`;
  try {
    const t0 = { fit: performance.now() };   // remaining time of the current phase, from its own pace so far
    const r = await call({ type: 'run', spec, runId }, p => {
      t0[p.phase] ??= performance.now();
      const ph = $('#a_phase'), bar = $('#a_out .progress div'); if (!ph || !bar) return;
      const el = (performance.now() - t0[p.phase]) / 1000, left = p.f > 0.02 && el > 2 ? el * (1 - p.f) / p.f : null;
      ph.textContent = `${PHASE(p.phase)} ${(100 * p.f).toFixed(0)}%` + (left != null && p.f < 1 ? tr(` · about ${Math.max(1, Math.round(left))} s left`, ` · 約剩 ${Math.max(1, Math.round(left))} 秒`) : '');
      bar.style.width = `${p.phase === 'fit' ? 70 * p.f : 70 + 30 * p.f}%`; });
    const run = { id: runId, name: `${A.name}${rr ? ` + ${RERANKERS[rr].name} λ=${lam}` : ''}${tr(' (yours)', '（你的）')}`, kind: rr ? 'rerank' : 'base', local: true, algo, params, rerank: spec.rerank,
      track: dataTrack(), created: new Date().toISOString(), source: 'built-in algorithm run in this browser', ...r };
    await addRun(run); S.session.add(runId); S.inSel?.add(runId); renderAlgoForm();
    S.outA = () => `<p class="pos">${tr('Done:', '完成：')} NDCG@20 ${fmt('N', r.agg['NDCG@20'])} · APLT@20 ${fmt('A', r.agg['APLT@20'])} · ${tr('training', '訓練')} ${r.fitSec.toFixed(1)} s · ${r.msPerUser.toFixed(2)} ms/${tr('user', '使用者')}</p><button data-report="${runId}">${tr('Open report →', '開啟報表 →')}</button>`;
    $('#a_out').innerHTML = S.outA();
  } catch (e) { S.outA = () => `<p class="err">${esc(trMsg(e.message))}</p>`; $('#a_out').innerHTML = S.outA(); }
  S.busy = false; renderRunNeeds();
}
async function submitLists() {
  const name = $('#s_name').value.trim() || tr('My method', '我的方法'), runId = `upload:${Date.now().toString(36)}`;
  S.busy = true; S.outS = null; $('#a_go').disabled = $('#s_go').disabled = true; $('#s_out').innerHTML = `<p class="note">${tr('Checking and scoring…', '檢查與評分中…')}</p>`;
  try {
    const r = await call({ type: 'submit', text: S.subText, runId });
    if (r.errors) { S.outS = () => `<p class="err">${tr('The file was not scored:', '檔案沒有被評分：')}</p><ul class="errs">${r.errors.map(e => `<li>${esc(trMsg(e))}</li>`).join('')}</ul>`; $('#s_out').innerHTML = S.outS(); return; }
    const t = Number($('#s_time').value);
    const run = { id: runId, name, kind: 'upload', track: dataTrack(), created: new Date().toISOString(), url: $('#s_url').value.trim(), desc: $('#s_desc').value.trim(),
      paramsText: $('#s_params').value.trim(), tunedOnValid: $('#s_valid').checked, fitSec: t > 0 ? t : null, declaredCost: true,
      source: $('#s_valid').checked ? 'submitted lists, declared tuned on valid only' : 'submitted lists, tuning not declared', ...r };
    await addRun(run); S.session.add(runId); S.inSel?.add(runId);
    S.outS = () => `${r.warnings.map(w => `<p class="note">${esc(trMsg(w))}</p>`).join('')}<p class="pos">${tr('Scored:', '評分完成：')} NDCG@20 ${fmt('N', r.agg['NDCG@20'])} · Recall@20 ${fmt('R', r.agg['Recall@20'])} · APLT@20 ${fmt('A', r.agg['APLT@20'])}</p><button data-report="${runId}">${tr('Open report →', '開啟報表 →')}</button>`;
    $('#s_out').innerHTML = S.outS();
  } catch (e) { S.outS = () => `<p class="err">${esc(trMsg(e.message))}</p>`; $('#s_out').innerHTML = S.outS(); }
  finally { S.busy = false; renderRunNeeds(); }
}
async function addRun(run) { await saveRun(run); await loadMy(); }

// ------------------------------------------------------------------------------------------------ workspace: runs
function renderRuns() {
  const runs = runsHere();
  $('#r_hint').textContent = tr(`${S.my.filter(r => r.track === trackKey()).length} of your runs on this track · ${S.my.length} in total`, `本評測軌上有 ${S.my.filter(r => r.track === trackKey()).length} 個你的執行 · 共 ${S.my.length} 個`);
  $('#runchart').innerHTML = runs.length ? hbars([...runs].sort((a, b) => b.agg['NDCG@20'] - a.agg['NDCG@20']).map(r => { const c = ciOf(r, 'NDCG@20');
    return { label: r.name, v: r.agg['NDCG@20'], lo: c?.[0], hi: c?.[1], color: kindColor(r), bold: !!r.created, tip: `${r.name} (${KIND[r.kind] || esc(r.kind)})\nNDCG@20 ${fmt('N', r.agg['NDCG@20'])}` }; }), { w: 1000, rowH: 22, labelW: 260 }) : `<p class="note">${tr('No runs yet.', '還沒有任何執行。')}</p>`;
  $('#runtable').innerHTML = `<table class="t"><tr><th>${tr('Method', '方法')}</th><th>${tr('type', '類型')}</th><th>NDCG@20</th><th>Recall@20</th><th>APLT@20</th><th>Coverage@20</th><th>${tr('added', '新增日期')}</th><th></th></tr>${runs.map(r =>
    `<tr class="${r.kind}"><td>${esc(r.name)}${r.url ? ` <a href="${esc(r.url)}" target="_blank" rel="noopener">↗</a>` : ''}</td><td><span class="kind ${r.kind}">${KIND[r.kind] || esc(r.kind)}</span></td><td>${fmt('N', r.agg['NDCG@20'])}</td><td>${fmt('R', r.agg['Recall@20'])}</td>
     <td>${fmt('A', r.agg['APLT@20'])}</td><td>${fmt('C', r.agg['Coverage@20'])}</td><td>${r.created ? r.created.slice(0, 10) : tr('reference', '參考')}</td>
     <td><button data-report="${r.id}">${tr('report', '報表')}</button>${r.created ? ` <button data-del="${r.id}" title="${tr('delete from this browser', '從這個瀏覽器刪除')}">✕</button>` : ''}</td></tr>`).join('')}</table>`;
}

// ------------------------------------------------------------------------------------------------ workspace: report
function renderReport() {
  const runs = runsHere(), sel = $('#rp_run');
  const cur = sel.value && runs.some(r => r.id === sel.value) ? sel.value : (S.my.filter(r => r.track === trackKey()).reduce((x, r) => (!x || r.created > x.created ? r : x), null)?.id || runs[0]?.id);
  sel.innerHTML = runs.map(r => `<option value="${r.id}">${esc(r.name)} · ${KIND[r.kind] || esc(r.kind)}</option>`).join('');
  if (cur) sel.value = cur;
  const A = findRun(cur), t = S.track;
  if (!A) { S.lastReport = null; $('#rp_body').innerHTML = `<div class="callout"><b>${tr('No runs on this track yet.', '這個評測軌還沒有任何執行。')}</b> ${tr('Run a built-in baseline or upload your lists first.', '請先執行內建基準方法或上傳你的清單。')} <button class="primary" data-go="back:run">${tr('Go to 2 · Run / submit', '前往 2 · 執行／提交')}</button></div>`; return; }
  const test = $('#rp_test').value, refs = runsHere(false).filter(r => r.id !== A.id);
  const platform = (t.runs || []).filter(r => r.kind !== 'case' && r.id !== A.id);   // prefer the platform's tuned baselines
  // one Holm family for the whole report: the comparison table below, which the strengths and weaknesses list reads
  const others = refs.filter(r => r.kind === 'base' || r.kind === 'rerank').sort((a, b) => b.agg['NDCG@20'] - a.agg['NDCG@20']);
  const cmpMetrics = ['NDCG@20', 'Recall@20', 'MRR@20', 'APLT@20', 'ARP@20', 'Novelty@20'];
  const cmp = compareMany(A, others, cmpMetrics, test);
  const as = assess(A, platform.length ? platform : refs, t, test, tr, T, cmp), B = as.baseline;
  const card = A.algo && ALGOS[A.algo]?.card && cardFor(A.algo, ALGOS[A.algo].card);
  S.lastReport = { A, as, cmp, t };
  // tiles: value, CI, and the difference to the strongest baseline
  const tiles = ['NDCG@20', 'Recall@20', 'MRR@20', 'APLT@20', 'Coverage@20', 'Novelty@20'].map(m => { const v = A.agg[m], c = A.perUser[m] ? ci(A.perUser[m]) : null, mm = m.split('@')[0];
    const d = B && B.agg[m] ? (v - B.agg[m]) / Math.abs(B.agg[m]) : null, good = d != null && (METRICS[mm].higher ? d > 0 : d < 0);
    return `<div class="tile"><div class="k">${m}</div><div class="v">${fmt(m, v)}${d != null && Math.abs(d) >= 0.0005 ? `<span class="delta ${good ? 'pos' : 'neg'}">${d > 0 ? '▲' : '▼'} ${pct(d)}</span>` : ''}</div><div class="s">${c ? `${CI()} ${fmt(m, c[0])} – ${fmt(m, c[1])}` : tr('list-level metric', '清單層級指標')}${B ? `<br>${esc(B.name)}: ${fmt(m, B.agg[m])}` : ''}</div></div>`; }).join('');
  // strengths & weaknesses
  const sw = as.items.map(i => `<li class="${i.kind}"><b>${esc(i.title)}</b><br><span>${esc(i.text)}</span></li>`).join('');
  // comparison heatmap: relative difference, blue = better for this run, red = worse, saturated only when significant
  const heat = (rel, good, sig) => { const a = Math.min(Math.abs(rel) / 0.3, 1) * (sig ? 0.85 : 0.3) + 0.06; return good ? `rgba(37,125,224,${a.toFixed(2)})` : `rgba(220,60,61,${a.toFixed(2)})`; };
  const ctab = `<div class="heatlegend">${tr('worse', '較差')}<span class="ramp"></span>${tr(`better · faint = not significant · * = significant at α = ${ALPHA} (Holm)`, `較好 · 顏色淡 = 不顯著 · * = 在 α = ${ALPHA} 下顯著（Holm）`)}</div><div class="tablewrap"><table class="t"><tr><th>${tr('against', '比較對象')}</th>${cmpMetrics.map(m => `<th>${m}</th>`).join('')}</tr>${others.map(o => `<tr><td><span class="swatch" style="background:${kindColor(o)}"></span>${esc(o.name)}</td>${cmpMetrics.map(m => {
    const r = cmp.find(x => x.against === o && x.metric === m); if (!r) return '<td>—</td>';
    const good = (METRICS[m.split('@')[0]].higher ? r.diff > 0 : r.diff < 0), sig = r.pAdj < ALPHA, bg = heat(r.rel, good, sig), dark = sig && Math.abs(r.rel) > 0.12;
    return `<td class="heat" style="background:${bg};color:${dark ? '#fff' : 'inherit'}" title="${fmtP(r.pAdj)} (Holm)">${pct(r.rel)}${sig ? ' *' : ''}</td>`; }).join('')}</tr>`).join('')}</table></div>
    <p class="foot">${tr(`Relative difference of the mean (this run vs the row), ${test === 't' ? 'paired t-test' : 'Wilcoxon signed-rank'} over ${t.evalUsers.toLocaleString()} users, Holm correction over all ${cmp.length} comparisons. Hover a cell for the adjusted p-value. The strengths and weaknesses list above uses these same adjusted p-values.`, `平均值的相對差異（本執行 vs 該列），對 ${t.evalUsers.toLocaleString()} 位使用者做${test === 't' ? '成對 t 檢定' : ' Wilcoxon 符號等級檢定'}，並對全部 ${cmp.length} 個比較做 Holm 校正。滑鼠移到格子上可看校正後的 p 值。上方「實測優勢與弱點」用的就是這些校正後的 p 值。`)}</p>`;
  // trade-off
  const { pts, front, note: scNote } = scatterPts(runsHere(true), 20, { self: A.id });
  const pair = [A, ...(B ? [B] : [])], pairColors = [C.s1, C.grey];
  // accuracy at K
  const atK = chart({ series: pair.map((r, k) => ({ name: r.name, color: pairColors[k], dots: true, pts: KS.map(K => [K, r.agg[`NDCG@${K}`]]) })), xTicks: KS, xFmt: v => '@' + v, xLabel: tr('cut-off K', '截斷點 K'), yLabel: 'NDCG', w: 420, h: 240, yFmt: v => v.toFixed(2) });
  const recK = chart({ series: pair.map((r, k) => ({ name: r.name, color: pairColors[k], dots: true, pts: KS.map(K => [K, r.agg[`Recall@${K}`]]) })), xTicks: KS, xFmt: v => '@' + v, xLabel: tr('cut-off K', '截斷點 K'), yLabel: 'Recall', w: 420, h: 240, yFmt: v => v.toFixed(2) });
  // per-user distribution of NDCG@20
  const edges = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0001], binLab = ['0', '0–.1', '.1–.2', '.2–.3', '.3–.4', '.4–.5', '.5–.6', '.6–.8', '.8–1'];
  const hist = pair.filter(r => r.perUser['NDCG@20']).map((r, k) => { const a = r.perUser['NDCG@20'], c = new Array(binLab.length).fill(0);
    for (const v of a) { if (v === 0) { c[0]++; continue; } let j = 1; while (j < edges.length - 1 && v >= edges[j]) j++; c[j]++; }
    return { name: r.name, color: pairColors[k], vals: c.map(x => x / a.length) }; });
  const legPair = legendHTML(pair.map((r, k) => [r.name, pairColors[k], 1]));
  // slices
  const seg = Object.entries(t.groups.labels).map(([key, labels]) => {
    const grp = t.groups[key];
    const vals = pair.map((r, k) => ({ name: r.name, color: pairColors[k], vals: labels.map((_, gi) => { const a = r.perUser['NDCG@20'], xs = []; grp.forEach((x, j) => { if (x === gi) xs.push(a[j]); }); return xs.length ? mean(xs) : 0; }) }));
    const n = labels.map((_, gi) => grp.filter(x => x === gi).length);
    return `<div class="card"><h3>${key === 'activity' ? tr('NDCG@20 by user activity', '依使用者活躍度的 NDCG@20') : tr('NDCG@20 by taste profile', '依口味類型的 NDCG@20')}</h3><p class="sub">${key === 'activity' ? tr('Tertiles of training interactions.', '依訓練互動數分成三等分。') : tr("Share of short-head items in the user's profile: niche 20% / diverse / blockbuster 20%.", '使用者歷史中熱門頭部品項的比例：小眾 20%／多元／大眾熱門 20%。')}</p><div class="chartbox">${bars(vals, labels.map((l, k) => `${T(l)} (n=${n[k]})`), { yFmt: v => v.toFixed(2), h: 240, w: 560 })}</div></div>`;
  }).join('');
  // exposure
  const ex = bars(pair.filter(r => r.exposure).map((r, k) => ({ name: r.name, color: pairColors[k], vals: r.exposure })), ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10'], { yFmt: v => (100 * v).toFixed(0) + '%', h: 240, w: 560 });
  // temporal
  const steps = t.steps || [], tcol = [C.s1, C.grey, C.s3];
  const tser = [A, ...(B ? [B] : []), ...refs.filter(r => r.algo === 'mostpop' && r.kind === 'base' && r !== B).slice(0, 1)].filter(r => r.temporal).map((r, k) => ({ name: r.name, color: tcol[k], dots: true,
    pts: r.temporal.map((x, s) => [s + 1, x && steps[s]?.users >= 30 ? x.NDCG : null]) }));
  $('#rp_body').innerHTML = `
    <div class="runhead"><h3>${esc(A.name)}</h3><span class="kind ${A.kind}">${KIND[A.kind] || esc(A.kind)}</span><span class="note">${esc(T(A.source || ''))}${A.paramsText ? ' · ' + esc(A.paramsText) : ''}${A.url ? ` · <a href="${esc(A.url)}" target="_blank" rel="noopener">${tr('link', '連結')}</a>` : ''}</span></div>
    <div class="tiles">${tiles}</div>
    <div class="grid2">
      <div class="card"><h3>${tr('Measured strengths and weaknesses', '實測優勢與弱點')}</h3>${B ? `<p class="sub">${tr(`Against the strongest reference baseline on NDCG@20, <b>${esc(B.name)}</b>, on the same ${t.evalUsers.toLocaleString()} test users. Each statement comes from a fixed rule applied to the numbers shown.`, `對照 NDCG@20 最強的參考基準方法 <b>${esc(B.name)}</b>，在相同的 ${t.evalUsers.toLocaleString()} 位測試使用者上比較。每條敘述都是對顯示的數字套用固定規則得出。`)}</p>` : `<p class="sub">${tr('Run at least one built-in baseline on this data to get comparisons.', '請至少在這份資料上執行一個內建基準方法，才能進行比較。')}</p>`}<ul class="sw">${sw}</ul></div>
      <div class="card"><h3>${tr('Accuracy vs popularity bias', '準確度 vs 熱門度偏差')}</h3><p class="sub">${tr('This run (blue, ringed) among all runs on the track. Dashed: Pareto front (no run is better on both axes).', '本執行（藍色、有外框）在本評測軌所有執行中的位置。虛線：Pareto 前緣（沒有任何執行在兩個軸上同時勝過它）。')}</p>
        <div class="chartbox">${legendHTML([[tr('this run', '本執行'), C.s1], ...LEG()])}${chart({ points: pts, front, xLabel: tr('APLT@20 (share of long-tail items) →', 'APLT@20（長尾品項占比）→'), yLabel: 'NDCG@20', w: 560, h: 360, R: 130, xFmt: v => v.toFixed(2), yFmt: v => v.toFixed(3) })}</div><p class="foot">${tr('Labelled: this run and the Pareto front. ', '有標名稱的是本執行與 Pareto 前緣上的執行。')}${esc(scNote)}</p>
        <h3 style="margin-top:1rem">${tr('By design', '設計原理')}</h3>${card ? `<p>${esc(card.idea)}</p><p><b>${tr('Strengths:', '優點：')}</b> ${card.strengths.map(esc).join(tr('; ', '；'))}${tr('.', '。')}</p><p><b>${tr('Weaknesses:', '弱點：')}</b> ${card.weaknesses.map(esc).join(tr('; ', '；'))}${tr('.', '。')}</p><p class="foot">${card.refs.map(esc).join('<br>')}</p>` : A.desc ? `<p>${esc(A.desc)}</p><p class="foot">${tr('as described by the submitter', '由提交者描述')}</p>` : `<p class="note">${tr('No design description for this run.', '這個執行沒有設計說明。')}</p>`}</div>
    </div>
    <div class="grid3">
      <div class="card"><h3>${tr('NDCG at each cut-off', '各截斷點的 NDCG')}</h3>${legPair}<div class="chartbox">${atK}</div></div>
      <div class="card"><h3>${tr('Recall at each cut-off', '各截斷點的 Recall')}</h3>${legPair}<div class="chartbox">${recK}</div></div>
      <div class="card"><h3>${tr('Per-user NDCG@20 distribution', '逐使用者 NDCG@20 分布')}</h3><p class="sub">${tr('Share of test users in each NDCG@20 range; "0" = no hit in the top 20.', '各 NDCG@20 區間的測試使用者比例；「0」表示前 20 名沒有命中。')}</p><div class="chartbox">${hist.length ? bars(hist, binLab, { yFmt: v => (100 * v).toFixed(0) + '%', w: 420, h: 230 }) : ''}</div></div>
    </div>
    <div class="card"><h3>${tr('Against every reference run', '和每個參考結果比較')}</h3>${others.length ? ctab : `<p class="note">${tr('No other runs on this track.', '這個評測軌沒有其他執行。')}</p>`}</div>
    <h3>${tr('Who gains, who loses', '誰受益、誰受損')}</h3><div class="grid2">${seg}</div>
    <div class="grid2">
      <div class="card"><h3>${tr('Exposure by item popularity decile', '依品項熱門度十分位的曝光')}</h3><p class="sub">${tr('Share of all top-20 slots going to each decile of items ranked by training popularity (1 = most popular 10%).', '所有前 20 名推薦位置分配到各熱門度十分位的比例（品項依訓練熱門度排序，1 = 最熱門的 10%）。')}</p><div class="chartbox">${ex}</div></div>
      <div class="card"><h3>${tr('Over the test period', '測試期間的變化')}</h3><p class="sub">${tr("The same lists scored against each step's interactions; steps with fewer than 30 users are left out.", '同一份清單對每一段的互動評分；使用者少於 30 位的段落不列入。')}</p>${legendHTML(tser.map(x => [x.name, x.color, 1]))}<div class="chartbox">${tser.length ? chart({ series: tser, xTicks: steps.map((_, k) => k + 1), xFmt: v => steps[v - 1]?.start.slice(2, 7) ?? '', xLabel: tr('test period, 12 equal steps (start month)', '測試期間，12 等分（起始月份）'), yLabel: 'NDCG@20', w: 560, h: 260, yFmt: v => v.toFixed(2) }) : ''}</div></div>
    </div>`;
}
function exportReport(kind) {
  const R = S.lastReport; if (!R) { toast(tr('Open a report first', '請先開啟一份報表')); return; }
  const { A, as, cmp, t } = R;
  let text, mime, ext;
  if (kind === 'md') {
    const ms = ['NDCG', 'Recall', 'Precision', 'MRR', 'MAP', 'HR', 'ARP', 'APLT', 'ACLT', 'Gini', 'Coverage', 'Novelty', 'Personalization'];
    const KN = { strength: tr('strength', '優勢'), weakness: tr('weakness', '弱點'), note: tr('note', '說明') };
    text = `# ${tr('RecLab report', 'RecLab 報表')}: ${A.name}\n\n${tr('Track', '評測軌')}: ${t.dataset} · ${PROTO[t.protocol]} · ${t.evalUsers} ${tr('test users · full ranking', '位測試使用者 · 全品項排序')}\n\n` +
      `| ${tr('metric', '指標')} | @10 | @20 | @50 |\n|---|---|---|---|\n` + ms.map(m => `| ${m} | ${KS.map(k => fmt(m, A.agg[`${m}@${k}`])).join(' | ')} |`).join('\n') +
      `\n\n## ${tr('Measured strengths and weaknesses', '實測優勢與弱點')} (vs ${as.baseline?.name ?? '—'})\n\n` + as.items.map(i => `- **${KN[i.kind] || i.kind}: ${i.title}.** ${i.text}`).join('\n') +
      `\n\n## ${tr('Significance (Holm-adjusted p-values)', '顯著性（Holm 校正後 p 值）')}\n\n| ${tr('against | metric | this | other | rel. diff | p (Holm)', '比較對象 | 指標 | 本執行 | 對象 | 相對差異 | p (Holm)')} |\n|---|---|---|---|---|---|\n` +
      cmp.map(r => `| ${r.against.name} | ${r.metric} | ${fmt(r.metric, r.a)} | ${fmt(r.metric, r.b)} | ${pct(r.rel)} | ${r.pAdj < 0.001 ? '<0.001' : r.pAdj.toFixed(3)} |`).join('\n') +
      `\n\n${tr('Generated by RecLab on', '由 RecLab 產生於')} ${new Date().toISOString().slice(0, 10)}.\n`;
    mime = 'text/markdown'; ext = 'md';
  } else {
    text = 'run,track,metric,value\n' + Object.entries(A.agg).map(([m, v]) => `"${A.name.replace(/"/g, '""')}",${t.id},${m},${v}`).join('\n') + '\n';
    mime = 'text/csv'; ext = 'csv';
  }
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], { type: mime })); a.download = `reclab_${A.name.replace(/[^\p{L}\p{N}]+/gu, '_')}.${ext}`; a.click();
}

// ------------------------------------------------------------------------------------------------ workspace: inspector
async function renderInspector() {
  if (offTrack()) { $('#in_runs').innerHTML = ''; $('#in_user').innerHTML = ''; $('#in_body').innerHTML = offTrackHTML(); return; }
  const ok = S.data && S.session.size;
  const runs = runsHere().filter(r => S.session.has(r.id));
  if (!ok) { $('#in_runs').innerHTML = ''; $('#in_user').innerHTML = ''; $('#in_body').innerHTML = `<div class="callout"><b>${tr('Nothing to inspect yet.', '還沒有可以檢視的內容。')}</b> ${tr('Load a dataset and make at least one run (built-in or submitted) in this session.', '請先載入資料集，並在這次工作階段中至少完成一次執行（內建或提交）。')} <button class="primary" data-go="back:${S.data ? 'run' : 'data'}">${S.data ? tr('Go to 2 · Run / submit', '前往 2 · 執行／提交') : tr('Go to 1 · Data', '前往 1 · 資料')}</button></div>`; return; }
  if (!S.inSel) S.inSel = new Set(runs.slice(0, 3).map(r => r.id));   // first visit: the first three runs; afterwards what the user ticked
  $('#in_runs').innerHTML = runs.map(r => `<label><input type="checkbox" value="${r.id}" ${S.inSel.has(r.id) ? 'checked' : ''}> ${esc(r.name)}</label>`).join('');
  const sel = runs.filter(r => S.inSel.has(r.id)).map(r => r.id);
  let order = S.data.userIds.map((_, j) => j);
  if ($('#in_order').value === 'diff' && sel.length >= 2) { const a = findRun(sel[0]).perUser['NDCG@20'], b = findRun(sel[1]).perUser['NDCG@20']; order.sort((x, y) => Math.abs(b[y] - a[y]) - Math.abs(b[x] - a[x])); }
  const okey = `${$('#in_order').value}|${sel.slice(0, 2).join('|')}`;
  if (okey !== S.inOrder) { S.inOrder = okey; if ($('#in_order').value === 'diff') S.inRow = order[0]; }   // a new order starts at its top user
  if (!order.slice(0, 500).includes(S.inRow)) S.inRow = order[0];
  $('#in_user').innerHTML = order.slice(0, 500).map(j => `<option value="${j}">${esc(S.data.userIds[j])}</option>`).join('');
  $('#in_user').value = S.inRow;
  if (!sel.length) { $('#in_body').innerHTML = `<p class="note">${tr('Tick at least one run above.', '請在上方勾選至少一個執行。')}</p>`; return; }
  const v = await call({ type: 'inspect', runIds: sel, row: S.inRow });
  const item = i => `<span class="it ${i.hit ? 'hit' : ''} ${i.tail ? 'tail' : 'head'}" title="${esc(i.id)} · ${i.pop} ${tr('training interactions', '筆訓練互動')}">${esc(i.name || '#' + i.id)}</span>`;
  $('#in_body').innerHTML = `<p>${tr(`User <b>${esc(v.user)}</b> · ${v.nTrain} train+valid interactions, ${(100 * v.tailShare).toFixed(0)}% long tail · ${v.nTest} test interactions`, `使用者 <b>${esc(v.user)}</b> · ${v.nTrain} 筆訓練＋驗證互動，${(100 * v.tailShare).toFixed(0)}% 為長尾 · ${v.nTest} 筆測試互動`)}</p>
    <h4>${tr('Actually interacted with in the test period', '測試期間實際互動的品項')}</h4><div class="items">${v.truth.map(item).join('')}</div>
    ${sel.map(id => { const r = findRun(id), l = v.lists[id] || [], h = l.filter(i => i.hit).length;
      return `<h4>${esc(r.name)} · top 20 · ${tr(`${h} hit${h === 1 ? '' : 's'}`, `命中 ${h} 個`)} · NDCG@20 ${fmt('N', r.perUser['NDCG@20'][S.inRow])}</h4><div class="items">${l.map(item).join('')}</div>`; }).join('')}
    <h4>${tr('Profile (first 40 training items)', '使用者歷史（前 40 個訓練品項）')}</h4><div class="items">${v.profile.map(item).join('')}</div>
    <p class="foot">${tr("Green outline = in the user's test interactions · blue = long-tail item · grey = short-head item.", '綠框 = 使用者測試期間實際互動的品項 · 藍色 = 長尾品項 · 灰色 = 熱門頭部品項。')}${S.data.hasNames ? '' : ' ' + tr('Items show their ids as in your files. For titles, load the raw MovieLens zip (it includes movies.dat), or add a CSV whose name ends in titles.csv (columns item,title, ids as in your files) to the split files.',
      '品項以你檔案裡的 ID 顯示。要顯示片名，可以載入 MovieLens 原始 zip（內含 movies.dat），或在切分檔旁一起放入檔名結尾為 titles.csv 的檔案（欄位 item,title，ID 和你的檔案相同）。')}</p>`;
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
  const ser = [['cos_to_global', tr('direction similarity', '方向相似度'), C.s1], ['spearman_proj_vs_windowpop', tr('ranking power', '排序能力'), C.s2], ['head20_jaccard_vs_T1', tr('top-20% overlap', '前 20% 重疊率'), C.s3]];
  $('#h1chart').innerHTML = legendHTML(ser.map(([, n, c]) => [n, c, 1])) + chart({ series: ser.map(([k, n, c]) => ({ name: n, color: c, dots: true, pts: idx.map((x, k2) => [x, h[k][k2]]) })),
    xTicks: idx, xFmt: v => h.window[v - 1], xLabel: tr('time window (T1 … T10 = training, then valid, test)', '時間窗（T1 … T10 = 訓練，接著是驗證、測試）'), yLabel: tr('value', '數值'), w: 600, h: 320, yFmt: v => v.toFixed(2) });
  $('#h1foot').textContent = tr("direction similarity = cosine(window popularity direction, global direction) · ranking power = Spearman(global direction, the window's popularity) · overlap = Jaccard of top-20% items with T1. Source: results/h1_*.csv.", '方向相似度 = cosine（時間窗的熱門度方向, 全域方向）· 排序能力 = Spearman（全域方向, 該時間窗的熱門度）· 重疊率 = 前 20% 品項與 T1 的 Jaccard。來源：results/h1_*.csv。');
  const runs = EV.tmall.runs.filter(r => r.split === S.split), main = runs.find(r => r.seed === 2020 && r.mf_reg === 0);
  $$('#split button').forEach(b => b.classList.toggle('on', b.dataset.split === S.split));
  $('#tmallbig').innerHTML = `<span class="${main.change >= 0 ? 'pos' : 'neg'}">${pct(main.change)}</span><small>${tr("DDC vs MF, MRR@10, paper's unregularized MF, seed 2020 · same code and data, only the split differs", 'DDC vs MF，MRR@10，論文的無正則化 MF，seed 2020 · 程式與資料相同，只有切分方式不同')}</small>`;
  $('#tmallchart').innerHTML = bars([{ name: 'MF', color: C.grey, vals: runs.map(r => r.mf_mrr10) }, { name: 'DDC', color: C.s1, vals: runs.map(r => r.ddc_mrr10) }],
    runs.map(r => `${r.mf_reg ? 'L2' : tr('no reg', '無正則化')} · s${r.seed}`), { yFmt: v => v.toFixed(3), w: 600, h: 220, yLabel: 'MRR@10' });
  $('#tmalltable').innerHTML = `<table class="t"><tr><th>${tr('MF setting', 'MF 設定')}</th><th>seed</th><th>MF</th><th>DDC</th><th>${tr('change', '變化')}</th></tr>${runs.map(r =>
    `<tr><td>${r.mf_reg ? tr('L2 reg ', 'L2 正則化 ') + r.mf_reg : tr('no reg (paper)', '無正則化（論文設定）')}</td><td>${r.seed}</td><td>${r.mf_mrr10.toFixed(4)}</td><td>${r.ddc_mrr10.toFixed(4)}</td><td class="${r.change >= 0 ? 'pos' : 'neg'}">${pct(r.change)}</td></tr>`).join('')}</table>
    <p class="foot">${esc(T(EV.tmall.metric))}${tr('. ', '。')}${S.split === 'random' ? tr('Only seed 2020 was run with the random split. The DDC paper reports about +13%.', '隨機切分只跑了 seed 2020。DDC 論文報告約 +13%。') : tr('Mean over the 3 seeds: ', '3 個 seed 的平均：') + [0, 0.001].map(reg => {
      const c = runs.filter(r => r.mf_reg === reg).map(r => r.change); return `${reg ? tr('L2 reg', 'L2 正則化') : tr('no reg', '無正則化')} ${pct(mean(c))}`; }).join(tr(', ', '，')) + tr('.', '。')}</p>`;
  const F = EV.tables.final, key = Object.keys(F).find(k => (ds === 'ml1m') === /MovieLens/.test(k));
  $('#finaltable').innerHTML = `<p class="sub">${esc(key)} · ${tr('source', '來源')} results/final.md</p><div class="tablewrap">` + mdTable(F[key]) + '</div>';
  $('#gentable').innerHTML = '<div class="tablewrap">' + mdTable(EV.tables.generality.table, /TRP/) + `</div><p class="foot">${tr('source', '來源')} results/generality.md</p>`;
  const tid = ds === 'ml1m' ? 'ml-1m.A' : 'douban.A';
  if (S.index.some(t => t.id === tid)) {
    const t = await loadTrack(tid), cs = t.runs.filter(r => r.caseStudy);
    $('#casechart').innerHTML = hbars(cs.map(r => ({ label: r.name, v: r.caseStudy['TailRecall@20'], color: /ours/.test(r.name) ? C.s1 : C.grey, bold: /ours/.test(r.name),
      tip: `${r.name}\nTailRecall@20 ${r.caseStudy['TailRecall@20'].toFixed(4)} · NDCG@20 ${fmt('N', r.agg['NDCG@20'])}` })), { w: 1000, rowH: 22, labelW: 260 }) + `<p class="foot">${tr("TailRecall@20 per method (blue = the group's methods, TRP / C-TRP).", '各方法的 TailRecall@20（藍色 = 本組的方法 TRP／C-TRP）。')}</p>`;
    $('#casediag').innerHTML = `<table class="t"><tr><th>${esc(t.dataset)} (seed 0)</th><th>NDCG@20</th><th>APLT@20</th><th>TailRecall@20</th><th>HeadRatio@20</th><th>HeadGap</th></tr>${cs.map(r =>
      `<tr class="${/ours/.test(r.name) ? 'ours' : ''}"><td>${esc(r.name)}</td><td>${fmt('N', r.agg['NDCG@20'])}</td><td>${fmt('A', r.agg['APLT@20'])}</td><td>${r.caseStudy['TailRecall@20'].toFixed(4)}</td><td>${r.caseStudy['HeadRatio@20'].toFixed(3)}</td><td>${r.caseStudy.HeadGap.toFixed(3)}</td></tr>`).join('')}</table>
      <p class="foot">${tr("Head = top 20% of items by training popularity (the project's definition, which differs from the platform's 80%-of-interactions short head). HeadRatio of users' actual test interactions: ", '頭部 = 訓練熱門度前 20% 的品項（專題的定義，和平台以 80% 互動量定義的熱門頭部不同）。使用者實際測試互動的 HeadRatio：')}${cs[0]?.caseStudy.HeadRatio_truth.toFixed(3) ?? '—'}${tr('.', '。')}</p>`;
  }
}

// ------------------------------------------------------------------------------------------------ navigation
const FRONT = ['display', 'guide', 'overview', 'benchmarks', 'leaderboard', 'metrics'], BACK = ['data', 'run', 'runs', 'report', 'inspector', 'case'];
function show(tab) {
  S.tab = tab; S.mode = FRONT.includes(tab) ? 'front' : 'back';
  document.body.classList.toggle('back', S.mode === 'back');
  $('#modebtn').textContent = S.mode === 'back' ? tr('◂ Public site', '◂ 公開網站') : tr('Workspace ▸', '工作區 ▸');
  $$('#tabs button').forEach(b => b.classList.toggle('on', b.dataset.tab === tab));
  $$('.tab').forEach(s => s.classList.toggle('on', s.id === 'tab-' + tab));
  const btn = $(`#tabs button[data-tab="${tab}"]`);
  $('#crumb').innerHTML = `${T(S.mode === 'back' ? (tab === 'case' ? 'Research' : 'Workspace') : tab === 'display' ? 'Display' : 'Platform')} / <b>${esc(btn?.textContent.trim() || tab)}</b>`;
  window.scrollTo(0, 0);
  const h = S.mode === 'back' ? `#workspace/${tab}` : `#${tab}`;
  if (location.hash !== h) history.replaceState(null, '', h);
  render();
}
function render() {
  ({ overview: renderOverview, benchmarks: renderBenchmarks, leaderboard: renderLeaderboard, metrics: renderMetrics, data: renderData,
    run: () => { renderRunNeeds(); renderAlgoForm(); }, runs: renderRuns, report: renderReport, inspector: renderInspector, case: renderCase,
    // the display page is its own module (docs/display/), loaded on first visit so the rest of the site stays light
    display: () => import('./display/display.js').then(m => m.renderDisplay()).catch(err => { $('#dp-loading').textContent = err.message; }) }[S.tab])?.();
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
  const gd = e.target.closest('[data-guide]'); if (gd) { e.preventDefault(); show('guide'); requestAnimationFrame(() => $('#' + gd.dataset.guide + (getLang() === 'zh' ? '-zh' : ''))?.scrollIntoView({ behavior: 'smooth', block: 'start' })); }
  if (e.target.closest('[data-tour="start"]')) tour.start();
  const lb = e.target.closest('#langbtn'), menu = $('#langlist');
  if (lb) { menu.hidden = !menu.hidden; lb.setAttribute('aria-expanded', String(!menu.hidden)); }
  else if (!menu.hidden) { menu.hidden = true; $('#langbtn').setAttribute('aria-expanded', 'false'); }
  const ls = e.target.closest('[data-setlang]'); if (ls && ls.dataset.setlang !== getLang()) relabel(ls.dataset.setlang);
  const tk = e.target.closest('[data-track]'); if (tk) await setTrack(tk.dataset.track);
  const so = e.target.closest('[data-sort]'); if (so) { S.sort = { key: so.dataset.sort, dir: S.sort.key === so.dataset.sort ? -S.sort.dir : -1 }; renderLeaderboard(); }
  const rp = e.target.closest('[data-report]'); if (rp) { show('report'); $('#rp_run').value = rp.dataset.report; renderReport(); }
  const dl = e.target.closest('[data-del]'); if (dl) { await deleteRun(dl.dataset.del); await loadMy(); renderRuns(); }
  const sp = e.target.closest('#split button'); if (sp) { S.split = sp.dataset.split; renderCase(); }
});
// a column group opens on its own main metric, so the chart and the ranking change with it
const LB_MAIN = { acc: 'NDCG', bias: 'APLT', beyond: 'Coverage', fair: 'PopRSP', all: 'NDCG' };
$('#lbcols').addEventListener('change', () => { S.sort = { key: `${LB_MAIN[$('#lbcols').value]}@${$('#lbk').value}`, dir: -1 }; renderLeaderboard(); });
['#lbk', '#lbcase'].forEach(s => $(s).addEventListener('change', renderLeaderboard));
['#rp_run', '#rp_test'].forEach(s => $(s).addEventListener('change', renderReport));
$('#rp_md').onclick = () => exportReport('md'); $('#rp_csv').onclick = () => exportReport('csv');
$('#c_ds').onchange = renderCase;
$('#files').onchange = e => e.target.files.length && loadData(e.target.files);
const drop = $('#drop');
drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', e => { e.preventDefault(); drop.classList.remove('over'); if (e.dataTransfer.files.length) loadData(e.dataTransfer.files); });
$('#a_algo').onchange = renderAlgoForm; $('#a_go').onclick = runBuiltin;
$('#s_file').onchange = async e => { const f = e.target.files[0]; if (!f) return; S.subText = await f.text(); $('#s_fname').textContent = `${f.name} · ${(f.size / 1024).toFixed(0)} KB`; renderRunNeeds(); };
$('#s_go').onclick = submitLists;
$('#r_export').onclick = () => { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([toJSON(S.my)], { type: 'application/json' })); a.download = 'reclab_runs.json'; a.click(); };
$('#r_import').onchange = async e => { const f = e.target.files[0]; if (!f) return; e.target.value = '';
  try {
    let ok = 0, bad = 0;
    const ref = (await loadTrack(S.index[0].id)).runs.find(x => x.kind === 'base'), needAgg = Object.keys(ref.agg), needPU = Object.keys(ref.perUser);
    for (const r of fromJSON(await f.text())) {
      // every metric the report reads must be there, and per-user arrays must match the track's test users, or the report would pair the wrong users
      const n = S.index.some(t => t.id === r.track) ? (await loadTrack(r.track)).evalUsers : r.track.startsWith('custom:') && S.data && r.track === dataTrack() ? S.data.evalUsers : null;
      if (needAgg.some(k => r.agg[k] == null) || needPU.some(k => !r.perUser[k] || (n && r.perUser[k].length !== n))) { bad++; continue; }
      await saveRun(r); ok++;
    }
    await loadMy(); renderRuns();
    toast(tr(`${ok} runs imported${bad ? ` · ${bad} skipped (incomplete, or the user count does not match their track)` : ''}`, `已匯入 ${ok} 個執行${bad ? `，略過 ${bad} 個（指標不完整，或使用者數和所屬評測軌不符）` : ''}`));
  } catch (err) { toast(err instanceof SyntaxError ? tr('Not a valid JSON file', '不是有效的 JSON 檔') : trMsg(err.message)); }
};
$('#in_user').onchange = e => { S.inRow = Number(e.target.value); renderInspector(); };
$('#in_prev').onclick = () => { const o = $$('#in_user option'), k = o.findIndex(x => Number(x.value) === S.inRow); if (k > 0) { S.inRow = Number(o[k - 1].value); renderInspector(); } };
$('#in_next').onclick = () => { const o = $$('#in_user option'), k = o.findIndex(x => Number(x.value) === S.inRow); if (k < o.length - 1) { S.inRow = Number(o[k + 1].value); renderInspector(); } };
$('#in_runs').addEventListener('change', () => { S.inSel = new Set($$('#in_runs input:checked').map(i => i.value)); renderInspector(); }); $('#in_order').onchange = renderInspector;
window.addEventListener('hashchange', () => show(fromHash()));
// switch language in place: fixed text via i18n.js, everything else re-rendered; a loaded dataset and the scroll position stay
function relabel(l) {
  setLang(l);
  const y = scrollY;
  S.my.forEach(nameLocal);
  fillTrackSelect(); show(S.tab); scrollTo(0, y);
  if (S.outA && !S.busy) $('#a_out').innerHTML = S.outA();
  if (S.outS && !S.busy) $('#s_out').innerHTML = S.outS();
  if (S.tab !== 'run') { renderRunNeeds(); renderAlgoForm(); }
  tour.refresh();
}

// ------------------------------------------------------------------------------------------------ guided tour
const TOUR = [
  { title: ['Welcome to RecLab', '歡迎使用 RecLab'], text: ['RecLab evaluates top-N recommendation algorithms under fixed rules: the same split, the same metrics, significance tests against tuned baselines. Everything runs in this browser tab. This short tour shows where things are; use → / ← or the buttons.', 'RecLab 用固定規則評測 Top-N 推薦演算法：相同的切分、相同的指標，並和調好參數的基準方法做顯著性檢定。所有運算都在這個瀏覽器分頁裡完成。這個簡短導覽會帶你認識各個區域；可以用 → / ← 或下方按鈕操作。'] },
  { el: '#tabs', title: ['Two halves', '兩大區塊'], text: ['Platform pages show the reference results for everyone. Workspace pages are where you load data, run or upload a method and read its report. Case study is the research behind the protocol.', '「平台」頁面顯示給所有人看的參考結果。「工作區」頁面讓你載入資料、執行或上傳方法並閱讀報表。「個案研究」是評測協定背後的研究。'] },
  { el: '.global', title: ['Track and language', '評測軌與語言'], text: ['A track is a dataset plus a protocol. Every number on the platform pages refers to the track chosen here. The globe button switches the language at any time.', '評測軌＝資料集＋評測協定。平台頁面上的每個數字都對應這裡選擇的評測軌。地球按鈕可以隨時切換介面語言。'] },
  { tab: 'leaderboard', el: '#lbchart', title: ['Leaderboard', '排行榜'], text: ['All reference runs on the track. Click a column header in the table below to rank by another metric; the chart follows. Grey = baselines, aqua = re-ranked, orange = course project, blue = yours.', '本評測軌上的所有參考結果。點下方表格的欄位標題可以改用其他指標排名，圖表會跟著變。灰色 = 基準方法，青綠色 = 重排序，橘色 = 課程專題，藍色 = 你的。'] },
  { tab: 'data', el: '#drop', title: ['Step 1 · Load the data', '步驟 1 · 載入資料'], text: ['Download ml-1m.zip from GroupLens and drop it here. It is split with the official protocol inside this tab; nothing is uploaded. The checksum tells you whether you have the official split.', '從 GroupLens 下載 ml-1m.zip 並拖到這裡。它會在這個分頁裡用官方協定切分，不會上傳。檢查碼可以確認你拿到的是官方切分。'] },
  { tab: 'run', el: '#tab-run .evgrid', title: ['Step 2 · Run or submit', '步驟 2 · 執行或提交'], text: ['Left: upload your own model’s ranked lists as user,item,rank. Right: run a built-in baseline with its tuned parameters. Each run is scored immediately.', '左邊：上傳你的模型排序好的清單（user,item,rank）。右邊：用調好的參數執行內建基準方法。每次執行都會立即評分。'] },
  { tab: 'report', el: '#tab-report .bar', title: ['Step 3 · Read the report', '步驟 3 · 閱讀報表'], text: ['Pick a run: metrics with 95% intervals, measured strengths and weaknesses, significance against every reference run, and where the method gains or loses. Export it as Markdown or CSV.', '選擇一個執行：附 95% 信賴區間的指標、實測優勢與弱點、和每個參考結果的顯著性比較，以及方法在哪些使用者身上受益或受損。可以匯出成 Markdown 或 CSV。'] },
  { tab: 'guide', el: '#tab-guide .paths', title: ['Help is always here', '隨時都有說明'], text: ['Getting started has the step-by-step paths, the submission checklist and every error message explained. Restart this tour any time with the Tour button at the top.', '「新手指南」有逐步操作說明、提交檢查清單，以及每個錯誤訊息的解釋。隨時可以按頂部的「導覽」按鈕重新開始這個導覽。'] },
];
const tour = (() => {
  let k = 0, from = 'overview';
  const root = $('#tour'), hole = $('#tourhole'), card = $('#tourcard');
  const done = () => { try { localStorage.setItem('reclab.tour', '1'); } catch { /* storage blocked */ } };
  function place() {
    const st = TOUR[k], el = st.el && vis(st.el);
    card.style.left = card.style.top = '';
    if (!el) { hole.style.display = 'none'; root.classList.add('dim'); card.classList.add('center'); return; }
    root.classList.remove('dim'); card.classList.remove('center'); hole.style.display = 'block';
    const r = el.getBoundingClientRect(), pad = 6, top = Math.max(r.top - pad, 4), h = Math.min(r.height + 2 * pad, innerHeight - top - 4);
    Object.assign(hole.style, { left: r.left - pad + 'px', top: top + 'px', width: r.width + 2 * pad + 'px', height: h + 'px' });
    const cw = card.offsetWidth, ch = card.offsetHeight;
    let x = r.left, y = top + h + 12;
    if (y + ch > innerHeight - 8) y = top - ch - 12;                       // above
    if (y < 8) { y = Math.min(Math.max(8, r.top), innerHeight - ch - 8); x = r.right + 16; if (x + cw > innerWidth - 8) x = r.left - cw - 16; } // beside
    x = Math.min(Math.max(8, x), innerWidth - cw - 8);
    card.style.left = x + 'px'; card.style.top = y + 'px';
  }
  function go(n) {
    k = n; const st = TOUR[k];
    if (st.tab && S.tab !== st.tab) show(st.tab);
    card.innerHTML = `<div class="tour-step">${k + 1} / ${TOUR.length}</div><h3>${esc(tr(...st.title))}</h3><p>${esc(tr(...st.text))}</p>
      <div class="tour-btns"><button data-t="skip">${k === TOUR.length - 1 ? tr('Close', '關閉') : tr('Skip tour', '略過導覽')}</button><span></span>${k ? `<button data-t="back">${tr('Back', '上一步')}</button>` : ''}<button class="primary" data-t="next">${k === TOUR.length - 1 ? tr('Finish', '完成') : tr('Next', '下一步')}</button></div>`;
    const el = st.el && vis(st.el);
    if (el) { const r = el.getBoundingClientRect(); if (r.top < 70 || r.bottom > innerHeight - 40) el.scrollIntoView({ block: r.height > innerHeight * 0.6 ? 'start' : 'center' }); }
    place(); requestAnimationFrame(place); setTimeout(() => { if (!root.hidden) place(); }, 300);   // now, after the next paint, and once late content has laid out
    card.querySelector('[data-t="next"]').focus();
  }
  function end(back) { root.hidden = true; document.body.classList.remove('touring'); done(); if (back && S.tab !== from) show(from); }
  card.addEventListener('click', e => { const t = e.target.closest('[data-t]')?.dataset.t; if (t === 'next') k < TOUR.length - 1 ? go(k + 1) : end(false); else if (t === 'back') go(k - 1); else if (t === 'skip') end(true); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') $('#langlist').hidden = true; if (root.hidden) return; if (e.key === 'Escape') end(true); else if (e.key === 'ArrowRight') k < TOUR.length - 1 ? go(k + 1) : end(false); else if (e.key === 'ArrowLeft' && k) go(k - 1); });
  addEventListener('resize', () => { if (!root.hidden) place(); });
  addEventListener('scroll', () => { if (!root.hidden) place(); }, { passive: true });
  return { refresh() { if (!root.hidden) go(k); }, start() { from = S.tab; root.hidden = false; document.body.classList.add('touring'); go(0); },
    firstVisit() { try { return !localStorage.getItem('reclab.tour'); } catch { return false; } } };
})();

// ------------------------------------------------------------------------------------------------ start
applyStatic();
(async () => {
  try {
    S.index = (await (await fetch('data/tracks/index.json')).json()).sort((a, b) => (a.internal ? 1 : 0) - (b.internal ? 1 : 0) || a.id.localeCompare(b.id));
    S.my = (await allRuns().catch(() => [])).map(nameLocal);
    $('#a_algo').innerHTML = Object.entries(ALGOS).map(([k, A]) => `<option value="${k}">${esc(A.name)}</option>`).join('');
    fillTrackSelect();
    await setTrack(S.index[0].id);
    show(fromHash());
  } catch (e) { $('#loading').textContent = tr('Could not load the platform data: ', '無法載入平台資料：') + e.message; return; }
  $('#loading').classList.add('off');
  if (tour.firstVisit() && S.tab === 'overview') setTimeout(() => tour.start(), 400);
})();
