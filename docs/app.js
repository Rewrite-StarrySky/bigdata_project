import { Dataset, K, priorFromCounts } from './engine.js';

const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (x, d = 0) => `${(100 * x).toFixed(d)}%`;
const COLORS = { MF: 'var(--mf)', DDC: 'var(--ddc)', Ours: 'var(--ours)', 'TRP-frozen': 'var(--frozen)' };
const HEX = { MF: '#a3adbd', DDC: '#5b8cff', Ours: '#ff8a3d', 'TRP-frozen': '#e0b36a', cal: '#8a93a3', truth: '#6b7586' };
const REPLAY_RHOS = [0, 0.25, 0.5, 0.75, 1];

const state = { ds: 'ml1m', bb: 'mf', tab: 'platform', j: 0, t: 0, view: 'all', rho: 0.25, order: 'gain',
  picks: { ml1m: [], douban: [] }, tryStep: null, split: 'chronological', playing: null, rview: 'cum' };
const datasets = {};
let D = null, EV = null;

// ------------------------------------------------------------------ helpers
const stepWord = () => D.meta.step_name;
const hasDDC = () => !!D.meta.backbones[state.bb].ddc;
const bbName = () => (state.bb === 'mf' ? 'MF' : 'LightGCN');
const ename = e => (e === 'MF' ? bbName() : e);          // the plain backbone is shown under its own name
const nSteps = () => D.meta.steps.length;
function stepLabel(t) {
  const s = D.meta.steps[t];
  return `${stepWord()[0].toUpperCase() + stepWord().slice(1)} ${t + 1} of ${nSteps()} · ${s.start} → ${s.end}`;
}
function nearestReplayRho(r) { return REPLAY_RHOS.reduce((a, b) => Math.abs(b - r) < Math.abs(a - r) ? b : a); }
const replayKey = r => (r === 0 ? 'TRP' : `C-TRP ${r}`);
function engineDesc(e) {
  return { MF: `${state.bb === 'mf' ? 'Matrix factorization' : 'Graph model'} · trained once, no popularity handling`,
    DDC: `Static debiasing (KDD 2026) on ${bbName()} · trained once`,
    Ours: `Recent popularity recounted every ${stepWord()} · no retraining · ρ = ${state.rho.toFixed(2)}` }[e];
}
function initials(t) {
  const w = t.replace(/\(.*?\)/g, '').replace(/^(The|A|An) /, '').split(/[\s:,-]+/).filter(Boolean);
  return (w.slice(0, 2).map(x => x[0]).join('') || '#').toUpperCase();
}

function card(i, rank, truth, t) {
  const hit = truth && truth.has(i), head = D.head[i], tr = D.trend(i, t), title = D.title(i);
  const src = D.poster(i), page = D.tmdbPage(i);
  const img = src ? `<img src="${src}" alt="" loading="lazy" onerror="this.remove()">` : '';
  const tag = page ? 'a' : 'div', link = page ? ` href="${page}" target="_blank" rel="noopener"` : '';
  return `<${tag} class="card${hit ? ' hit' : ''}${src ? ' has-poster' : ''}" title="${esc(title)}"${link}>
    <div class="poster" style="--h:${(i * 47) % 360}"><span class="mono">${esc(D.titles ? initials(title) : '#' + i)}</span>${img}
      <span class="rank">${rank}</span>
      ${tr ? `<span class="trend ${tr > 0 ? 'up' : 'down'}">${tr > 0 ? '▲ rising' : '▼ fading'}</span>` : ''}</div>
    <div class="ttl">${esc(title)}</div>
    <div class="tags"><span class="tag ${head ? 'pop' : 'tail'}">${head ? 'Popular' : 'Long tail'}</span>${hit ? '<span class="tag hitt">watched</span>' : ''}</div>
  </${tag}>`;
}

function engineRow(e, list, truth, t, extra = '') {
  if (!list) return `<div class="erow"><div class="ehead"><span class="name"><span class="dot" style="background:${COLORS[e]}"></span>${e}</span>
    <span class="desc">not available: the group did not run DDC on ${bbName()} for this dataset</span></div></div>`;
  const hits = truth ? list.filter(i => truth.has(i)).length : null;
  const pop = list.filter(i => D.head[i]).length / list.length;
  return `<div class="erow"><div class="ehead"><span class="name"><span class="dot" style="background:${COLORS[e]}"></span>${e === 'Ours' ? 'Ours · C-TRP' : ename(e)}</span>
    <span class="desc">${engineDesc(e)}</span>
    <span class="stats">${hits !== null ? `<span>hits this ${stepWord()} <b>${hits}</b></span>` : ''}${extra}<span>popular <b>${pct(pop)}</b></span></span></div>
    <div class="cards">${list.map((i, r) => card(i, r + 1, truth, t)).join('')}</div></div>`;
}

// ------------------------------------------------------------------ SVG charts
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || mag * 10;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
function chart({ series = [], points = [], vlines = [], xLabel = '', yLabel = '', xFmt = v => v, yFmt = v => v,
  xReverse = false, xTicks = null, w = 900, h = 320, yZero = false, R = 190 }) {
  const all = [...series.flatMap(s => s.pts), ...points.map(p => [p.x, p.y])];
  let xs = all.map(p => p[0]).concat(vlines.map(v => v.x)), ys = all.map(p => p[1]);
  let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (yZero) y0 = Math.min(0, y0);
  const py = (y1 - y0) * 0.08 || 0.01; y0 -= yZero ? 0 : py; y1 += py;
  const px = (x1 - x0) * 0.03 || 0.5; x0 -= px; x1 += px;
  const L = 70, T = 16, B = 50, W = w - L - R, H = h - T - B;
  const X = v => L + (xReverse ? (x1 - v) : (v - x0)) / (x1 - x0) * W, Y = v => T + (y1 - v) / (y1 - y0) * H;
  let g = '';
  for (const v of niceTicks(y0, y1)) g += `<line x1="${L}" x2="${L + W}" y1="${Y(v)}" y2="${Y(v)}" stroke="#2a3342"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${yFmt(v)}</text>`;
  for (const v of (xTicks || niceTicks(x0, x1, 8))) g += `<text x="${X(v)}" y="${T + H + 20}" text-anchor="middle">${xFmt(v)}</text>`;
  g += `<line x1="${L}" x2="${L + W}" y1="${T + H}" y2="${T + H}" stroke="#3a4558"/>`;
  g += `<text x="${L + W / 2}" y="${h - 6}" text-anchor="middle">${esc(xLabel)}</text>`;
  g += `<text transform="translate(16 ${T + H / 2}) rotate(-90)" text-anchor="middle">${esc(yLabel)}</text>`;
  for (const v of vlines) {
    const vx = X(v.x), right = vx > L + W * 0.6;
    g += `<line x1="${vx}" x2="${vx}" y1="${T}" y2="${T + H}" stroke="${v.color || '#6b7586'}" stroke-dasharray="5 4"/>` +
      `<text x="${right ? vx - 6 : vx + 6}" y="${T + H - 8}" text-anchor="${right ? 'end' : 'start'}">${esc(v.label || '')}</text>`;
  }
  let ly = T + 8;
  for (const s of series) {
    const d = s.pts.map((p, k) => `${k ? 'L' : 'M'}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join('');
    g += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 3}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/>`;
    if (s.dots) for (const p of s.pts) g += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="3.5" fill="${s.color}"/>`;
    g += `<line x1="${L + W + 14}" x2="${L + W + 36}" y1="${ly}" y2="${ly}" stroke="${s.color}" stroke-width="3" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''}/><text class="lbl" x="${L + W + 42}" y="${ly + 4}">${esc(s.name)}</text>`;
    ly += 22;
  }
  for (const p of points) {
    const cx = X(p.x), cy = Y(p.y);
    g += p.shape === 'sq' ? `<rect x="${cx - 7}" y="${cy - 7}" width="14" height="14" fill="${p.color}"/>`
      : p.shape === 'ring' ? `<circle cx="${cx}" cy="${cy}" r="10" fill="none" stroke="${p.color}" stroke-width="3"/>`
        : `<circle cx="${cx}" cy="${cy}" r="7" fill="${p.color}"/>`;
    if (p.label) g += `<text class="lbl" x="${cx + 12}" y="${cy + (p.dy ?? -8)}">${esc(p.label)}</text>`;
  }
  return `<svg viewBox="0 0 ${w} ${h}" role="img">${g}</svg>`;
}

// ------------------------------------------------------------------ platform (A + B for one user)
const listCache = new Map();
function userLists(j, t) {
  const k = `${state.ds}|${state.bb}|${j}|${t}`;
  if (!listCache.has(k)) {
    const u = D.meta.users[j], seen = D.seenBefore(j, t), base = { bb: state.bb, seen, t, hu: u.hu };
    listCache.set(k, { base, uvec: D.userVec(state.bb, j), MF: D.recommend({ ...base, engine: 'MF', uvec: D.userVec(state.bb, j) }),
      DDC: hasDDC() ? D.recommend({ ...base, engine: 'DDC', uddc: D.userVec(state.bb, j, true) }) : null, ours: new Map() });
  }
  const L = listCache.get(k);
  if (!L.ours.has(state.rho)) L.ours.set(state.rho, D.recommend({ ...L.base, uvec: L.uvec, engine: 'C-TRP', rho: state.rho }));
  return { MF: L.MF, DDC: L.DDC, Ours: L.ours.get(state.rho) };
}
function cumulative(j, t) {
  const c = { MF: 0, DDC: 0, Ours: 0 };
  for (let s = 0; s <= t; s++) {
    const truth = D.truthAt(j, s); if (!truth.size) continue;
    const L = userLists(j, s);
    for (const e of Object.keys(c)) if (L[e]) c[e] += L[e].filter(i => truth.has(i)).length;
  }
  return c;
}
function orderedUsers() {
  const idx = D.meta.users.map((u, j) => j);
  if (state.order === 'id') return idx.sort((a, b) => D.meta.users[a].id - D.meta.users[b].id);
  const sh = D.replay.backbones[state.bb]._sample_hits, ours = sh[replayKey(nearestReplayRho(state.rho))], mf = sh.MF;
  return idx.sort((a, b) => (ours[b] - mf[b]) - (ours[a] - mf[a]) || D.meta.users[a].id - D.meta.users[b].id);
}
function fillUsers(top = false) {
  const sel = $('#user'), keep = top ? -1 : state.j;
  sel.innerHTML = orderedUsers().map(j => {
    const u = D.meta.users[j];
    return `<option value="${j}">user ${u.id} · ${u.test.length} titles in the test period</option>`;
  }).join('');
  sel.value = String(keep);
  if (sel.selectedIndex < 0) { sel.selectedIndex = 0; state.j = +sel.value; }
}
function renderPlatform() {
  const j = state.j, t = state.t, u = D.meta.users[j], truth = D.truthAt(j, t);
  $('#steplabel').textContent = stepLabel(t);
  const recent = u.recent.slice(0, 8).map(i => D.title(i)).join(' · ');
  const cum = cumulative(j, t), sh = D.replay.backbones[state.bb]._sample_hits, ok = replayKey(nearestReplayRho(state.rho));
  const whole = `whole test period (replay, ρ = ${nearestReplayRho(state.rho)}): ${bbName()} ${sh.MF[j]} · DDC ${sh.DDC ? sh.DDC[j] : 'n/a'} · Ours ${sh[ok][j]}`;
  $('#userinfo').innerHTML = `<b>user ${u.id}</b> · past viewing: <b>${pct(u.hu)}</b> popular titles ·
    watched <b>${truth.size}</b> titles this ${stepWord()} · hits so far (${stepWord()}s 1–${t + 1}):
    <span style="color:var(--mf)">${bbName()} ${cum.MF}</span> · <span style="color:var(--ddc)">DDC ${hasDDC() ? cum.DDC : 'n/a'}</span> · <span style="color:var(--ours)">Ours ${cum.Ours}</span>
    <span class="hint">· ${whole}</span>
    <div class="recent">Recently watched before the test period: ${esc(recent)}</div>`;
  const L = userLists(j, t);
  const show = state.view === 'all' ? ['MF', 'DDC', 'Ours'] : [state.view];
  $('#rows').innerHTML = show.map(e => engineRow(e, L[e], truth, t, `<span>so far <b>${cum[e]}</b></span>`)).join('');
  $('#platformfoot').innerHTML = `Users are listed ${state.order === 'gain' ? `with the biggest whole-period gain of Ours over ${bbName()} first (a showcase order, not a random sample); switch Order to see them by id` : 'by id'}.
    ${D.meta.users.length} sample users of ${D.meta.test_users} test users. ▲/▼: the title's count in the most recent ${D.meta.window_M.toLocaleString()} interactions rose/fell by ≥10% since the previous ${stepWord()}.
    Recommendations are computed in this browser at every step.`;
}

// ------------------------------------------------------------------ replay scoreboard (all test users)
function renderReplay() {
  const R = D.replay.backbones[state.bb], r = nearestReplayRho(state.rho), ok = replayKey(r);
  const engines = [['MF', bbName(), HEX.MF, ''], ['DDC', 'DDC', HEX.DDC, ''], ['TRP-frozen', 'TRP (frozen prior)', HEX['TRP-frozen'], '6 5'],
    [ok, `Ours (ρ = ${r})`, HEX.Ours, '']].filter(([k]) => R[k]);
  const cum = a => a.reduce((acc, v) => (acc.push((acc.at(-1) || 0) + v), acc), []);
  const items = R._truth_items.reduce((a, b) => a + b, 0), users = R._active.reduce((a, b) => a + b, 0);
  const n = R.MF.hits.length, half = Math.floor(n / 2);
  const sum = (k, a, b) => R[k].hits.slice(a, b).reduce((x, y) => x + y, 0);
  const rel = (k, base, a, b) => { const v = sum(k, a, b) / sum(base, a, b) - 1; return `${v >= 0 ? '+' : ''}${pct(v, 1)}`; };
  const gap = state.rview === 'gap', cumMF = cum(R.MF.hits);
  $('#replaylead').innerHTML = `All ${D.meta.test_users.toLocaleString()} test users · ${nSteps()} ${stepWord()}s ·
    ${users.toLocaleString()} user-${stepWord()}s · ${items.toLocaleString()} titles watched. Backbone: <b>${state.bb === 'mf' ? 'MF' : 'LightGCN'}</b>.
    Ours is shown at ρ = ${r} (replay was computed at ρ ∈ {0, 0.25, 0.5, 0.75, 1}; the Platform tab's ρ picks the nearest).
    <br><b>Hits vs ${bbName()}</b> — first half (${stepWord()}s 1–${half}): <b style="color:var(--ours)">${rel(ok, 'MF', 0, half)}</b>,
    second half (${stepWord()}s ${half + 1}–${n}): <b style="color:var(--ours)">${rel(ok, 'MF', half, n)}</b>.
    Refreshing the prior vs keeping it frozen: ${rel(ok, 'TRP-frozen', 0, half)} / ${rel(ok, 'TRP-frozen', half, n)}.`;
  document.querySelectorAll('#rview button').forEach(b => b.classList.toggle('on', b.dataset.rview === state.rview));
  $('#replaychart').innerHTML = chart({
    series: engines.filter(([k]) => !(gap && k === 'MF')).map(([k, nm, c, dash]) => ({ name: nm, color: c, dash,
      pts: cum(R[k].hits).map((v, t) => [t + 1, gap ? v - cumMF[t] : v]) })),
    vlines: [{ x: state.t + 1, label: `Platform: ${stepWord()} ${state.t + 1}`, color: '#ff8a3d88' }],
    xLabel: `${stepWord()} of the test period`, yLabel: gap ? `cumulative hits minus ${bbName()}` : 'cumulative hits (all test users)', yZero: true,
    yFmt: v => v.toLocaleString() });
  const rows = engines.map(([k, n]) => {
    const e = R[k], hits = e.hits.reduce((a, b) => a + b, 0), tail = e.tail_hits.reduce((a, b) => a + b, 0);
    const hs = e.head_share.reduce((a, v, t) => a + v * R._active[t], 0) / users;
    return `<tr class="${k === ok ? 'ours' : ''}"><td>${n}</td><td>${hits.toLocaleString()}</td><td>${pct(hits / items, 2)}</td><td>${tail.toLocaleString()}</td><td>${pct(hs)}</td></tr>`;
  });
  $('#replaytable').innerHTML = `<table class="t"><tr><th>engine</th><th>total hits</th><th>hits / titles watched</th><th>long-tail hits</th><th>popular share of top-20</th></tr>${rows.join('')}</table>`;
}

// ------------------------------------------------------------------ try it yourself
function renderTry() {
  const picks = state.picks[state.ds];
  if (state.tryStep === null || state.tryStep >= nSteps()) state.tryStep = 0;
  $('#trystep').innerHTML = D.meta.steps.map((s, t) => `<option value="${t}">${stepLabel(t)}</option>`).join('');
  $('#trystep').value = String(state.tryStep);
  $('#search').placeholder = D.titles ? 'Search a title… (e.g. Matrix, Toy Story)' : 'Douban has no titles: search by item number';
  $('#picks').innerHTML = picks.map(i => `<span class="chip">${esc(D.title(i))}<button data-rm="${i}" title="Remove">×</button></span>`).join('') || '<span class="hint">Nothing yet.</span>';
  $('#pickcount').textContent = `(${picks.length})`;
  $('#go').disabled = picks.length < 5;
  const c = D.counts[state.tryStep + 1];
  const top = [...c.keys()].filter(i => !picks.includes(i)).sort((a, b) => c[b] - c[a]).slice(0, 14);
  $('#quick').innerHTML = top.map(i => `<button data-add="${i}">${esc(D.title(i))}</button>`).join('');
  searchResults();
}
function searchResults() {
  const q = $('#search').value.trim().toLowerCase(), picks = state.picks[state.ds];
  if (!q) { $('#results').innerHTML = ''; return; }
  const out = [];
  for (let i = 0; i < D.ni && out.length < 14; i++) {
    if (picks.includes(i)) continue;
    if (D.title(i).toLowerCase().includes(q)) out.push(i);
  }
  $('#results').innerHTML = out.map(i => `<button data-add="${i}">${esc(D.title(i))}</button>`).join('') || '<span class="hint">No match.</span>';
}
function runTry() {
  const picks = state.picks[state.ds]; if (picks.length < 5) return;
  const t = state.tryStep, cu = D.coldUser(state.bb, picks), seen = new Set(picks);
  const base = { bb: state.bb, seen, t, hu: cu.hu };
  const L = { MF: D.recommend({ ...base, engine: 'MF', uvec: cu.uvec }), DDC: cu.uddc ? D.recommend({ ...base, engine: 'DDC', uddc: cu.uddc }) : null,
    Ours: D.recommend({ ...base, engine: 'C-TRP', uvec: cu.uvec, rho: state.rho }) };
  $('#tryinfo').innerHTML = `Your picks are <b>${pct(picks.filter(i => D.head[i]).length / picks.length)}</b> popular titles
    (smoothed estimate used for calibration: ${pct(cu.hu)}). "Now" = ${stepLabel(t)}. Ours uses ρ = ${state.rho.toFixed(2)}.`;
  $('#tryrows').innerHTML = ['MF', 'DDC', 'Ours'].map(e => engineRow(e, L[e], null, t)).join('');
}

// ------------------------------------------------------------------ operator knob
function renderOperator() {
  const S = D.static[state.bb], r = state.rho.toFixed(2), key = String(+r === 0 ? '0.0' : +r === 1 ? '1.0' : +r);
  const cur = S['C-TRP'][key], mf = S.MF;
  $('#oprho').value = state.rho; $('#oprhoval').textContent = r;
  const truth = mf.HeadRatio_truth;
  $('#optiles').innerHTML = [
    ['Accuracy · NDCG@20', cur['NDCG@20'].toFixed(4), `${cur['NDCG@20'] >= mf['NDCG@20'] ? '+' : ''}${pct(cur['NDCG@20'] / mf['NDCG@20'] - 1, 1)} vs ${bbName()} (${mf['NDCG@20'].toFixed(4)})`],
    ['Long-tail recall@20', cur['TailRecall@20'].toFixed(4), `${bbName()} ${mf['TailRecall@20'].toFixed(4)}${S.DDC ? ` · DDC ${S.DDC['TailRecall@20'].toFixed(4)}` : ''}`],
    ['Popular share of top-20', pct(cur['HeadRatio@20']), `users actually watch ${pct(truth)} popular titles`],
    ['Catalog coverage@20', pct(cur['Coverage@20'], 1), `${bbName()} ${pct(mf['Coverage@20'], 1)}`]]
    .map(([k, v, s]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${s}</div></div>`).join('');
  const curve = name => Object.entries(S[name]).map(([k, m]) => [m['HeadRatio@20'], m['NDCG@20'], +k]).sort((a, b) => a[2] - b[2]);
  const ours = curve('C-TRP'), cal = curve('CalBackbone');
  $('#opchart').innerHTML = chart({
    series: [{ name: 'Ours (C-TRP), ρ 0→1', color: HEX.Ours, pts: ours.map(p => [p[0], p[1]]), dots: true },
      { name: `${state.bb === 'mf' ? 'MF' : 'LightGCN'} + calibration only`, color: HEX.cal, pts: cal.map(p => [p[0], p[1]]), dots: true }],
    points: [{ x: mf['HeadRatio@20'], y: mf['NDCG@20'], color: HEX.MF, label: bbName() },
      ...(S.DDC ? [{ x: S.DDC['HeadRatio@20'], y: S.DDC['NDCG@20'], color: HEX.DDC, shape: 'sq', label: 'DDC', dy: 22 }] : []),
      { x: cur['HeadRatio@20'], y: cur['NDCG@20'], color: '#fff', shape: 'ring', label: `ρ = ${r}` }],
    vlines: [{ x: truth, label: "users' real share", color: HEX.truth }],
    xReverse: true, xLabel: 'popular share of top-20 (← more popular · less popular →)', yLabel: 'NDCG@20',
    xFmt: v => pct(v), yFmt: v => v.toFixed(3) });
  $('#opfoot').textContent = `Standard chronological test, all ${D.meta.test_users.toLocaleString()} test users, seed 0 (pipeline/export.py → static.json). ` +
    `The 3-seed means are on the Evidence tab.`;
}

// ------------------------------------------------------------------ cost
function renderCost(measured = null) {
  const B = D.meta.backbones[state.bb], R = D.replay.backbones[state.bb];
  const upd = R._prior_update_ms.slice(1), updMs = upd.reduce((a, b) => a + b, 0) / upd.length;
  const embMB = (D.ni * D.dim * 4 / 1e6).toFixed(1);
  const tiles = [
    ['Recount recent popularity (pipeline)', `${updMs.toFixed(1)} ms`, `mean over ${upd.length} ${stepWord()}s · counts over the last ${D.meta.window_M.toLocaleString()} interactions`],
    B.ddc ? ['Retrain DDC to move its popularity direction', `${B.ddc.refit_seconds.toFixed(0)} s`, `measured: ${B.ddc.epochs} epochs on train+valid (numpy port of src/ddc.py), CPU`]
      : ['Retrain DDC', 'n/a', `the group did not run DDC on ${bbName()} for this dataset`],
    ['Retrain the backbone', B.backbone_train_minutes ? `${B.backbone_train_minutes.toFixed(1)} min` : 'n/a', 'as logged in runs/<backbone>/result.json (group\'s machine)'],
    ['Item embeddings shipped to the browser', `${embMB} MB`, `${D.ni.toLocaleString()} items × ${D.dim} floats`]];
  if (measured) tiles.unshift(
    ['Recommend one user · MF (this browser)', `${measured.MF.toFixed(2)} ms`, `mean of ${measured.n}: score all items + top-20`],
    ['Recommend one user · Ours (this browser)', `${measured.Ours.toFixed(2)} ms`, `mean of ${measured.n}: + recent prior, head/tail pools, calibration`],
    ['Normalize a new prior (this browser)', `${measured.prior.toFixed(3)} ms`, `mean of ${measured.n}: log1p + standardize, all items`]);
  $('#costtiles').innerHTML = tiles.map(([k, v, s]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${esc(s)}</div></div>`).join('');
  $('#measurenote').textContent = measured ? `Measured ${measured.n} recommendations per engine just now on ${state.ds === 'ml1m' ? 'MovieLens-1M' : 'Douban'} · ${state.bb === 'mf' ? 'MF' : 'LightGCN'}.` : 'Timings below the line come from the offline pipeline.';
  $('#costtable').innerHTML = `<table class="t txt"><tr><th>to follow a new ${stepWord()}</th><th>what runs</th><th>retraining</th></tr>
    <tr class="ours"><td>Ours (TRP / C-TRP)</td><td>recount item popularity in the recent window, re-score</td><td>none</td></tr>
    <tr><td>DDC</td><td>its popularity direction comes from the training data; following new data means re-running the DDC fine-tuning (and the backbone for new interactions)</td><td>yes</td></tr>
    <tr><td>MF</td><td>static scores; new interactions need a retrain</td><td>yes</td></tr></table>`;
}
function measure() {
  // browsers round performance.now(), so time a whole batch and divide
  const n = 100, t = state.t;
  const bases = Array.from({ length: n }, (_, r) => {
    const j = (r * 7) % D.meta.users.length, u = D.meta.users[j];
    return { bb: state.bb, seen: D.seenBefore(j, t), t, hu: u.hu, uvec: D.userVec(state.bb, j) };
  });
  D.prior(t);
  const batch = fn => { const t0 = performance.now(); for (let r = 0; r < n; r++) fn(r); return (performance.now() - t0) / n; };
  const MF = batch(r => D.recommend({ ...bases[r], engine: 'MF' }));
  const Ours = batch(r => D.recommend({ ...bases[r], engine: 'C-TRP', rho: state.rho }));
  const prior = batch(() => priorFromCounts(D.counts[t + 1]));
  renderCost({ MF, Ours, prior, n });
}

// ------------------------------------------------------------------ evidence
function mdTable(tb, highlight = /TRP/) {
  if (!tb) return '';
  return `<table class="t"><tr>${tb.cols.map(c => `<th>${esc(c)}</th>`).join('')}</tr>${tb.rows.map(r =>
    `<tr class="${highlight.test(r[0]) ? 'ours' : ''}">${r.slice(0, tb.cols.length).map(c => `<td>${esc(c)}</td>`).join('')}</tr>`).join('')}</table>`;
}
function renderEvidence() {
  const h = EV.h1[state.ds], idx = h.window.map((_, k) => k + 1);
  const ser = [['cos_to_global', 'direction similarity', '#5b8cff'], ['spearman_proj_vs_windowpop', 'ranking power', '#ff8a3d'],
    ['head20_jaccard_vs_T1', 'top-20% overlap', '#34c3d9']];
  $('#h1chart').innerHTML = chart({
    series: ser.map(([k, n, c]) => ({ name: n, color: c, dots: true, pts: idx.map((x, k2) => [x, h[k][k2]]).filter(p => p[1] !== null) })),
    xTicks: idx, xFmt: v => h.window[v - 1], xLabel: 'time window (T1 … T10 = training, then valid, test)', yLabel: 'value', w: 760, h: 330,
    yFmt: v => v.toFixed(2) });
  $('#h1foot').textContent = 'direction similarity = cosine(window popularity direction, global direction) · ranking power = Spearman(global direction, the window\'s popularity) · overlap = Jaccard of top-20% items with T1. Source: results/h1_*.csv.';
  const runs = EV.tmall.runs.filter(r => r.split === state.split);
  const main = runs.find(r => r.seed === 2020 && r.mf_reg === 0);
  document.querySelectorAll('#split button').forEach(b => b.classList.toggle('on', b.dataset.split === state.split));
  $('#tmallbig').innerHTML = `<span class="${main.change >= 0 ? 'pos' : 'neg'}">${main.change >= 0 ? '+' : ''}${pct(main.change, 1)}</span>
    <small>DDC vs MF, MRR@10, paper's unregularized MF, seed 2020 · same code and data, only the split differs</small>`;
  $('#tmalltable').innerHTML = `<table class="t"><tr><th>MF setting</th><th>seed</th><th>MF</th><th>DDC</th><th>change</th></tr>${runs.map(r =>
    `<tr><td>${r.mf_reg ? 'L2 reg ' + r.mf_reg : 'no reg (paper)'}</td><td>${r.seed}</td><td>${r.mf_mrr10.toFixed(4)}</td><td>${r.ddc_mrr10.toFixed(4)}</td>
     <td class="${r.change >= 0 ? 'pos' : 'neg'}">${r.change >= 0 ? '+' : ''}${pct(r.change, 1)}</td></tr>`).join('')}</table>
    <p class="foot">${esc(EV.tmall.metric)}. Seed 2020 values are the notebook's printout (result files not included); seeds 1–2 from experiments/tmall/results.
    ${state.split === 'random' ? 'Only seed 2020 was run with the random split. The DDC paper reports about +13%.'
      : 'Mean over the 3 seeds: ' + [0, 0.001].map(reg => { const c = runs.filter(r => r.mf_reg === reg).map(r => r.change);
        const m = c.reduce((a, b) => a + b, 0) / c.length; return `${reg ? 'L2 reg' : 'no reg'} ${m >= 0 ? '+' : ''}${pct(m, 1)}`; }).join(', ') + '.'}</p>`;
  const F = EV.tables.final, key = Object.keys(F).find(k => (state.ds === 'ml1m') === /MovieLens/.test(k));
  $('#finaltable').innerHTML = `<p class="foot">${esc(key)} · source results/final.md</p>` + mdTable(F[key]);
  $('#gentable').innerHTML = mdTable(EV.tables.generality.table, /TRP/) + '<p class="foot">source results/generality.md</p>';
}

// ------------------------------------------------------------------ wiring
// front = what a viewer of the platform sees; back office = the analysis of the recommendation algorithms
const FRONT = ['platform', 'try'], BACK = ['replay', 'operator', 'cost', 'evidence'];
const modeOf = tab => (BACK.includes(tab) ? 'back' : 'front');
function setMode(mode, tab) {
  state.tab = tab || (mode === 'back' ? (state.lastBack || 'replay') : (state.lastFront || 'platform'));
  history.replaceState(null, '', mode === 'back' ? `#back-office/${state.tab}` : `#${state.tab}`);
  render();
}
function render() {
  const mode = modeOf(state.tab);
  state[mode === 'back' ? 'lastBack' : 'lastFront'] = state.tab;
  document.body.classList.toggle('back', mode === 'back');
  $('#modebtn').textContent = mode === 'back' ? '◂ Back to the platform' : 'Back office ▸';
  document.querySelectorAll('.tab').forEach(s => s.classList.toggle('on', s.id === `tab-${state.tab}`));
  document.querySelectorAll('#tabs button').forEach(b => b.classList.toggle('on', b.dataset.tab === state.tab));
  $('#rho').value = state.rho; $('#rhoval').textContent = state.rho.toFixed(2);
  $('#tryrho').value = state.rho; $('#tryrhoval').textContent = state.rho.toFixed(2);
  $('#tmdbcredit').hidden = !D.tmdb;
  ({ platform: renderPlatform, replay: renderReplay, try: renderTry, operator: renderOperator, cost: () => renderCost(), evidence: renderEvidence })[state.tab]();
}
async function switchDataset(ds) {
  $('#loading').classList.remove('off');
  if (!datasets[ds]) datasets[ds] = await Dataset.load(ds);
  D = datasets[ds]; state.ds = ds; state.t = Math.min(state.t, nSteps() - 1); state.tryStep = null;
  $('#tryrows').innerHTML = ''; $('#tryinfo').innerHTML = ''; listCache.clear();
  fillUsers(true); state.j = +$('#user').value; toFirstActive();
  $('#loading').classList.add('off'); render();
}
// when a user is picked, start at the first step in which they watched something
function toFirstActive() {
  const st = D.meta.users[state.j].test.map(([, s]) => s);
  if (st.length && !st.includes(state.t)) state.t = Math.min(...st);
}
function stop() { if (state.playing) { clearInterval(state.playing); state.playing = null; $('#play').textContent = '▶ Play'; } }
function go(t) { state.t = Math.max(0, Math.min(nSteps() - 1, t)); render(); }

document.addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  if (b.dataset.tab) { setMode(modeOf(b.dataset.tab), b.dataset.tab); }
  if (b.dataset.add) { const p = state.picks[state.ds]; p.push(+b.dataset.add); $('#search').value = ''; renderTry(); }
  if (b.dataset.rm) { const p = state.picks[state.ds]; p.splice(p.indexOf(+b.dataset.rm), 1); renderTry(); }
  if (b.dataset.split) { state.split = b.dataset.split; renderEvidence(); }
  if (b.dataset.rview) { state.rview = b.dataset.rview; renderReplay(); }
});
$('#prev').onclick = () => { stop(); go(state.t - 1); };
$('#next').onclick = () => { stop(); go(state.t + 1); };
$('#play').onclick = () => {
  if (state.playing) return stop();
  if (state.t >= nSteps() - 1) state.t = 0;
  $('#play').textContent = '❚❚ Pause';
  state.playing = setInterval(() => { if (state.t >= nSteps() - 1) stop(); else go(state.t + 1); }, 1500);
};
$('#user').onchange = e => { stop(); state.j = +e.target.value; toFirstActive(); render(); };
$('#order').onchange = e => { state.order = e.target.value; fillUsers(true); state.j = +$('#user').value; toFirstActive(); render(); };
$('#view').onchange = e => { state.view = e.target.value; render(); };
$('#rho').oninput = e => { state.rho = +e.target.value; render(); };
$('#oprho').oninput = e => { state.rho = +e.target.value; render(); };
$('#tryrho').oninput = e => {
  state.rho = +e.target.value; $('#tryrhoval').textContent = state.rho.toFixed(2);
  if ($('#tryrows').innerHTML) runTry();
};
$('#ds').onchange = e => { stop(); switchDataset(e.target.value); };
$('#bb').onchange = e => {
  state.bb = e.target.value; listCache.clear(); fillUsers(); state.j = +$('#user').value; render();
  if ($('#tryrows').innerHTML) runTry();
};
$('#search').oninput = searchResults;
$('#trystep').onchange = e => { state.tryStep = +e.target.value; renderTry(); };
$('#clearpicks').onclick = () => { state.picks[state.ds] = []; $('#tryrows').innerHTML = ''; $('#tryinfo').innerHTML = ''; renderTry(); };
$('#go').onclick = runTry;
$('#modebtn').onclick = () => { stop(); setMode(modeOf(state.tab) === 'back' ? 'front' : 'back'); };
// deep links: #try, #back-office, #back-office/cost …
function fromHash() {
  const h = location.hash.replace(/^#/, ''), [a, b] = h.split('/');
  if (a === 'back-office') state.tab = BACK.includes(b) ? b : 'replay';
  else if (FRONT.includes(a)) state.tab = a;
}
fromHash();
window.addEventListener('hashchange', () => { fromHash(); if (D) render(); });
$('#measure').onclick = measure;
document.addEventListener('keydown', e => {
  if (state.tab !== 'platform' || e.target.matches('input, select')) return;
  if (e.key === 'ArrowRight') { stop(); go(state.t + 1); }
  if (e.key === 'ArrowLeft') { stop(); go(state.t - 1); }
});

(async () => {
  try {
    EV = await (await fetch('data/evidence.json')).json();
    await switchDataset('ml1m');
    window.__app = { state, get D() { return D; } };
  } catch (err) {
    $('#loading').innerHTML = `Could not load data: ${esc(err.message)}<br><small>Serve this folder over http (python -m http.server), not file://</small>`;
    throw err;
  }
})();
