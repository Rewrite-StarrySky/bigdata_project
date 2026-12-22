// RecLab display page (the "Recommendation display" tab): one user, step by step, a frozen model (Before) next to
// Ours (After), computed live by engine.js. Loaded by app.js on the first visit to the tab; reads (never writes)
// RecLab's results in data/tracks/<track>/track.json and data/evidence.json. Uses RecLab's language and tooltip.
import { Dataset, K } from './engine.js';
import { tr } from '../i18n.js';

const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const tipA = s => `data-tip="${esc(s)}"`;           // RecLab's tooltip shows data-tip as plain text (newlines kept)
const pct = (x, d = 1) => `${x >= 0 ? '+' : '−'}${Math.abs(100 * x).toFixed(d)}%`;
const fmt = n => Number(n).toLocaleString();

// ------------------------------------------------------------------ state
const COL = { MF: 'var(--grey)', DDC: 'var(--s2)', Ours: 'var(--s1)', RecentPop: 'var(--s3)' };
const RHOS = [0, 0.25, 0.5, 0.75, 1];
const TRACK = { ml1m: 'ml-1m.A', douban: 'douban.A' };
const DSNAME = { ml1m: 'MovieLens-1M', douban: 'Douban' };
const SEED3 = 'NDCG@20 (3 seeds)';   // headline number: mean over 3 training seeds
const S = { ds: 'ml1m', bb: 'mf', pane: 'platform', base: 'MF', j: 0, t: 0, rho: 1, order: 'id', metric: SEED3, playing: null, tm: 0 };
const cache = {}, lists = new Map();
let D = null, TRK = null, EV = null, inited = false;

const nearRho = r => RHOS.reduce((a, b) => (Math.abs(b - r) < Math.abs(a - r) ? b : a));
const rkey = r => (r === 0 ? 'TRP' : `C-TRP ${r === 1 ? '1.0' : r}`);
const hasDDC = () => !!D.meta.backbones[S.bb].ddc;
const R = () => D.replay.backbones[S.bb];
const nSteps = () => D.meta.steps.length;
const week = () => D.meta.step_name === 'week';
const stepName = () => (week() ? tr('week', '週') : tr('month', '個月'));
const thisStep = () => (week() ? tr('this week', '這週') : tr('this month', '這個月'));
const stepLabel = t => (week() ? D.meta.steps[t].start : D.meta.steps[t].start.slice(0, 7));
const bbName = () => (S.bb === 'mf' ? 'MF' : 'LightGCN');
const onTab = () => $('#tab-display')?.classList.contains('on');

// ------------------------------------------------------------------ recommendations for sample user j at step t (timed)
function timed(f) { const t0 = performance.now(), v = f(); return { list: v, ms: performance.now() - t0 }; }
function listsFor(j, t) {
  const key = `${S.ds}|${S.bb}|${j}|${t}`;
  if (!lists.has(key)) {
    const u = D.meta.users[j], seen = D.seenBefore(j, t), uvec = D.userVec(S.bb, j);
    lists.set(key, { seen, uvec, hu: u.hu, ours: new Map(),
      MF: timed(() => D.recommend({ bb: S.bb, engine: 'MF', uvec, seen, t })),
      DDC: hasDDC() ? timed(() => D.recommend({ bb: S.bb, engine: 'DDC', uddc: D.userVec(S.bb, j, true), seen, t })) : null });
  }
  const L = lists.get(key);
  if (!L.ours.has(S.rho)) L.ours.set(S.rho, timed(() => D.recommend({ bb: S.bb, engine: 'C-TRP', uvec: L.uvec, seen: L.seen, t, hu: L.hu, rho: S.rho })));
  return { MF: L.MF, DDC: L.DDC, Ours: L.ours.get(S.rho) };
}
function cumulative(j, t) {
  const c = { MF: 0, DDC: 0, Ours: 0 };
  for (let s = 0; s <= t; s++) {
    const truth = D.truthAt(j, s); if (!truth.size) continue;
    const L = listsFor(j, s);
    for (const e of Object.keys(c)) if (L[e]) c[e] += L[e].list.filter(i => truth.has(i)).length;
  }
  return c;
}

// ------------------------------------------------------------------ SVG charts
function niceMax(v) { const p = 10 ** Math.floor(Math.log10(v || 1)); return Math.ceil(v / p) * p; }
function lineChart({ xs, series, vline = null, yMax = null, yFmt = v => fmt(v), h = 210, w = 360, tipRow }) {
  const L = 44, Rr = 8, T = 8, B = 24, iw = w - L - Rr, ih = h - T - B;
  const top = yMax ?? niceMax(Math.max(...series.flatMap(s => s.vals.filter(v => v != null))));
  const x = k => L + (xs.length === 1 ? 0 : (k / (xs.length - 1)) * iw), y = v => T + ih - (v / top) * ih;
  let g = '';
  for (let i = 0; i <= 4; i++) {
    const v = (top * i) / 4;
    g += `<line x1="${L}" x2="${w - Rr}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/><text x="${L - 6}" y="${y(v) + 3.5}" text-anchor="end" font-size="10" fill="var(--muted)">${yFmt(v)}</text>`;
  }
  const ticks = Math.min(5, xs.length);
  for (let i = 0; i < ticks; i++) {
    const k = Math.round((i / Math.max(1, ticks - 1)) * (xs.length - 1));
    g += `<text x="${x(k)}" y="${h - 6}" text-anchor="${i === 0 ? 'start' : i === ticks - 1 ? 'end' : 'middle'}" font-size="10" fill="var(--muted)">${esc(xs[k])}</text>`;
  }
  if (vline != null) g += `<line x1="${x(vline)}" x2="${x(vline)}" y1="${T}" y2="${T + ih}" stroke="var(--text2)" stroke-dasharray="3 3"/>`;
  for (const s of series) {
    const pts = s.vals.map((v, k) => (v == null ? null : `${x(k).toFixed(1)},${y(v).toFixed(1)}`)).filter(Boolean);
    g += `<polyline points="${pts.join(' ')}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
    if (vline != null && s.vals[vline] != null) g += `<circle cx="${x(vline)}" cy="${y(s.vals[vline])}" r="4" fill="${s.color}" stroke="var(--surface)" stroke-width="2"/>`;
  }
  const bw = iw / Math.max(1, xs.length - 1);
  for (let k = 0; k < xs.length; k++) g += `<rect x="${x(k) - bw / 2}" y="${T}" width="${bw}" height="${ih}" fill="transparent" ${tipA(tipRow(k))}/>`;
  return `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img">${g}</svg>`;
}
const legend = items => items.map(([n, c]) => `<span><i class="ln" style="background:${c}"></i>${esc(n)}</span>`).join('');
function hbars(rows, { fmtv, w = 520, rowH = 26, labelW = 200 }) {
  const top = Math.max(...rows.map(r => r.v).filter(v => v != null), 1e-9), iw = w - labelW - 70;
  const g = rows.map((r, k) => {
    const y = 3 + k * rowH, bw = r.v == null ? 0 : Math.max(2, (r.v / top) * iw);
    return `<g ${tipA(`${r.name}\n${r.tip || ''}`)}><text x="${labelW - 8}" y="${y + rowH / 2 + 4}" text-anchor="end" font-size="11.5" fill="var(--text)" font-weight="${r.ours ? 700 : 400}">${esc(r.name)}</text>
      <rect x="${labelW}" y="${y + 5}" width="${bw}" height="${rowH - 10}" rx="4" fill="${r.color}"/>
      <text x="${labelW + bw + 6}" y="${y + rowH / 2 + 4}" font-size="11" fill="var(--text2)">${r.v == null ? '—' : fmtv(r.v)}</text>
      <rect x="0" y="${y}" width="${w}" height="${rowH}" fill="transparent"/></g>`;
  }).join('');
  return `<svg viewBox="0 0 ${w} ${rows.length * rowH + 6}" width="100%" role="img">${g}</svg>`;
}

// ------------------------------------------------------------------ ① platform: poster rows
// recent-popularity sparkline of item i over the last few steps up to t (the same counts Ours uses)
function spark(i, t) {
  const from = Math.max(0, t - 5), v = [];
  for (let s = from; s <= t; s++) v.push(D.counts[s + 1][i]);
  const lo = Math.min(...v), hi = Math.max(...v), w = 54, h = 16, rising = D.trend(i, t) > 0;
  const pts = v.map((c, k) => `${((k / Math.max(1, v.length - 1)) * (w - 2) + 1).toFixed(1)},${(hi === lo ? h / 2 : h - 2 - ((c - lo) / (hi - lo)) * (h - 4)).toFixed(1)}`).join(' ');
  return `<svg class="spark" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" aria-hidden="true"><polyline points="${pts}" fill="none" stroke="${rising ? 'var(--warn)' : 'var(--grey)'}" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"/></svg>`;
}
function splitTitle(t) { const m = t.match(/^(.*)\s\((\d{4})\)$/); return m ? [m[1].replace(/^(.*), (The|A|An)$/, '$2 $1'), m[2]] : [t, '']; }
function poster(i, r, truth, t) {
  const hit = truth.has(i), head = D.head[i], title = D.title(i), [name, year] = splitTitle(title), src = D.poster(i), trd = D.trend(i, t);
  const tipText = `${title}\n#${r} · ${head ? tr('popular', '熱門') : tr('niche (long tail)', '冷門')} · ${trd > 0 ? tr('rising', '正在變紅') : trd < 0 ? tr('fading', '退燒中') : tr('steady', '持平')}${hit ? `\n✓ ${tr('watched ' + thisStep(), thisStep() + '真的看了')}` : ''}`;
  return `<div class="pcard${hit ? ' hit' : ''}" ${tipA(tipText)}>
    <div class="poster" style="--h:${(i * 47) % 360}">
      <div class="ph"><span class="pt">${esc(name)}</span><span class="py">${esc(year)}</span></div>
      ${src ? `<img src="${src}" alt="${esc(title)}" loading="lazy" onerror="this.remove()">` : ''}
      ${hit ? '<span class="chk">✓</span>' : ''}
    </div>
    <div class="pmeta"><span class="badge ${head ? 'pop' : 'niche'}">${head ? tr('POPULAR', '熱門') : tr('NICHE', '冷門')}</span>${trd ? `<span class="trend ${trd > 0 ? 'up' : 'down'}">${trd > 0 ? tr('↑ rising', '↑ 變紅') : tr('↓ fading', '↓ 退燒')}</span>` : ''}${spark(i, t)}</div>
  </div>`;
}
function chips(L, truth) {
  const list = L.list, hits = list.filter(i => truth.has(i)), niche = hits.filter(i => !D.head[i]).length, pop = list.filter(i => D.head[i]).length;
  const c = (k, v) => `<span class="chip">${k} <b>${v}</b></span>`;
  return c(tr(`watched ${thisStep()}`, `${thisStep()}看了`), hits.length) + c(tr('of them niche', '其中冷門'), niche) +
    c(tr('popular items', '熱門片'), `${pop}/${K}`) + c(tr('computed in', '計算時間'), `${L.ms.toFixed(1)} ms`);
}
function orderedUsers() {
  const idx = D.meta.users.map((_, j) => j);
  if (S.order === 'id') return idx.sort((a, b) => D.meta.users[a].id - D.meta.users[b].id);
  const sh = R()._sample_hits, o = sh[rkey(nearRho(S.rho))], m = sh.MF;
  return idx.sort((a, b) => (o[b] - m[b]) - (o[a] - m[a]) || D.meta.users[a].id - D.meta.users[b].id);
}
function fillUsers() {
  const sh = R()._sample_hits, o = sh[rkey(nearRho(S.rho))];
  $('#dp-order').options[1].textContent = tr('Showcase: biggest gain of Ours first', '精選：Ours 多命中最多的排前面');
  $('#dp-order').options[0].textContent = tr('By user id', '依使用者編號');
  $('#dp-user').innerHTML = orderedUsers().map(j => {
    const u = D.meta.users[j], act = new Set(u.test.map(x => x[1])).size;
    return `<option value="${j}">${tr('user', '使用者')} ${u.id} · ${tr(`active ${act} ${week() ? 'weeks' : 'months'}`, `活躍 ${act} ${stepName()}`)} · ${tr('whole period', '全期命中')} ${bbName()} ${sh.MF[j]} / DDC ${sh.DDC ? sh.DDC[j] : '—'} / Ours ${o[j]}</option>`;
  }).join('');
  $('#dp-user').value = String(S.j);
}
const BASEDESC = {
  MF: () => tr(`${bbName()} (trained once, frozen)`, `${bbName()}（只訓練一次，之後凍結）`),
  DDC: () => tr('DDC, KDD 2026 (static debiasing, trained once)', 'DDC，KDD 2026（靜態去偏，只訓練一次）'),
};
function renderPlatform() {
  const j = S.j, t = S.t, u = D.meta.users[j], truth = D.truthAt(j, t), L = listsFor(j, t);
  if (S.base === 'DDC' && !hasDDC()) S.base = 'MF';
  document.querySelectorAll('#dp-base button').forEach(b => {
    b.classList.toggle('on', b.dataset.e === S.base); b.disabled = b.dataset.e === 'DDC' && !hasDDC();
    b.title = b.disabled ? tr(`No DDC run on ${bbName()} for this dataset`, `這個資料集的 ${bbName()} 沒有 DDC 結果`) : '';
  });
  $('#dp-base button[data-e="MF"]').textContent = bbName();
  $('#dp-step').textContent = stepLabel(t);
  $('#dp-next').textContent = week() ? tr('Next week ▶', '下一週 ▶') : tr('Next month ▶', '下個月 ▶');
  $('#dp-play').textContent = S.playing ? tr('⏸ Pause', '⏸ 暫停') : tr('▶ Play', '▶ 自動播放');
  $('#dp-prev').disabled = $('#dp-first').disabled = t === 0; $('#dp-next').disabled = t === nSteps() - 1;
  $('#dp-first').title = tr('Back to the first step', '回到第一期');
  $('#dp-userline').innerHTML = tr(
    `${DSNAME[S.ds]} · ${week() ? 'week' : 'month'} ${t + 1}/${nSteps()} · this user's past viewing is <b>${Math.round(100 * u.hu)}%</b> popular titles · watched <b>${truth.size}</b> titles ${thisStep()}`,
    `${DSNAME[S.ds]} · 第 ${t + 1}/${nSteps()} ${stepName()} · 這位使用者歷史上 <b>${Math.round(100 * u.hu)}%</b> 看的是熱門片 · ${thisStep()}看了 <b>${truth.size}</b> 部`);
  $('#dp-beforettl').textContent = `${tr('Before', '之前')} · ${BASEDESC[S.base]()}`;
  $('#dp-beforechips').innerHTML = chips(L[S.base], truth);
  $('#dp-before').innerHTML = L[S.base].list.map((i, r) => poster(i, r + 1, truth, t)).join('');
  $('#dp-afterttl').textContent = `${tr('After', '之後')} · ${tr(`Ours (same frozen ${bbName()} + ${week() ? "this week's" : "this month's"} popularity, ρ = ${S.rho.toFixed(2)})`, `Ours（同一個凍結的 ${bbName()} ＋${thisStep()}的熱門度，ρ = ${S.rho.toFixed(2)}）`)}`;
  $('#dp-afterchips').innerHTML = chips(L.Ours, truth);
  $('#dp-after').innerHTML = L.Ours.list.map((i, r) => poster(i, r + 1, truth, t)).join('');
  const cum = cumulative(j, t);
  $('#dp-ucum').innerHTML = ['MF', 'DDC', 'Ours'].map(e => `<div class="tile"><div class="k"><span class="sw" style="background:${COL[e]}"></span>${e === 'MF' ? bbName() : e === 'Ours' ? `Ours ρ=${S.rho.toFixed(2)}` : e}</div><div class="v">${L[e] ? cum[e] : '—'}</div><div class="s">${tr(`this user's hits up to ${stepLabel(t)}`, `這位使用者到 ${stepLabel(t)} 累積命中`)}</div></div>`).join('');
  const posters = D.tmdb && Object.keys(D.tmdb.items || {}).length;
  $('#dp-pfoot').innerHTML = tr(
    `✓ = the user really watched it ${thisStep()} (lists are made at its start, excluding everything watched before). ↑ rising / ↓ fading: its count over the latest window went up / down by at least 10% (and 2 interactions) since the previous step; the line is its recent popularity. Models are trained once; Ours only re-counts what is popular each step. <b>${S.order === 'showcase' ? 'Showcase order: users with the biggest gain of Ours come first; use Random user for a typical case.' : 'Users listed by id.'}</b> ${D.meta.users.length} sample users of ${fmt(D.meta.test_users)} test users; seed 0. Popular = top 20% of titles by train+valid interactions (RecLab's long-tail metrics use another cut: the titles that make up 80% of interactions).`,
    `✓ = 這位使用者${thisStep()}真的看了（清單在這期開始時產生，並排除之前看過的）。↑ 變紅／↓ 退燒：最近時間窗的互動數比上一期多／少至少 10%（且至少 2 筆）；折線是最近的熱門度。模型只訓練一次；Ours 只是每期重新計算現在什麼熱門。<b>${S.order === 'showcase' ? '精選排序：Ours 多命中最多的使用者排在前面；按「隨機使用者」看一般情況。' : '依使用者編號排序。'}</b>共 ${D.meta.users.length} 位抽樣使用者（全部 ${fmt(D.meta.test_users)} 位測試使用者），seed 0。熱門 = 依訓練＋驗證互動數排前 20% 的電影（RecLab 的長尾指標用另一個切法：占 80% 互動的熱門品項）。`) +
    (posters ? ' ' + tr('Movie posters from TMDB. This product uses the TMDB API but is not endorsed or certified by TMDB.', '電影海報來自 TMDB。本產品使用 TMDB API，但未經 TMDB 背書或認證。') : '');
  renderReplay();
}
function renderReplay() {
  const rp = R(), ok = rkey(nearRho(S.rho)), xs = D.meta.steps.map((_, k) => stepLabel(k));
  const cumv = a => a.reduce((acc, v) => (acc.push((acc.length ? acc[acc.length - 1] : 0) + v), acc), []);
  const ser = [['MF', rp.MF], ['DDC', rp.DDC], ['Ours', rp[ok]]].filter(([, r]) => r).map(([e, r]) => ({ e, name: e === 'Ours' ? `Ours ρ=${nearRho(S.rho)}` : e === 'MF' ? bbName() : e, color: COL[e], vals: cumv(r.hits), tail: cumv(r.tail_hits) }));
  $('#dp-cumlegend').innerHTML = legend(ser.map(s => [s.name, s.color]));
  $('#dp-cumchart').innerHTML = lineChart({ xs, series: ser, vline: S.t, yFmt: v => (v >= 1000 ? `${(v / 1000).toFixed(v % 1000 ? 1 : 0)}k` : v),
    tipRow: k => `${xs[k]}${ser.map(s => `\n${s.name}: ${fmt(s.vals[k])}`).join('')}` });
  const at = s => s.vals[S.t], mf = ser.find(s => s.e === 'MF'), o = ser.find(s => s.e === 'Ours'), dd = ser.find(s => s.e === 'DDC');
  const tile = (k, v, s) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${s}</div></div>`;
  $('#dp-cumkpi').innerHTML = tile(`Ours vs ${bbName()}`, pct(at(o) / at(mf) - 1), `${fmt(at(o))} vs ${fmt(at(mf))}`) +
    tile(`DDC vs ${bbName()}`, dd ? pct(at(dd) / at(mf) - 1) : '—', dd ? `${fmt(at(dd))} vs ${fmt(at(mf))}` : tr('no DDC run', '沒有 DDC')) +
    tile(tr('Niche hits · Ours', '冷門命中 · Ours'), fmt(o.tail[S.t]), `${bbName()} ${fmt(mf.tail[S.t])}${dd ? ` · DDC ${fmt(dd.tail[S.t])}` : ''}`);
  $('#dp-cumnote').innerHTML = tr(
    `All ${fmt(D.meta.test_users)} test users, up to ${stepLabel(S.t)}: each step every active test user gets a top-20; a hit is a title watched that step. Ours at the nearest pre-computed ρ (${nearRho(S.rho)}). Hits are counted step by step, so this is not the same number as RecLab's NDCG@20 (Dashboard).`,
    `全部 ${fmt(D.meta.test_users)} 位測試使用者，到 ${stepLabel(S.t)} 為止：每期為有活動的使用者產生前 20 名，命中 = 該期真的看了。Ours 用最接近的已計算 ρ（${nearRho(S.rho)}）。這是逐期累積命中數，和 Dashboard 的 RecLab NDCG@20 不是同一個數字。`);
  $('#dp-rhoval').textContent = `ρ = ${S.rho.toFixed(2)}`;
  $('#dp-rhonote').innerHTML = tr(`ρ only changes Ours: popular titles in its top-20 = round(20 × [1 − ρ × (1 − the user's past share of popular titles)]). ρ = 0 is TRP (accuracy first); ρ = 1 matches the user's own taste.`,
    `ρ 只影響 Ours：前 20 名裡的熱門片數 = round(20 × [1 − ρ × (1 − 這位使用者歷史上看熱門片的比例)])。ρ = 0 就是 TRP（準確優先）；ρ = 1 照使用者自己的口味。`);
}

// Dashboard: the same methods on RecLab's protocol-A track
const MET1 = [['NDCG@20', true], ['Recall@20', true], ['APLT@20', true], ['PopREO@20', false], ['UGF@20', false]];
// 3-seed means from the group's paper-protocol table (MF backbone only); RecentPop has no training seed, so its single run is its mean
const FINAL = () => EV.tables.final[Object.keys(EV.tables.final).find(k => k.startsWith(S.ds === 'ml1m' ? 'MovieLens' : 'Douban'))];
const SEEDROW = { mf: 'MF', ddc: 'DDC', trp: 'TRP', 'ctrp0.25': 'C-TRP (ρ=0.25)', 'ctrp0.5': 'C-TRP (ρ=0.5)', 'ctrp1.0': 'C-TRP (ρ=1)' };
function seed3(r) {
  if (r.id === 'recentpop') return r.agg['NDCG@20'];
  const v = FINAL().rows.find(x => x[0] === SEEDROW[r.id.replace('case:mf_', '')]);
  return v ? parseFloat(v[1]) : null;
}
function renderDash() {
  const has3 = S.bb === 'mf', MET = has3 ? [[SEED3, true], ...MET1] : MET1;
  const metric = !has3 && S.metric === SEED3 ? 'NDCG@20' : S.metric;   // LightGCN has no 3-seed table; the choice comes back with MF
  const bb = S.bb, run = id => TRK.runs.find(r => r.id === id);
  const rows = [
    [`case:${bb}_mf`, `${bbName()} (project)`, COL.MF], [`case:${bb}_ddc`, 'DDC (KDD 2026)', COL.DDC], [`case:${bb}_trp`, 'Ours · TRP (ρ = 0)', COL.Ours, 1],
    [`case:${bb}_ctrp0.25`, 'Ours · C-TRP ρ = 0.25', COL.Ours, 1], [`case:${bb}_ctrp0.5`, 'Ours · C-TRP ρ = 0.5', COL.Ours, 1], [`case:${bb}_ctrp1.0`, 'Ours · C-TRP ρ = 1', COL.Ours, 1],
    ['recentpop', 'RecentPop (RecLab, tuned)', COL.RecentPop]].map(([id, name, color, ours]) => ({ r: run(id), name, color, ours })).filter(x => x.r);
  const hi = MET.find(m => m[0] === metric)[1], val = (x, m) => (m === SEED3 ? seed3(x.r) : x.r.agg[m]);
  const mname = m => (m === SEED3 ? tr(SEED3, 'NDCG@20（3 seed 平均）') : has3 && m === 'NDCG@20' ? tr('NDCG@20 (seed 0)', 'NDCG@20（seed 0）') : m);
  $('#dp-mseg').innerHTML = MET.map(([m, h]) => `<button data-m="${m}" class="${m === metric ? 'on' : ''}">${mname(m)} ${h ? '▲' : '▼'}</button>`).join('');
  $('#dp-dashsub').innerHTML = tr(`${TRK.dataset} · protocol A (time split 80/10/10) · ${fmt(TRK.evalUsers)} test users · one fixed test period · ${metric === SEED3 ? "from the group's 3-seed experiments" : 'scored by the RecLab engine, seed 0'}. ${mname(metric)}: ${hi ? '▲ high' : '▼ low (fairer)'}.`,
    `${TRK.dataset} · 協定 A（依時間 80/10/10）· ${fmt(TRK.evalUsers)} 位測試使用者 · 固定測試期 · ${metric === SEED3 ? '來自組內 3 個 seed 的實驗' : '由 RecLab 引擎評分，seed 0'}。${mname(metric)}：${hi ? '▲ high' : '▼ low（越公平）'}。`);
  const mf = val(rows[0], metric);
  $('#dp-dashchart').innerHTML = hbars(rows.map((x, k) => ({ name: x.name, v: val(x, metric), color: x.color, ours: x.ours,
    tip: `${mname(metric)} ${val(x, metric)?.toFixed(4) ?? '—'}${k && mf && val(x, metric) != null ? ` · vs ${bbName()} ${pct(val(x, metric) / mf - 1)}` : ''}` })), { fmtv: v => v.toFixed(4) });
  $('#dp-dashtable').innerHTML = `<table class="t"><tr><th>${tr('method', '方法')}</th>${MET.map(([m, h]) => `<th>${mname(m)} ${h ? '▲' : '▼'}</th>`).join('')}</tr>${rows.map(x =>
    `<tr class="${x.ours ? 'ours' : ''}"><td><span class="swatch" style="background:${x.color}"></span>${esc(x.name)}</td>${MET.map(([m]) => `<td>${val(x, m) == null ? '—' : val(x, m).toFixed(4)}</td>`).join('')}</tr>`).join('')}</table>`;
  $('#dp-dashfoot').innerHTML = tr(`Read from RecLab's reference results (track ${TRACK[S.ds]}); nothing is recomputed here. ${has3 ? "The 3-seed column is the group's mean over 3 training seeds (RecentPop has no random training, so it has one value); the other columns are seed 0. " : 'Seed 0. '}<a href="#leaderboard">Full leaderboard and significance tests →</a>`,
    `讀自 RecLab 的參考結果（評測軌 ${TRACK[S.ds]}），這裡不重算。${has3 ? '「3 seed 平均」是組內 3 次訓練的平均（RecentPop 沒有隨機訓練，只有一個值）；其他欄是 seed 0。' : 'seed 0。'}<a href="#leaderboard">完整排行榜與顯著性檢定 →</a>`);
}

// ------------------------------------------------------------------ ② drift
function topAt(t, n = 10) {
  const c = D.counts[t + 1], idx = Array.from(c.keys()).sort((a, b) => c[b] - c[a] || a - b).slice(0, n), tot = c.reduce((a, b) => a + b, 0);
  return idx.map(i => ({ i, share: c[i] / tot }));
}
function renderDrift() {
  $('#dp-tm').max = String(nSteps() - 1); S.tm = Math.min(S.tm, nSteps() - 1); $('#dp-tm').value = String(S.tm);
  const A = topAt(0), Bt = topAt(S.tm), inA = new Set(A.map(x => x.i));
  $('#dp-tmlabel').textContent = stepLabel(S.tm);
  $('#dp-tmfirst').textContent = tr(`First ${week() ? 'week' : 'month'} of the test period (${stepLabel(0)})`, `測試期第一${week() ? '週' : '個月'}（${stepLabel(0)}）`);
  $('#dp-tmsel').textContent = tr(`Selected: ${stepLabel(S.tm)}`, `選擇的時間：${stepLabel(S.tm)}`);
  const li = (x, hl) => `<li class="${hl ? 'new' : ''}"><span>${esc(D.title(x.i))}</span><span>${(1000 * x.share).toFixed(1)}‰</span></li>`;
  $('#dp-tmA').innerHTML = A.map(x => li(x, false)).join('');
  $('#dp-tmB').innerHTML = Bt.map(x => li(x, !inA.has(x.i))).join('');
  $('#dp-tmfoot').innerHTML = tr(`Top 10 by share of the most recent ${fmt(D.meta.window_M)} interactions before each step (the window Ours re-counts). Highlighted = not in the first step's top 10.${D.titles ? '' : ' Douban has no titles in this data, so items show as ids.'}`,
    `依每期開始前最近 ${fmt(D.meta.window_M)} 筆互動中的占比排前 10（就是 Ours 每期重新計算的時間窗）。底色 = 不在第一期前 10 名。${D.titles ? '' : 'Douban 資料沒有片名，所以顯示編號。'}`);
  $('#dp-driftlead').innerHTML = tr("DDC learns one popularity direction from the training data and pushes users away from it. When the hits change, it removes yesterday's popularity. Ours instead re-counts what is popular now.",
    'DDC 從訓練資料學一個「熱門方向」，再把使用者推離它。熱門片換了以後，它去掉的是昨天的熱門度。Ours 則是每期重新計算現在什麼熱門。');
  const h = EV.h1[S.ds], xs = h.window.map(w => (w === 'valid' ? tr('valid', '驗證') : w === 'test' ? tr('test', '測試') : w));
  const ser = [{ name: tr('ranking power of the training-time direction', '訓練時熱門方向的排序能力'), color: COL.DDC, vals: h.spearman_proj_vs_windowpop },
    { name: tr('top-20% overlap with the first window', '和第一個時間窗前 20% 的重疊率'), color: COL.MF, vals: h.head20_jaccard_vs_T1 }];
  $('#dp-h1legend').innerHTML = legend(ser.map(s => [s.name, s.color]));
  $('#dp-h1chart').innerHTML = lineChart({ xs, series: ser, yMax: 1, yFmt: v => v.toFixed(2), w: 520, h: 220,
    tipRow: k => `${xs[k]} · ${h.start[k]} → ${h.end[k]}${ser.map(s => `\n${s.name}: ${s.vals[k] == null ? '—' : s.vals[k].toFixed(3)}`).join('')}` });
  const sp = h.spearman_proj_vs_windowpop;
  $('#dp-h1foot').innerHTML = tr(`Spearman correlation between items' position along DDC's popularity direction and their real popularity in each window (1 = still ranks the hits perfectly): ${sp[0].toFixed(2)} → ${sp[sp.length - 1].toFixed(2)} on ${DSNAME[S.ds]}. From the group's experiments.`,
    `品項在 DDC 熱門方向上的位置，和各時間窗真實熱門度的 Spearman 相關（1 = 仍能完美排出熱門片）：${DSNAME[S.ds]} 從 ${sp[0].toFixed(2)} 變成 ${sp[sp.length - 1].toFixed(2)}。來自組內實驗。`);
  const runs = EV.tmall.runs, f = (split, reg) => runs.find(r => r.split === split && r.mf_reg === reg && r.seed === 2020);
  const tile = (k, v, s) => `<div class="tile"><div class="k">${k}</div><div class="v ${v.startsWith('+') ? 'pos' : 'neg'}">${v}</div><div class="s">${s}</div></div>`;
  $('#dp-tmallbig').innerHTML = tile(tr('Random split (as in the DDC paper)', '隨機切分（DDC 論文的設定）'), pct(f('random', 0).change), tr('DDC vs MF, MRR@10, seed 2020', 'DDC vs MF，MRR@10，seed 2020')) +
    tile(tr('Time split (deployment)', '依時間切分（實際上線）'), pct(f('chronological', 0).change), tr('same code, same data', '同一份程式、同一份資料'));
  $('#dp-tmalltable').innerHTML = `<table class="t"><tr><th>${tr('split', '切分')}</th><th>${tr('MF L2 reg', 'MF L2 正則')}</th><th>seed</th><th>MF</th><th>DDC</th><th>${tr('change', '變化')}</th></tr>${runs.map(r =>
    `<tr><td>${r.split === 'random' ? tr('random', '隨機') : tr('time', '依時間')}</td><td>${r.mf_reg}</td><td>${r.seed}</td><td>${r.mf_mrr10.toFixed(4)}</td><td>${r.ddc_mrr10.toFixed(4)}</td><td class="${r.change >= 0 ? 'pos' : 'neg'}">${pct(r.change)}</td></tr>`).join('')}</table>`;
  $('#dp-tmallfoot').innerHTML = tr(`The DDC paper reports ${esc(EV.tmall.paper_random_split_gain)}. With L2-regularised MF the time-split change is about +1%. Run with DDC's official code by the group.`,
    'DDC 論文報告約 +13%。MF 加 L2 正則時，依時間切分的變化約 +1%。由組內用 DDC 官方程式執行。');
}

// ------------------------------------------------------------------ ③ results
function renderResults() {
  const rp = R(), eng = ['MF', 'DDC', 'TRP-frozen', 'TRP', 'C-TRP 0.25', 'C-TRP 0.5', 'C-TRP 0.75', 'C-TRP 1.0'].filter(e => rp[e]);
  const sum = a => a.reduce((x, y) => x + y, 0), mf = sum(rp.MF.hits);
  const nm = e => ({ MF: bbName(), DDC: 'DDC (KDD 2026)', 'TRP-frozen': tr('TRP, popularity frozen at the first step', 'TRP（熱門度凍結在第一期）'), TRP: 'Ours · TRP (ρ = 0)' }[e] || `Ours · ${e.replace('C-TRP ', 'C-TRP ρ = ')}`);
  $('#dp-reptitle').textContent = tr(`Replay of the test period · ${DSNAME[S.ds]} · ${bbName()} · all ${fmt(D.meta.test_users)} test users · seed 0`, `測試期逐期重播 · ${DSNAME[S.ds]} · ${bbName()} · 全部 ${fmt(D.meta.test_users)} 位測試使用者 · seed 0`);
  $('#dp-reptable').innerHTML = `<table class="t"><tr><th>${tr('method', '方法')}</th><th>${tr('total hits', '總命中')}</th><th>vs ${bbName()}</th><th>${tr('niche hits', '冷門命中')}</th><th>${tr('popular share of top-20', '前 20 名熱門占比')}</th></tr>${eng.map(e => {
    const h = sum(rp[e].hits), share = sum(rp[e].head_share.map((x, k) => x * (rp._active[k] || 0))) / sum(rp._active);
    return `<tr class="${e.includes('TRP') && e !== 'TRP-frozen' ? 'ours' : ''}"><td>${esc(nm(e))}</td><td>${fmt(h)}</td><td>${e === 'MF' ? '' : pct(h / mf - 1)}</td><td>${fmt(sum(rp[e].tail_hits))}</td><td>${(100 * share).toFixed(0)}%</td></tr>`;
  }).join('')}</table>`;
  $('#dp-repfoot').innerHTML = tr("Seed 0, computed offline by the group (pipeline/replay.py) and checked against this page's engine. Popular share is weighted by active users per step. TRP-frozen keeps the first step's popularity: its gap to TRP is the effect of re-counting.",
    'seed 0，由組內離線計算（pipeline/replay.py），並和本頁引擎核對過。熱門占比依每期活躍使用者數加權。TRP-frozen 把熱門度凍結在第一期：它和 TRP 的差距就是「每期重新計算」的效果。');
  const tb = FINAL(), key = Object.keys(EV.tables.final).find(k => EV.tables.final[k] === tb);
  $('#dp-seedtitle').textContent = tr(`Paper protocol, 3 seeds · ${key}`, `論文協定（3 個 seed）· ${key}`);
  $('#dp-seedtable').innerHTML = `<table class="t"><tr>${tb.cols.map(c => `<th>${esc(c)}</th>`).join('')}</tr>${tb.rows.map(r =>
    `<tr class="${/TRP/.test(r[0]) ? 'ours' : ''}">${r.map(c => `<td>${esc(c)}</td>`).join('')}</tr>`).join('')}</table>`;
  $('#dp-seedfoot').innerHTML = tr("Time split 80/10/10, hyper-parameters tuned on validation, mean ± std over 3 seeds, paired t-test vs MF. From the group's experiments.",
    '依時間 80/10/10 切分，超參數只在驗證集上調，3 個 seed 的平均 ± 標準差，和 MF 做成對 t 檢定。來自組內實驗。');
  const row = n => tb.rows.find(r => r[0] === n), pda = row('PDA'), c25 = row('C-TRP (ρ=0.25)');
  $('#dp-notes').innerHTML = [
    tr('The headline NDCG@20 is the mean of 3 training seeds (table above). The replay and the other RecLab metrics were computed for seed 0 only, so their values differ slightly.',
      '主要的 NDCG@20 是 3 次訓練的平均（上面的表）；逐期重播與 RecLab 的其他指標只算了 seed 0，所以數值會略有不同。'),
    tr('The replay counts hits step by step; NDCG@20 scores one fixed test period. They answer different questions and are not comparable.',
      '逐期重播數的是每期的命中數；NDCG@20 是對一段固定測試期評分。兩者回答不同的問題，不能直接互比。'),
    pda && c25 ? tr(`PDA (SIGIR 2021) also uses current popularity. What ours adds is per-user calibration: C-TRP ρ = 0.25 reaches TailRecall@20 ${c25[3]} vs ${pda[3]} for PDA, at NDCG@20 ${c25[1]} vs ${pda[1]}.`,
      `PDA（SIGIR 2021）也用當期熱門度。我們多做的是依使用者校準：C-TRP ρ = 0.25 的 TailRecall@20 是 ${c25[3]}，PDA 是 ${pda[3]}；NDCG@20 分別是 ${c25[1]} 與 ${pda[1]}。`) : '',
    tr('All baselines, including the non-personalised RecentPop, are on the <a href="#leaderboard">leaderboard</a>.', '所有基準方法（包含不個人化的 RecentPop）都列在<a href="#leaderboard">排行榜</a>。'),
  ].filter(Boolean).map(s => `<li>${s}</li>`).join('');
}

// ------------------------------------------------------------------ wiring
function render() {
  document.querySelectorAll('#dp-panes button').forEach(b => b.classList.toggle('on', b.dataset.pane === S.pane));
  document.querySelectorAll('#tab-display .dpane').forEach(s => s.classList.toggle('on', s.id === `dp-pane-${S.pane}`));
  document.querySelectorAll('#dp-ds button').forEach(b => b.classList.toggle('on', b.dataset.ds === S.ds));
  $('#dp-bb').value = S.bb;
  if (!D) return;
  if (S.pane === 'platform') { renderPlatform(); renderDash(); }
  else if (S.pane === 'drift') renderDrift();
  else renderResults();
}
async function load(ds) {
  $('#dp-loading').textContent = tr(`Loading ${DSNAME[ds]}…`, `載入 ${DSNAME[ds]}…`);
  try {
    if (!cache[ds]) cache[ds] = { D: await Dataset.load(ds, 'display/data'), T: await (await fetch(`data/tracks/${TRACK[ds]}/track.json`)).json() };
    if (!EV) EV = await (await fetch('data/evidence.json')).json();
  } catch (err) { $('#dp-loading').textContent = `${tr('Could not load the data', '無法載入資料')}: ${err.message}`; return; }
  S.ds = ds; D = cache[ds].D; TRK = cache[ds].T; lists.clear();
  if (!D.meta.backbones[S.bb]) S.bb = 'mf';
  S.t = 0; S.tm = 0; S.j = orderedUsers()[0];
  $('#dp-loading').textContent = '';
  fillUsers(); render();
}
function stop() { if (S.playing) { clearInterval(S.playing); S.playing = null; } }
function go(t) { S.t = Math.max(0, Math.min(nSteps() - 1, t)); renderPlatform(); }
function wire() {
  const on = (sel, ev, f) => $(sel).addEventListener(ev, f);
  on('#dp-panes', 'click', e => { const b = e.target.closest('button'); if (b) { stop(); S.pane = b.dataset.pane; render(); } });
  on('#dp-ds', 'click', e => { const b = e.target.closest('button'); if (b && b.dataset.ds !== S.ds) { stop(); load(b.dataset.ds); } });
  on('#dp-bb', 'change', e => { S.bb = e.target.value; lists.clear(); fillUsers(); render(); });
  on('#dp-user', 'change', e => { S.j = +e.target.value; renderPlatform(); });
  on('#dp-order', 'change', e => { S.order = e.target.value; fillUsers(); });
  on('#dp-rnd', 'click', () => { S.j = Math.floor(Math.random() * D.meta.users.length); $('#dp-user').value = String(S.j); renderPlatform(); });
  on('#dp-base', 'click', e => { const b = e.target.closest('button'); if (b && !b.disabled) { S.base = b.dataset.e; renderPlatform(); } });
  on('#dp-first', 'click', () => { stop(); go(0); });
  on('#dp-prev', 'click', () => { stop(); go(S.t - 1); });
  on('#dp-next', 'click', () => { stop(); go(S.t + 1); });
  on('#dp-play', 'click', () => {
    if (S.playing) { stop(); renderPlatform(); return; }
    if (S.t === nSteps() - 1) S.t = 0;
    S.playing = setInterval(() => { if (!onTab() || S.t >= nSteps() - 1) { stop(); if (onTab()) renderPlatform(); } else go(S.t + 1); }, 1200);
    renderPlatform();
  });
  on('#dp-rho', 'input', e => { S.rho = +e.target.value; fillUsers(); renderPlatform(); });
  on('#dp-mseg', 'click', e => { const b = e.target.closest('button'); if (b) { S.metric = b.dataset.m; renderDash(); } });
  on('#dp-tm', 'input', e => { S.tm = +e.target.value; renderDrift(); });
  document.addEventListener('keydown', e => {
    if (!onTab() || S.pane !== 'platform' || !D || /SELECT|INPUT|TEXTAREA/.test(e.target.tagName)) return;
    if (e.key === 'ArrowRight') { stop(); go(S.t + 1); } else if (e.key === 'ArrowLeft') { stop(); go(S.t - 1); }
  });
}

// called by app.js whenever the tab is shown or the language changes
export function renderDisplay() {
  if (!inited) { inited = true; wire(); load('ml1m'); return; }
  if (D) fillUsers();
  render();
}
