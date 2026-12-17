// RecLab display page: one user, step by step, MF / DDC / Ours / RecentPop, computed live by engine.js.
// Reads (never writes) RecLab's results: ../data/tracks/<track>/track.json and ../data/evidence.json.
import { Dataset, K, rank } from './engine.js';

const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (x, d = 1) => `${x >= 0 ? '+' : '−'}${Math.abs(100 * x).toFixed(d)}%`;
const fmt = n => Number(n).toLocaleString();

// ------------------------------------------------------------------ language (shared with RecLab)
const LKEY = 'reclab.lang';
let lang = (() => {
  try { const s = localStorage.getItem(LKEY); if (s === 'en' || s === 'zh') return s; } catch { /* storage blocked */ }
  return /^zh/i.test(navigator.language || '') ? 'zh' : 'en';
})();
const tr = (en, zh) => (lang === 'zh' ? zh : en);
function applyLang() {
  document.documentElement.lang = lang === 'zh' ? 'zh-Hant' : 'en';
  document.title = tr('RecLab · Recommendation display', 'RecLab · 推薦展示');
  $('#langname').textContent = lang === 'zh' ? '中文' : 'EN';
  document.querySelectorAll('#langmenu button').forEach(b => b.classList.toggle('on', b.dataset.lang === lang));
  $('#order').options[0].textContent = tr('Showcase: biggest gain of Ours first', '精選：Ours 多命中最多的排前面');
  $('#order').options[1].textContent = tr('By user id', '依使用者編號');
  $('#rnd').title = tr('Pick a sample user at random', '隨機挑一位抽樣使用者');
  $('#first').title = tr('Back to the first step', '回到第一期');
}

// ------------------------------------------------------------------ state
const COL = { MF: 'var(--grey)', DDC: 'var(--s2)', Ours: 'var(--s1)', RecentPop: 'var(--s3)' };
const RHOS = [0, 0.25, 0.5, 0.75, 1];
const TRACK = { ml1m: 'ml-1m.A', douban: 'douban.A' };
const DSNAME = { ml1m: 'MovieLens-1M', douban: 'Douban' };
const S = { ds: 'ml1m', bb: 'mf', tab: 'platform', engine: 'Ours', j: 0, t: 0, rho: 0.5, order: 'showcase', metric: 'NDCG@20', playing: null, tm: 0 };
const cache = {};
let D = null, TRK = null, EV = null;
const lists = new Map();

const nearRho = r => RHOS.reduce((a, b) => (Math.abs(b - r) < Math.abs(a - r) ? b : a));
const rkey = r => (r === 0 ? 'TRP' : `C-TRP ${r === 1 ? '1.0' : r}`);
const hasDDC = () => !!D.meta.backbones[S.bb].ddc;
const R = () => D.replay.backbones[S.bb];
const nSteps = () => D.meta.steps.length;
const week = () => D.meta.step_name === 'week';
const stepName = () => (week() ? tr('week', '週') : tr('month', '個月'));
const stepLabel = t => (week() ? D.meta.steps[t].start : D.meta.steps[t].start.slice(0, 7));
const bbName = () => (S.bb === 'mf' ? 'MF' : 'LightGCN');
const eName = e => (e === 'MF' ? bbName() : e === 'Ours' ? `Ours ρ=${S.rho.toFixed(2)}` : e);

// ------------------------------------------------------------------ recommendations for sample user j at step t
function listsFor(j, t) {
  const key = `${S.ds}|${S.bb}|${j}|${t}`;
  if (!lists.has(key)) {
    const u = D.meta.users[j], seen = D.seenBefore(j, t), uvec = D.userVec(S.bb, j);
    lists.set(key, { seen, uvec, hu: u.hu, ours: new Map(),
      MF: D.recommend({ bb: S.bb, engine: 'MF', uvec, seen, t }),
      DDC: hasDDC() ? D.recommend({ bb: S.bb, engine: 'DDC', uddc: D.userVec(S.bb, j, true), seen, t }) : null,
      RecentPop: rank(D.prior(t), seen) });
  }
  const L = lists.get(key);
  if (!L.ours.has(S.rho)) L.ours.set(S.rho, D.recommend({ bb: S.bb, engine: 'C-TRP', uvec: L.uvec, seen: L.seen, t, hu: L.hu, rho: S.rho }));
  return { MF: L.MF, DDC: L.DDC, Ours: L.ours.get(S.rho), RecentPop: L.RecentPop };
}
function cumulative(j, t) {
  const c = { MF: 0, DDC: 0, Ours: 0, RecentPop: 0 };
  for (let s = 0; s <= t; s++) {
    const truth = D.truthAt(j, s); if (!truth.size) continue;
    const L = listsFor(j, s);
    for (const e of Object.keys(c)) if (L[e]) c[e] += L[e].filter(i => truth.has(i)).length;
  }
  return c;
}

// ------------------------------------------------------------------ tooltip
const tip = $('#tip');
document.addEventListener('mousemove', ev => {
  const el = ev.target.closest && ev.target.closest('[data-tip]');
  if (!el) { tip.classList.remove('on'); return; }
  tip.innerHTML = el.getAttribute('data-tip');
  const x = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8), y = Math.min(ev.clientY + 14, innerHeight - tip.offsetHeight - 8);
  tip.style.left = `${x}px`; tip.style.top = `${y}px`; tip.classList.add('on');
});

// ------------------------------------------------------------------ SVG charts
function niceMax(v) { const p = 10 ** Math.floor(Math.log10(v || 1)); return Math.ceil(v / p) * p; }
// series: [{name, color, vals}] on one y-axis; xs: labels; vline: index; tipRow(k) -> html
function lineChart({ xs, series, vline = null, yMax = null, yFmt = v => fmt(v), h = 210, w = 340, tipRow }) {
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
  for (let k = 0; k < xs.length; k++) g += `<rect x="${x(k) - bw / 2}" y="${T}" width="${bw}" height="${ih}" fill="transparent" data-tip="${esc(tipRow(k))}"/>`;
  return `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img">${g}</svg>`;
}
function legend(items) { return items.map(([n, c, ln]) => `<span><i class="${ln ? 'ln' : ''}" style="background:${c}"></i>${esc(n)}</span>`).join(''); }
function hbars(rows, { fmtv, w = 520, rowH = 26, labelW = 200 }) {
  const vals = rows.map(r => r.v).filter(v => v != null), top = Math.max(...vals, 1e-9), iw = w - labelW - 70;
  const h = rows.length * rowH + 6;
  const g = rows.map((r, k) => {
    const y = 3 + k * rowH, bw = r.v == null ? 0 : Math.max(2, (r.v / top) * iw);
    return `<g data-tip="${esc(`<b>${esc(r.name)}</b><br>${esc(r.tip || '')}`)}"><text x="${labelW - 8}" y="${y + rowH / 2 + 4}" text-anchor="end" font-size="11.5" fill="var(--text)" font-weight="${r.ours ? 700 : 400}">${esc(r.name)}</text>
      <rect x="${labelW}" y="${y + 5}" width="${bw}" height="${rowH - 10}" rx="4" fill="${r.color}"/>
      <text x="${labelW + bw + 6}" y="${y + rowH / 2 + 4}" font-size="11" fill="var(--text2)">${r.v == null ? '—' : fmtv(r.v)}</text>
      <rect x="0" y="${y}" width="${w}" height="${rowH}" fill="transparent"/></g>`;
  }).join('');
  return `<svg viewBox="0 0 ${w} ${h}" width="100%" role="img">${g}</svg>`;
}

// ------------------------------------------------------------------ ① platform
function initials(t) {
  const w = t.replace(/\(.*?\)/g, '').replace(/,\s*(The|A|An)\s*$/i, '').replace(/^(The|A|An) /, '').split(/[\s:,-]+/).filter(Boolean);
  return (w.slice(0, 2).map(s => s[0]).join('') || '#').toUpperCase();
}
function movieCard(i, r, truth, t) {
  const hit = truth.has(i), head = D.head[i], trd = D.trend(i, t), title = D.title(i);
  const tags = `<span class="tg ${head ? 'pop' : 'tail'}">${head ? tr('Popular', '熱門') : tr('Long tail', '冷門')}</span>` +
    (trd > 0 ? `<span class="tg up">↑ ${tr('rising', '正在變紅')}</span>` : trd < 0 ? `<span class="tg down">↓ ${tr('fading', '退燒中')}</span>` : '');
  const tipText = `<b>${esc(title)}</b><br>#${r} · ${head ? tr('popular', '熱門') : tr('long tail', '冷門')}${hit ? tr(' · watched this step', ' · 這期真的看了') : ''}`;
  return `<div class="mcard${hit ? ' hit' : ''}" data-tip="${esc(tipText)}">
    <div class="blk" style="--h:${(i * 47) % 360}">${esc(D.titles ? initials(title) : '#' + i)}</div>
    <span class="rk">#${r}</span>${hit ? '<span class="chk">✓</span>' : ''}
    <div class="ttl">${esc(title)}</div><div class="tags">${tags}</div></div>`;
}
function orderedUsers() {
  const idx = D.meta.users.map((_, j) => j);
  if (S.order === 'id') return idx.sort((a, b) => D.meta.users[a].id - D.meta.users[b].id);
  const sh = R()._sample_hits, o = sh[rkey(nearRho(S.rho))], m = sh.MF;
  return idx.sort((a, b) => (o[b] - m[b]) - (o[a] - m[a]) || D.meta.users[a].id - D.meta.users[b].id);
}
function fillUsers() {
  const sh = R()._sample_hits, o = sh[rkey(nearRho(S.rho))];
  $('#user').innerHTML = orderedUsers().map(j => {
    const u = D.meta.users[j], act = new Set(u.test.map(x => x[1])).size;
    return `<option value="${j}">${tr('user', '使用者')} ${u.id} · ${tr(`active ${act} ${week() ? 'weeks' : 'months'}`, `活躍 ${act} ${stepName()}`)} · ${tr('whole period', '全期命中')} ${bbName()} ${sh.MF[j]} / DDC ${sh.DDC ? sh.DDC[j] : '—'} / Ours ${o[j]}</option>`;
  }).join('');
  $('#user').value = String(S.j);
}
function engineText(e) {
  return {
    MF: tr(`${bbName()}: trained once before the test period; no popularity handling.`, `${bbName()}：測試期開始前訓練一次，之後不更新，不處理熱門度。`),
    DDC: tr('DDC (KDD 2026): static debiasing; pushes users away from the popularity direction learned in training.', 'DDC（KDD 2026）：靜態去偏，把使用者推離訓練時學到的熱門方向。'),
    Ours: tr(`Ours: re-counts recent popularity every ${stepName()} and adds it to ${bbName()} (no retraining); ρ = ${S.rho.toFixed(2)} sets how many popular titles each user gets.`,
      `Ours：每${stepName()}重新計算「最近熱門度」加進 ${bbName()} 的分數（不重新訓練）；ρ = ${S.rho.toFixed(2)} 決定每位使用者清單裡放幾部熱門片。`),
    RecentPop: tr('RecentPop: the same recent popularity, but no personalisation at all: everyone gets the same recently popular titles. An honest baseline.',
      'RecentPop：同一份最近熱門度，但完全不個人化，每個人都拿到同一批最近熱門片。誠實對照用。'),
  }[e];
}
function renderPlatform() {
  const j = S.j, t = S.t, u = D.meta.users[j], truth = D.truthAt(j, t), L = listsFor(j, t), list = L[S.engine];
  document.querySelectorAll('#engseg button').forEach(b => {
    b.classList.toggle('on', b.dataset.e === S.engine);
    b.disabled = b.dataset.e === 'DDC' && !hasDDC();
    b.title = b.disabled ? tr(`The group has no DDC run on ${bbName()} for this dataset`, `組內沒有在這個資料集的 ${bbName()} 上跑 DDC`) : '';
  });
  $('#engseg button[data-e="Ours"]').textContent = `Ours (C-TRP ρ=${S.rho.toFixed(2)})`;
  $('#steplabel').textContent = stepLabel(t);
  $('#next').textContent = tr(week() ? 'Next week ▶' : 'Next month ▶', week() ? '下一週 ▶' : '下個月 ▶');
  $('#play').textContent = S.playing ? tr('⏸ Pause', '⏸ 暫停') : tr('▶ Play', '▶ 自動播放');
  $('#prev').disabled = $('#first').disabled = t === 0; $('#next').disabled = t === nSteps() - 1;
  $('#userline').innerHTML = tr(
    `${DSNAME[S.ds]} · ${week() ? 'week' : 'month'} ${t + 1}/${nSteps()} · this user's past viewing is <b>${Math.round(100 * u.hu)}%</b> popular titles · watched <b>${truth.size}</b> titles this ${week() ? 'week' : 'month'}`,
    `${DSNAME[S.ds]} · 第 ${t + 1}/${nSteps()} ${stepName()} · 這位使用者歷史上 <b>${Math.round(100 * u.hu)}%</b> 看的是熱門片 · 這${week() ? '週' : '個月'}看了 <b>${truth.size}</b> 部`);
  $('#engdesc').innerHTML = `<i style="background:${COL[S.engine]}"></i>${esc(engineText(S.engine))}`;
  $('#cards').innerHTML = list.map((i, r) => movieCard(i, r + 1, truth, t)).join('');
  const hits = list.filter(i => truth.has(i)).length, nh = list.filter(i => D.head[i]).length, cum = cumulative(j, t);
  const tile = (k, v, s, c) => `<div class="tile"><div class="k">${c ? `<span class="sw" style="background:${c}"></span>` : ''}${k}</div><div class="v">${v}</div><div class="s">${s}</div></div>`;
  $('#ukpi').innerHTML = tile(tr('This list', '這張清單'), tr(`${hits} hits`, `${hits} 個命中`), tr(`${nh} popular / ${K - nh} long tail`, `${nh} 熱門 / ${K - nh} 冷門`)) +
    ['MF', 'DDC', 'Ours', 'RecentPop'].map(e => tile(e === 'MF' ? tr(`Hits so far · ${bbName()}`, `到這期累積 · ${bbName()}`) : e === 'Ours' ? `Ours ρ=${S.rho.toFixed(2)}` : e,
      L[e] ? cum[e] : '—', tr('this user', '這位使用者'), COL[e])).join('');
  $('#pfoot').innerHTML = tr(
    `✓ = the user really watched this title in this ${week() ? 'week' : 'month'} (lists are made at its start, excluding everything watched before). Models are trained once; only Ours and RecentPop re-count recent popularity each step. <b>${S.order === 'showcase' ? 'Showcase order: users with the biggest gain of Ours are listed first; press Random user for a typical case.' : 'Users listed by id.'}</b> ${D.meta.users.length} sample users of ${fmt(D.meta.test_users)} test users; seed 0. Popular = top 20% of titles by train+valid interactions (RecLab's long-tail metrics use a different cut: the titles that make up 80% of interactions). Colour blocks stand in for posters.`,
    `✓ = 這位使用者在這${week() ? '週' : '個月'}真的看了這部（清單在這期開始時產生，並排除之前看過的）。模型只訓練一次；只有 Ours 和 RecentPop 每期重新計算最近熱門度。<b>${S.order === 'showcase' ? '精選排序：Ours 多命中最多的使用者排在前面；按「隨機使用者」看一般情況。' : '依使用者編號排序。'}</b>共 ${D.meta.users.length} 位抽樣使用者（全部 ${fmt(D.meta.test_users)} 位測試使用者），seed 0。熱門 = 依訓練＋驗證互動數排前 20% 的電影（RecLab 的長尾指標用另一個切法：占 80% 互動的熱門品項）。片卡用色塊代替海報。`);
  renderReplay();
}
function renderReplay() {
  const rp = R(), ok = rkey(nearRho(S.rho)), xs = D.meta.steps.map((_, k) => stepLabel(k));
  const cumv = a => a.reduce((acc, v) => (acc.push((acc.length ? acc[acc.length - 1] : 0) + v), acc), []);
  const ser = [['MF', rp.MF], ['DDC', rp.DDC], ['Ours', rp[ok]]].filter(([, r]) => r).map(([e, r]) => ({ e, name: e === 'Ours' ? `Ours ρ=${nearRho(S.rho)}` : e === 'MF' ? bbName() : e, color: COL[e], vals: cumv(r.hits), tail: cumv(r.tail_hits) }));
  $('#cumlegend').innerHTML = legend(ser.map(s => [s.name, s.color, true]));
  $('#cumchart').innerHTML = lineChart({ xs, series: ser, vline: S.t, yFmt: v => (v >= 1000 ? `${(v / 1000).toFixed(v % 1000 ? 1 : 0)}k` : v),
    tipRow: k => `<b>${esc(xs[k])}</b>${ser.map(s => `<br>${esc(s.name)}: ${fmt(s.vals[k])}`).join('')}` });
  const at = s => s.vals[S.t], mf = ser.find(s => s.e === 'MF'), o = ser.find(s => s.e === 'Ours'), dd = ser.find(s => s.e === 'DDC');
  const tile = (k, v, s) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${s}</div></div>`;
  $('#cumkpi').innerHTML = tile(tr(`Ours vs ${bbName()}`, `Ours vs ${bbName()}`), pct(at(o) / at(mf) - 1), `${fmt(at(o))} vs ${fmt(at(mf))}`) +
    tile(`DDC vs ${bbName()}`, dd ? pct(at(dd) / at(mf) - 1) : '—', dd ? `${fmt(at(dd))} vs ${fmt(at(mf))}` : tr('no DDC run', '沒有 DDC')) +
    tile(tr('Long-tail hits', '冷門命中'), fmt(o.tail[S.t]), `${bbName()} ${fmt(mf.tail[S.t])}${dd ? ` · DDC ${fmt(dd.tail[S.t])}` : ''}`);
  $('#cumnote').innerHTML = tr(
    `Replay of the whole test period over all ${fmt(D.meta.test_users)} test users, up to ${stepLabel(S.t)}: each step every active test user gets a top-20 and a hit is a title they watched that step. Ours is shown at the nearest pre-computed ρ (${nearRho(S.rho)}). This counts hits month by month, so it is not the same number as RecLab's NDCG@20 on one fixed test period (Dashboard below). RecentPop was not part of the replay.`,
    `全部 ${fmt(D.meta.test_users)} 位測試使用者的整個測試期逐期重播，到 ${stepLabel(S.t)} 為止：每期為有活動的測試使用者產生前 20 名，命中 = 該期真的看了。Ours 用最接近的已計算 ρ（${nearRho(S.rho)}）。這裡是逐期累積命中數，和下方 Dashboard 的 RecLab NDCG@20（固定測試期）不是同一個數字。重播沒有包含 RecentPop。`);
  $('#rhoval').textContent = `ρ = ${S.rho.toFixed(2)}`;
  $('#rhonote').innerHTML = tr(`ρ only changes Ours: popular titles in its top-20 = round(20 × [1 − ρ × (1 − the user's past share of popular titles)]). ρ = 0 is TRP (accuracy first); ρ = 1 matches the user's own taste.`,
    `ρ 只影響 Ours：前 20 名裡的熱門片數 = round(20 × [1 − ρ × (1 − 這位使用者歷史上看熱門片的比例)])。ρ = 0 就是 TRP（準確優先）；ρ = 1 照使用者自己的口味。`);
}

// Dashboard: the same methods on RecLab's protocol-A track (read from ../data/tracks)
const MET = [['NDCG@20', true], ['Recall@20', true], ['APLT@20', true], ['PopREO@20', false], ['UGF@20', false]];
function renderDash() {
  const bb = S.bb, run = id => TRK.runs.find(r => r.id === id);
  const rows = [
    [`case:${bb}_mf`, `${bbName()} (project)`, COL.MF], [`case:${bb}_ddc`, 'DDC (KDD 2026)', COL.DDC], [`case:${bb}_trp`, 'Ours · TRP (ρ = 0)', COL.Ours, 1],
    [`case:${bb}_ctrp0.25`, 'Ours · C-TRP ρ = 0.25', COL.Ours, 1], [`case:${bb}_ctrp0.5`, 'Ours · C-TRP ρ = 0.5', COL.Ours, 1], [`case:${bb}_ctrp1.0`, 'Ours · C-TRP ρ = 1', COL.Ours, 1],
    ['recentpop', 'RecentPop (RecLab, tuned)', COL.RecentPop]].map(([id, name, color, ours]) => ({ r: run(id), name, color, ours })).filter(x => x.r);
  const hi = MET.find(m => m[0] === S.metric)[1];
  $('#mseg').innerHTML = MET.map(([m, h]) => `<button data-m="${m}" class="${m === S.metric ? 'on' : ''}" title="${h ? '▲ high' : '▼ low'}">${m}</button>`).join('');
  $('#dashsub').innerHTML = tr(`${TRK.dataset} · protocol A (time split 80/10/10) · ${fmt(TRK.evalUsers)} test users · one fixed test period · scored by the RecLab engine. ${S.metric}: ${hi ? '▲ higher is better' : '▼ lower is better (fairer)'}.`,
    `${TRK.dataset} · 協定 A（依時間 80/10/10）· ${fmt(TRK.evalUsers)} 位測試使用者 · 固定測試期 · 由 RecLab 引擎評分。${S.metric}：${hi ? '▲ 越高越好' : '▼ 越低越好（越公平）'}。`);
  const mf = rows[0].r.agg[S.metric];
  $('#dashchart').innerHTML = hbars(rows.map(x => ({ name: x.name, v: x.r.agg[S.metric], color: x.color, ours: x.ours,
    tip: `${S.metric} ${x.r.agg[S.metric]?.toFixed(4)}${mf && x !== rows[0] ? ` · vs ${bbName()} ${pct(x.r.agg[S.metric] / mf - 1)}` : ''}` })), { fmtv: v => v.toFixed(4) });
  $('#dashtable').innerHTML = `<table class="t"><tr><th>${tr('method', '方法')}</th>${MET.map(([m, h]) => `<th>${m} ${h ? '▲' : '▼'}</th>`).join('')}</tr>${rows.map(x =>
    `<tr class="${x.ours ? 'ours' : ''}"><td class="l"><span class="swatch" style="background:${x.color}"></span>${esc(x.name)}</td>${MET.map(([m]) => `<td>${x.r.agg[m] == null ? '—' : x.r.agg[m].toFixed(4)}</td>`).join('')}</tr>`).join('')}</table>`;
  $('#dashfoot').innerHTML = tr(`Read from RecLab's reference results (track ${TRACK[S.ds]}); nothing is recomputed here. <a href="../#leaderboard">See the full leaderboard and significance tests in RecLab →</a>`,
    `讀自 RecLab 的參考結果（評測軌 ${TRACK[S.ds]}），這裡不重算。<a href="../#leaderboard">到 RecLab 看完整排行榜與顯著性檢定 →</a>`);
}

// ------------------------------------------------------------------ ② drift
function topAt(t, n = 10) {
  const c = D.counts[t + 1], idx = Array.from(c.keys()).sort((a, b) => c[b] - c[a] || a - b).slice(0, n), tot = c.reduce((a, b) => a + b, 0);
  return idx.map(i => ({ i, share: c[i] / tot }));
}
function renderDrift() {
  $('#tm').max = String(nSteps() - 1); S.tm = Math.min(S.tm, nSteps() - 1); $('#tm').value = String(S.tm);
  const A = topAt(0), Bt = topAt(S.tm), inA = new Set(A.map(x => x.i));
  $('#tmlabel').textContent = stepLabel(S.tm);
  $('#tmfirst').textContent = tr(`First ${week() ? 'week' : 'month'} of the test period (${stepLabel(0)})`, `測試期第一${week() ? '週' : '個月'}（${stepLabel(0)}）`);
  $('#tmsel').textContent = tr(`Selected: ${stepLabel(S.tm)}`, `選擇的時間：${stepLabel(S.tm)}`);
  const li = (x, hl) => `<li class="${hl ? 'new' : ''}"><span>${esc(D.title(x.i))}</span><span>${(1000 * x.share).toFixed(1)}‰</span></li>`;
  $('#tmA').innerHTML = A.map(x => li(x, false)).join('');
  $('#tmB').innerHTML = Bt.map(x => li(x, !inA.has(x.i))).join('');
  $('#tmfoot').innerHTML = tr(`Top 10 by share of the most recent ${fmt(D.meta.window_M)} interactions before each step (the same window Ours re-counts). Highlighted = not in the first step's top 10.${D.titles ? '' : ' Douban has no titles in this data, so items show as ids.'}`,
    `依每期開始前最近 ${fmt(D.meta.window_M)} 筆互動中的占比排前 10（就是 Ours 每期重新計算的那個時間窗）。底色 = 不在第一期前 10 名。${D.titles ? '' : 'Douban 資料沒有片名，所以顯示編號。'}`);
  $('#driftlead').innerHTML = tr('DDC learns one popularity direction from the training data and pushes users away from it. When the hits change, it removes yesterday\'s popularity. Ours instead re-counts what is popular now.',
    'DDC 從訓練資料學一個「熱門方向」，再把使用者推離它。熱門片換了以後，它去掉的是昨天的熱門度。Ours 則是每期重新計算現在什麼熱門。');
  const h = EV.h1[S.ds], xs = h.window.map(w => (w === 'valid' ? tr('valid', '驗證') : w === 'test' ? tr('test', '測試') : w));
  const ser = [{ name: tr('ranking power of the training-time direction', '訓練時熱門方向的排序能力'), color: COL.DDC, vals: h.spearman_proj_vs_windowpop },
    { name: tr('top-20% overlap with the first window', '和第一個時間窗前 20% 的重疊率'), color: COL.MF, vals: h.head20_jaccard_vs_T1 }];
  $('#h1legend').innerHTML = legend(ser.map(s => [s.name, s.color, true]));
  $('#h1chart').innerHTML = lineChart({ xs, series: ser, yMax: 1, yFmt: v => v.toFixed(2), w: 520, h: 220,
    tipRow: k => `<b>${esc(xs[k])}</b> ${esc(h.start[k])} → ${esc(h.end[k])}${ser.map(s => `<br>${esc(s.name)}: ${s.vals[k] == null ? '—' : s.vals[k].toFixed(3)}`).join('')}` });
  const sp = h.spearman_proj_vs_windowpop;
  $('#h1foot').innerHTML = tr(`Spearman correlation between items' position along DDC's popularity direction and their real popularity in each window (1 = still ranks the hits perfectly): ${sp[0].toFixed(2)} → ${sp[sp.length - 1].toFixed(2)} on ${DSNAME[S.ds]}. From the group's experiments (data/evidence.json).`,
    `品項在 DDC 熱門方向上的位置，和各時間窗真實熱門度的 Spearman 相關（1 = 仍能完美排出熱門片）：${DSNAME[S.ds]} 從 ${sp[0].toFixed(2)} 變成 ${sp[sp.length - 1].toFixed(2)}。來自組內實驗（data/evidence.json）。`);
  const runs = EV.tmall.runs, f = (split, reg) => runs.find(r => r.split === split && r.mf_reg === reg && r.seed === 2020);
  const tile = (k, v, s) => `<div class="tile"><div class="k">${k}</div><div class="v ${v.startsWith('+') ? 'pos' : 'neg'}">${v}</div><div class="s">${s}</div></div>`;
  $('#tmallbig').innerHTML = tile(tr('Random split (as in the DDC paper)', '隨機切分（DDC 論文的設定）'), pct(f('random', 0).change), tr('DDC vs MF, MRR@10, seed 2020', 'DDC vs MF，MRR@10，seed 2020')) +
    tile(tr('Time split (deployment)', '依時間切分（實際上線）'), pct(f('chronological', 0).change), tr('same code, same data', '同一份程式、同一份資料'));
  $('#tmalltable').innerHTML = `<table class="t"><tr><th>${tr('split', '切分')}</th><th>${tr('MF L2 reg', 'MF L2 正則')}</th><th>seed</th><th>MF</th><th>DDC</th><th>${tr('change', '變化')}</th></tr>${runs.map(r =>
    `<tr><td>${r.split === 'random' ? tr('random', '隨機') : tr('time', '依時間')}</td><td>${r.mf_reg}</td><td>${r.seed}</td><td>${r.mf_mrr10.toFixed(4)}</td><td>${r.ddc_mrr10.toFixed(4)}</td><td class="${r.change >= 0 ? 'pos' : 'neg'}">${pct(r.change)}</td></tr>`).join('')}</table>`;
  $('#tmallfoot').innerHTML = tr(`The DDC paper reports ${esc(EV.tmall.paper_random_split_gain)}. With L2-regularised MF the time-split change is about +1%. Run with DDC's official code by the group.`,
    `DDC 論文報告約 +13%。MF 加 L2 正則時，依時間切分的變化約 +1%。由組內用 DDC 官方程式執行。`);
}

// ------------------------------------------------------------------ ③ results
function renderResults() {
  const rp = R(), eng = ['MF', 'DDC', 'TRP-frozen', 'TRP', 'C-TRP 0.25', 'C-TRP 0.5', 'C-TRP 0.75', 'C-TRP 1.0'].filter(e => rp[e]);
  const sum = a => a.reduce((x, y) => x + y, 0), mf = sum(rp.MF.hits);
  const nm = e => ({ MF: bbName(), DDC: 'DDC (KDD 2026)', 'TRP-frozen': tr('TRP, popularity frozen at the first step', 'TRP（熱門度凍結在第一期）'), TRP: 'Ours · TRP (ρ = 0)' }[e] || `Ours · ${e.replace('C-TRP ', 'C-TRP ρ = ')}`);
  $('#reptitle').textContent = tr(`Replay of the test period · ${DSNAME[S.ds]} · ${bbName()} · all ${fmt(D.meta.test_users)} test users`, `測試期逐期重播 · ${DSNAME[S.ds]} · ${bbName()} · 全部 ${fmt(D.meta.test_users)} 位測試使用者`);
  $('#reptable').innerHTML = `<table class="t"><tr><th>${tr('method', '方法')}</th><th>${tr('total hits', '總命中')}</th><th>vs ${bbName()}</th><th>${tr('long-tail hits', '冷門命中')}</th><th>${tr('popular share of top-20', '前 20 名熱門占比')}</th></tr>${eng.map(e => {
    const h = sum(rp[e].hits), hs = rp[e].head_share, w = rp[e].hits;
    const share = sum(hs.map((x, k) => x * (rp._active[k] || 0))) / sum(rp._active);
    return `<tr class="${e.includes('TRP') && e !== 'TRP-frozen' ? 'ours' : ''}"><td class="l">${esc(nm(e))}</td><td>${fmt(h)}</td><td>${e === 'MF' ? '' : pct(h / mf - 1)}</td><td>${fmt(sum(rp[e].tail_hits))}</td><td>${(100 * share).toFixed(0)}%</td></tr>`;
  }).join('')}</table>`;
  $('#repfoot').innerHTML = tr(`Seed 0, computed offline by the group (pipeline/replay.py) and checked against this page's engine. Popular share is weighted by the number of active users per step. TRP-frozen keeps the first step's popularity: the gap to TRP is the effect of re-counting.`,
    `seed 0，由組內離線計算（pipeline/replay.py），並和本頁引擎核對過。熱門占比依每期活躍使用者數加權。TRP-frozen 把熱門度凍結在第一期：它和 TRP 的差距就是「每期重新計算」的效果。`);
  const key = Object.keys(EV.tables.final).find(k => k.startsWith(S.ds === 'ml1m' ? 'MovieLens' : 'Douban')), tb = EV.tables.final[key];
  $('#seedtitle').textContent = tr(`Paper protocol, 3 seeds · ${key}`, `論文協定（3 個 seed）· ${key}`);
  $('#seedtable').innerHTML = `<table class="t"><tr>${tb.cols.map(c => `<th>${esc(c)}</th>`).join('')}</tr>${tb.rows.map(r =>
    `<tr class="${/TRP/.test(r[0]) ? 'ours' : ''}">${r.map((c, k) => `<td class="${k ? '' : 'l'}">${esc(c)}</td>`).join('')}</tr>`).join('')}</table>`;
  $('#seedfoot').innerHTML = tr('Time split 80/10/10, hyper-parameters tuned on validation, mean ± std over 3 seeds, paired t-test vs MF. From the group\'s experiments (data/evidence.json).',
    '依時間 80/10/10 切分，超參數只在驗證集上調，3 個 seed 的平均 ± 標準差，和 MF 做成對 t 檢定。來自組內實驗（data/evidence.json）。');
  const run = id => TRK.runs.find(r => r.id === id)?.agg['NDCG@20'], rpop = run('recentpop'), trp = run(`case:${S.bb}_trp`), bmf = run(`case:${S.bb}_mf`);
  const pda = tb.rows.find(r => r[0] === 'PDA'), trp3 = tb.rows.find(r => r[0] === 'TRP');
  $('#honest').innerHTML = [
    tr('The user list on ① is in showcase order by default. Use Random user, and judge by the all-user numbers (replay above, Dashboard).', '① 的使用者清單預設是精選排序。請用「隨機使用者」，並以全體數字（上方重播、Dashboard）判斷。'),
    rpop != null && trp != null ? tr(`RecentPop (no personalisation) on RecLab: NDCG@20 ${rpop.toFixed(4)} vs TRP on ${bbName()} ${trp.toFixed(4)}, so TRP is ${pct(trp / rpop - 1)} against it (and ${pct(trp / bmf - 1)} against ${bbName()}). ${trp < rpop ? 'Here the non-personalised list wins: much of the gain over the backbone comes from using recent popularity at all.' : 'Always show this baseline next to MF and DDC.'}`,
      `RecLab 上的 RecentPop（不個人化）：NDCG@20 ${rpop.toFixed(4)}，${bbName()} 上的 TRP ${trp.toFixed(4)}，TRP 相對它 ${pct(trp / rpop - 1)}（相對 ${bbName()} ${pct(trp / bmf - 1)}）。${trp < rpop ? '在這裡不個人化的清單反而贏：對底座模型的大幅提升，多半來自「有用到最近熱門度」這件事本身。' : '展示時這個對照要和 MF、DDC 一起放。'}`) : '',
    pda && trp3 ? tr(`PDA (SIGIR 2021) also puts current popularity into the score and is about as accurate as TRP: ${pda[1]} vs ${trp3[1]}. Our contribution is anchoring first, then calibrating per user.`,
      `PDA（SIGIR 2021）也把當期熱門度放進分數，準確度和 TRP 差不多：${pda[1]} 對 ${trp3[1]}。我們的貢獻是「先錨定，再依使用者校準」的組合。`) : '',
    tr('Numbers differ slightly between pages: the replay and RecLab use seed 0; the table above is a 3-seed mean.', '各頁數字略有不同：重播與 RecLab 用 seed 0，上面的表是 3 個 seed 的平均。'),
  ].filter(Boolean).map(s => `<li>${s}</li>`).join('');
}

// ------------------------------------------------------------------ wiring
function render() {
  document.querySelectorAll('#dtabs button').forEach(b => b.classList.toggle('on', b.dataset.tab === S.tab));
  document.querySelectorAll('.dtab').forEach(s => s.classList.toggle('on', s.id === `tab-${S.tab}`));
  document.querySelectorAll('#dsseg button').forEach(b => b.classList.toggle('on', b.dataset.ds === S.ds));
  $('#bb').value = S.bb;
  if (S.tab === 'platform') { renderPlatform(); renderDash(); }
  else if (S.tab === 'drift') renderDrift();
  else renderResults();
}
async function load(ds) {
  $('#loading').classList.remove('off'); $('#loading').textContent = tr(`Loading ${DSNAME[ds]}…`, `載入 ${DSNAME[ds]}…`);
  if (!cache[ds]) cache[ds] = { D: await Dataset.load(ds, 'data'), T: await (await fetch(`../data/tracks/${TRACK[ds]}/track.json`)).json() };
  if (!EV) EV = await (await fetch('../data/evidence.json')).json();
  S.ds = ds; D = cache[ds].D; TRK = cache[ds].T; lists.clear();
  if (!D.meta.backbones[S.bb]) S.bb = 'mf';
  if (S.engine === 'DDC' && !hasDDC()) S.engine = 'Ours';
  S.t = 0; S.tm = 0; S.j = orderedUsers()[0];
  fillUsers(); $('#loading').classList.add('off'); render();
}
function stop() { if (S.playing) { clearInterval(S.playing); S.playing = null; } }
function go(t) { S.t = Math.max(0, Math.min(nSteps() - 1, t)); render(); }

$('#dtabs').addEventListener('click', e => { const b = e.target.closest('button'); if (b) { stop(); S.tab = b.dataset.tab; render(); } });
$('#dsseg').addEventListener('click', e => { const b = e.target.closest('button'); if (b && b.dataset.ds !== S.ds) { stop(); load(b.dataset.ds); } });
$('#bb').addEventListener('change', e => {
  S.bb = e.target.value; lists.clear(); if (S.engine === 'DDC' && !hasDDC()) S.engine = 'Ours'; fillUsers(); render();
});
$('#user').addEventListener('change', e => { S.j = +e.target.value; render(); });
$('#order').addEventListener('change', e => { S.order = e.target.value; fillUsers(); });
$('#rnd').addEventListener('click', () => { S.j = Math.floor(Math.random() * D.meta.users.length); $('#user').value = String(S.j); render(); });
$('#engseg').addEventListener('click', e => { const b = e.target.closest('button'); if (b && !b.disabled) { S.engine = b.dataset.e; renderPlatform(); } });
$('#first').addEventListener('click', () => { stop(); go(0); });
$('#prev').addEventListener('click', () => { stop(); go(S.t - 1); });
$('#next').addEventListener('click', () => { stop(); go(S.t + 1); });
$('#play').addEventListener('click', () => {
  if (S.playing) { stop(); renderPlatform(); return; }
  if (S.t === nSteps() - 1) S.t = 0;
  S.playing = setInterval(() => { if (S.t >= nSteps() - 1) { stop(); renderPlatform(); } else go(S.t + 1); }, 1100);
  renderPlatform();
});
$('#rho').addEventListener('input', e => { S.rho = +e.target.value; fillUsers(); renderPlatform(); });
$('#mseg').addEventListener('click', e => { const b = e.target.closest('button'); if (b) { S.metric = b.dataset.m; renderDash(); } });
$('#tm').addEventListener('input', e => { S.tm = +e.target.value; renderDrift(); });
$('#langbtn').addEventListener('click', e => { e.stopPropagation(); const m = $('#langmenu'); m.hidden = !m.hidden; $('#langbtn').setAttribute('aria-expanded', String(!m.hidden)); });
$('#langmenu').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  lang = b.dataset.lang; try { localStorage.setItem(LKEY, lang); } catch { /* storage blocked */ }
  $('#langmenu').hidden = true; applyLang(); if (D) { fillUsers(); render(); }
});
document.addEventListener('click', e => { if (!e.target.closest('.langmenu')) $('#langmenu').hidden = true; });
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') $('#langmenu').hidden = true;
  if (S.tab !== 'platform' || /SELECT|INPUT/.test(e.target.tagName)) return;
  if (e.key === 'ArrowRight') { stop(); go(S.t + 1); } else if (e.key === 'ArrowLeft') { stop(); go(S.t - 1); }
});

applyLang();
load('ml1m').catch(err => { $('#loading').textContent = `${tr('Could not load the data', '無法載入資料')}: ${err.message}`; });
