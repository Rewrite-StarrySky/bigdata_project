// RecLab report: significance tests between runs on the same track, slices, and the rule-based list of measured
// strengths and weaknesses. Every statement carries the numbers (and the p-value where a test applies).
import { mean, pairedT, wilcoxon, holm, bootstrapCI } from './stats.js';

export const ALPHA = 0.05;
const pct = x => `${x >= 0 ? '+' : ''}${(100 * x).toFixed(1)}%`;
const f4 = x => (Math.abs(x) >= 100 ? x.toFixed(1) : x.toFixed(4));
export const fmtP = p => (p < 0.001 ? 'p < 0.001' : `p = ${p.toFixed(3)}`);

/** paired comparison of metric arrays a vs b (same users, same order) */
export function paired(a, b, test = 't') {
  const r = test === 'wilcoxon' ? wilcoxon(a, b) : pairedT(a, b);
  const ma = mean(a), mb = mean(b);
  return { a: ma, b: mb, diff: ma - mb, rel: mb ? (ma - mb) / Math.abs(mb) : 0, p: r.p };
}
/** compare run A with several runs on several metrics; Holm over the whole family */
export function compareMany(A, others, metrics, test = 't') {
  const rows = [];
  for (const B of others) for (const m of metrics) if (A.perUser[m] && B.perUser[m]) rows.push({ against: B, metric: m, ...paired(A.perUser[m], B.perUser[m], test) });
  const adj = holm(rows.map(r => r.p));
  rows.forEach((r, k) => { r.pAdj = adj[k]; });
  return rows;
}
export function ci(arr) { return bootstrapCI(arr); }
const sub = (a, idx) => Float64Array.from(idx, j => a[j]);

/** lower is better for these */
const LOWER = new Set(['ARP', 'Gini']);
const better = (metric, d) => (LOWER.has(metric.split('@')[0]) ? d < 0 : d > 0);

/**
 * Measured strengths and weaknesses of run A on a track. refs: reference runs of the track (perUser resolved).
 * Returns { baseline, items: [{ kind: 'strength'|'weakness'|'note', title, text }] }.
 * tr(en, zh) picks the UI language and T(label) translates data labels (both default to English).
 * family: the report's comparison table (rows of compareMany). When it covers a comparison, its Holm-adjusted p-value
 * is used, so the list and the table always agree on what is significant.
 */
export function assess(A, refs, track, test = 't', tr = en => en, T = s => s, family = null) {
  const items = [], add = (kind, title, text) => items.push({ kind, title, text }), sep = tr('; ', '；');
  const rowsFor = (X, ms) => { const f = family && ms.map(m => family.find(r => r.against.id === X.id && r.metric === m)); return f && f.every(Boolean) ? f : compareMany(A, [X], ms, test); };
  const cands = refs.filter(r => r.kind === 'base' && r.id !== A.id && r.algo !== 'random');
  if (!cands.length) return { baseline: null, items };
  const B = cands.reduce((x, y) => (y.agg['NDCG@20'] > x.agg['NDCG@20'] ? y : x));
  const P = refs.find(r => r.algo === 'mostpop' && r.kind === 'base');
  // 1. accuracy against the strongest reference baseline
  const acc = rowsFor(B, ['NDCG@20', 'Recall@20', 'MRR@20']);
  const sigUp = acc.filter(r => r.pAdj < ALPHA && r.diff > 0), sigDown = acc.filter(r => r.pAdj < ALPHA && r.diff < 0);
  const line = rs => rs.map(r => `${r.metric} ${f4(r.a)} vs ${f4(r.b)} (${pct(r.rel)}, ${fmtP(r.pAdj)})`).join(sep);
  if (sigUp.length) add('strength', tr(`More accurate than the strongest reference baseline (${B.name})`, `比最強的參考基準方法（${B.name}）更準確`), line(sigUp));
  if (sigDown.length) add('weakness', tr(`Less accurate than the strongest reference baseline (${B.name})`, `準確度不如最強的參考基準方法（${B.name}）`), line(sigDown));
  if (!sigUp.length && !sigDown.length) add('note', tr(`No significant accuracy difference from ${B.name}`, `和 ${B.name} 的準確度沒有顯著差異`), line(acc));
  // 2. the non-personalised floor
  if (P && A.algo !== 'mostpop' && P.id !== A.id) {
    const [r] = rowsFor(P, ['NDCG@20']);
    if (!(r.pAdj < ALPHA && r.diff > 0)) add('weakness', tr('Does not significantly beat the non-personalised MostPop baseline', '沒有顯著勝過非個人化的 MostPop 基準'), `NDCG@20 ${f4(r.a)} vs ${f4(r.b)} (${pct(r.rel)}, ${fmtP(r.pAdj)})`);
  }
  // 3. popularity bias (Abdollahpouri et al. 2019 metrics)
  const pb = rowsFor(B, ['APLT@20', 'ARP@20', 'Novelty@20']);
  const aplt = pb.find(r => r.metric === 'APLT@20'), arp = pb.find(r => r.metric === 'ARP@20'), nov = pb.find(r => r.metric === 'Novelty@20');
  const truth = track.truthTailShare;
  const tailTxt = tr(`APLT@20 ${aplt.a.toFixed(3)} vs ${aplt.b.toFixed(3)} for ${B.name} (${fmtP(aplt.pAdj)}); ARP@20 ${arp.a.toFixed(0)} vs ${arp.b.toFixed(0)} (${fmtP(arp.pAdj)})`,
    `APLT@20 ${aplt.a.toFixed(3)}，${B.name} 為 ${aplt.b.toFixed(3)}（${fmtP(aplt.pAdj)}）；ARP@20 ${arp.a.toFixed(0)} vs ${arp.b.toFixed(0)}（${fmtP(arp.pAdj)}）`) +
    (truth != null ? tr(`; for reference, ${(100 * truth).toFixed(1)}% of what users actually interacted with in the test period is long tail`, `；作為參考，使用者在測試期間實際互動的品項中有 ${(100 * truth).toFixed(1)}% 是長尾`) : '');
  const absent = truth != null && A.agg['APLT@20'] < 0.25 * truth, sigAplt = aplt.pAdj < ALPHA;
  const absentTxt = absent ? tr(`only ${(100 * A.agg['APLT@20']).toFixed(1)}% of recommended slots are long-tail items, against ${(100 * truth).toFixed(1)}% of users' actual test interactions`,
    `推薦位置中只有 ${(100 * A.agg['APLT@20']).toFixed(1)}% 是長尾品項，而使用者實際測試互動中有 ${(100 * truth).toFixed(1)}% 是長尾`) : '';
  if (sigAplt && aplt.diff > 0 && arp.diff < 0) add('strength', tr('Less popularity bias: recommends more long-tail items', '熱門度偏差較小：推薦較多長尾品項'), tailTxt);
  else if (sigAplt && aplt.diff > 0) add('note', tr('More long-tail items, but average popularity is not lower', '長尾品項較多，但平均熱門度沒有降低'), tailTxt);
  else if (sigAplt && aplt.diff < 0) add('weakness', tr('More popularity bias: recommends fewer long-tail items', '熱門度偏差較大：推薦較少長尾品項'), tailTxt);
  else if (absent) {   // one statement, not "similar" plus "absent", when neither list has long-tail items
    add('weakness', tr(`Long tail almost absent from the lists, as for ${B.name}`, `清單中幾乎沒有長尾品項（${B.name} 也一樣）`), absentTxt + sep + tailTxt);
  } else add('note', tr('Popularity bias similar to the strongest baseline', '熱門度偏差和最強基準方法相近'), tailTxt);
  if (absent && sigAplt) add('weakness', tr('Long tail almost absent from the lists', '清單中幾乎沒有長尾品項'), absentTxt);
  if (nov.pAdj < ALPHA) add(nov.diff > 0 ? 'strength' : 'weakness', nov.diff > 0 ? tr('Higher novelty (less obvious items)', '新穎度較高（推薦較不顯而易見的品項）') : tr('Lower novelty (more obvious items)', '新穎度較低（推薦較顯而易見的品項）'),
    tr(`Novelty@20 ${nov.a.toFixed(3)} vs ${nov.b.toFixed(3)} bits (${fmtP(nov.pAdj)})`, `Novelty@20 ${nov.a.toFixed(3)} vs ${nov.b.toFixed(3)} bits（${fmtP(nov.pAdj)}）`));
  // 4. aggregate diversity (list-level: no per-user test)
  const cov = A.agg['Coverage@20'], covB = B.agg['Coverage@20'], g = A.agg['Gini@20'], gB = B.agg['Gini@20'];
  const covTxt = tr(`Coverage@20 ${(100 * cov).toFixed(1)}% vs ${(100 * covB).toFixed(1)}% of the catalogue; Gini@20 ${g.toFixed(3)} vs ${gB.toFixed(3)} (list-level, no test)`,
    `Coverage@20 為品項目錄的 ${(100 * cov).toFixed(1)}% vs ${(100 * covB).toFixed(1)}%；Gini@20 ${g.toFixed(3)} vs ${gB.toFixed(3)}（清單層級，不做檢定）`);
  if (cov >= 1.2 * covB && g <= gB) add('strength', tr('Spreads exposure over more of the catalogue', '曝光分散到更多品項'), covTxt);
  else if (cov <= 0.8 * covB || g >= gB + 0.02) add('weakness', tr('Concentrates exposure on fewer items', '曝光集中在較少品項'), covTxt);
  // 5. user slices
  for (const [key, labels] of Object.entries(track.groups.labels)) {
    const grp = track.groups[key], rows = [];
    labels.forEach((lab, gi) => {
      const idx = []; grp.forEach((x, j) => { if (x === gi) idx.push(j); });
      if (idx.length < 20) return;
      rows.push({ lab, n: idx.length, ...paired(sub(A.perUser['NDCG@20'], idx), sub(B.perUser['NDCG@20'], idx), test) });
    });
    const adj = holm(rows.map(r => r.p)); rows.forEach((r, k) => { r.pAdj = adj[k]; });
    const up = rows.filter(r => r.pAdj < ALPHA && r.diff > 0), down = rows.filter(r => r.pAdj < ALPHA && r.diff < 0);
    const t = r => tr(`${r.lab} users (n=${r.n}): NDCG@20 ${f4(r.a)} vs ${f4(r.b)} (${pct(r.rel)}, ${fmtP(r.pAdj)})`, `${T(r.lab)}使用者（n=${r.n}）：NDCG@20 ${f4(r.a)} vs ${f4(r.b)}（${pct(r.rel)}，${fmtP(r.pAdj)}）`);
    const gname = key === 'activity' ? tr('activity', '活躍度') : tr('taste-profile', '口味類型');
    if (up.length && up.length < rows.length) add('strength', tr(`Gains concentrated in some ${gname} groups`, `提升集中在部分${gname}群組`), up.map(t).join(sep));
    if (down.length) add('weakness', tr(`Worse than ${B.name} for some ${gname} groups`, `在部分${gname}群組上不如 ${B.name}`), down.map(t).join(sep));
  }
  // 6. over time (descriptive: per-step values of a static list)
  const st = (track.steps || []).map((s, k) => ({ s, a: A.temporal?.[k], b: B.temporal?.[k] })).filter(x => x.s.users >= 30 && x.a && x.b && x.b.NDCG > 0);
  if (st.length >= 4) {
    const h = Math.floor(st.length / 2), gap = xs => mean(xs.map(x => x.a.NDCG / x.b.NDCG - 1));
    const g1 = gap(st.slice(0, h)), g2 = gap(st.slice(h));
    const txt = tr(`NDCG@20 relative to ${B.name}: ${pct(g1)} in the first half of the test period (${st[0].s.start} – ${st[h - 1].s.end}), ${pct(g2)} in the second half (${st[h].s.start} – ${st[st.length - 1].s.end}); descriptive, per time step`,
      `相對於 ${B.name} 的 NDCG@20：測試期前半（${st[0].s.start} – ${st[h - 1].s.end}）為 ${pct(g1)}，後半（${st[h].s.start} – ${st[st.length - 1].s.end}）為 ${pct(g2)}；描述性比較，逐時間步計算`);
    if (g2 < g1 - 0.05) add('weakness', g1 > 0 ? tr('Advantage erodes over the test period', '優勢在測試期間逐漸流失')
      : tr('Falls further behind later in the test period', '在測試期後段落後得更多'), txt);   // only call it an advantage when there was one
    else if (g2 > g1 + 0.05) add('strength', tr('Holds up better later in the test period', '在測試期後段表現更好'), txt);
    else add('note', tr('Stable relative accuracy over the test period', '測試期間相對準確度穩定'), txt);
  }
  // 7. cost
  if (A.fitSec != null && B.fitSec != null) add('note', tr('Cost', '計算成本'), tr(`training ${A.fitSec.toFixed(1)} s vs ${B.fitSec.toFixed(1)} s for ${B.name}`, `訓練 ${A.fitSec.toFixed(1)} 秒，${B.name} 為 ${B.fitSec.toFixed(1)} 秒`) +
    (A.msPerUser != null && B.msPerUser != null ? tr(`; recommendation ${A.msPerUser.toFixed(2)} vs ${B.msPerUser.toFixed(2)} ms per user`, `；產生推薦每位使用者 ${A.msPerUser.toFixed(2)} vs ${B.msPerUser.toFixed(2)} 毫秒`) : '') +
    (A.declaredCost ? tr(' (declared by the submitter)', '（由提交者聲明）') : tr(' (measured)', '（實測）')));
  return { baseline: B, items };
}

/** Pareto front (maximise y, x direction given) over points [{x, y, id}] */
export function pareto(points, xHigher = true) {
  const s = [...points].sort((p, q) => (xHigher ? q.x - p.x : p.x - q.x) || q.y - p.y), front = new Set(); let best = -Infinity;
  for (const p of s) if (p.y > best) { front.add(p.id); best = p.y; }
  return front;
}
