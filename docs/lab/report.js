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
 */
export function assess(A, refs, track, test = 't') {
  const items = [], add = (kind, title, text) => items.push({ kind, title, text });
  const cands = refs.filter(r => r.kind === 'base' && r.id !== A.id && r.algo !== 'random');
  if (!cands.length) return { baseline: null, items };
  const B = cands.reduce((x, y) => (y.agg['NDCG@20'] > x.agg['NDCG@20'] ? y : x));
  const P = refs.find(r => r.algo === 'mostpop');
  // 1. accuracy against the strongest reference baseline
  const acc = compareMany(A, [B], ['NDCG@20', 'Recall@20', 'MRR@20'], test);
  const sigUp = acc.filter(r => r.pAdj < ALPHA && r.diff > 0), sigDown = acc.filter(r => r.pAdj < ALPHA && r.diff < 0);
  const line = rs => rs.map(r => `${r.metric} ${f4(r.a)} vs ${f4(r.b)} (${pct(r.rel)}, ${fmtP(r.pAdj)})`).join('; ');
  if (sigUp.length) add('strength', `More accurate than the strongest reference baseline (${B.name})`, line(sigUp));
  if (sigDown.length) add('weakness', `Less accurate than the strongest reference baseline (${B.name})`, line(sigDown));
  if (!sigUp.length && !sigDown.length) add('note', `No significant accuracy difference from ${B.name}`, line(acc));
  // 2. the non-personalised floor
  if (P && A.algo !== 'mostpop' && P.id !== A.id) {
    const [r] = compareMany(A, [P], ['NDCG@20'], test);
    if (!(r.pAdj < ALPHA && r.diff > 0)) add('weakness', 'Does not significantly beat the non-personalised MostPop baseline', `NDCG@20 ${f4(r.a)} vs ${f4(r.b)} (${pct(r.rel)}, ${fmtP(r.p)})`);
  }
  // 3. popularity bias (Abdollahpouri et al. 2019 metrics)
  const pb = compareMany(A, [B], ['APLT@20', 'ARP@20', 'Novelty@20'], test);
  const aplt = pb.find(r => r.metric === 'APLT@20'), arp = pb.find(r => r.metric === 'ARP@20'), nov = pb.find(r => r.metric === 'Novelty@20');
  const truth = track.truthTailShare;
  const tailTxt = `APLT@20 ${aplt.a.toFixed(3)} vs ${aplt.b.toFixed(3)} for ${B.name} (${fmtP(aplt.pAdj)}); ARP@20 ${arp.a.toFixed(0)} vs ${arp.b.toFixed(0)} (${fmtP(arp.pAdj)})` +
    (truth != null ? `; for reference, ${(100 * truth).toFixed(1)}% of what users actually interacted with in the test period is long tail` : '');
  if (aplt.pAdj < ALPHA && aplt.diff > 0 && arp.diff < 0) add('strength', 'Less popularity bias: recommends more long-tail items', tailTxt);
  else if (aplt.pAdj < ALPHA && aplt.diff < 0) add('weakness', 'More popularity bias: recommends fewer long-tail items', tailTxt);
  else add('note', 'Popularity bias similar to the strongest baseline', tailTxt);
  if (truth != null && A.agg['APLT@20'] < 0.25 * truth) add('weakness', 'Long tail almost absent from the lists',
    `only ${(100 * A.agg['APLT@20']).toFixed(1)}% of recommended slots are long-tail items, against ${(100 * truth).toFixed(1)}% of users' actual test interactions`);
  if (nov.pAdj < ALPHA) add(nov.diff > 0 ? 'strength' : 'weakness', nov.diff > 0 ? 'Higher novelty (less obvious items)' : 'Lower novelty (more obvious items)',
    `Novelty@20 ${nov.a.toFixed(3)} vs ${nov.b.toFixed(3)} bits (${fmtP(nov.pAdj)})`);
  // 4. aggregate diversity (list-level: no per-user test)
  const cov = A.agg['Coverage@20'], covB = B.agg['Coverage@20'], g = A.agg['Gini@20'], gB = B.agg['Gini@20'];
  const covTxt = `Coverage@20 ${(100 * cov).toFixed(1)}% vs ${(100 * covB).toFixed(1)}% of the catalogue; Gini@20 ${g.toFixed(3)} vs ${gB.toFixed(3)} (list-level, no test)`;
  if (cov >= 1.2 * covB && g <= gB) add('strength', 'Spreads exposure over more of the catalogue', covTxt);
  else if (cov <= 0.8 * covB || g >= gB + 0.02) add('weakness', 'Concentrates exposure on fewer items', covTxt);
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
    const t = r => `${r.lab} users (n=${r.n}): NDCG@20 ${f4(r.a)} vs ${f4(r.b)} (${pct(r.rel)}, ${fmtP(r.pAdj)})`;
    if (up.length && up.length < rows.length) add('strength', `Gains concentrated in some ${key === 'activity' ? 'activity' : 'taste-profile'} groups`, up.map(t).join('; '));
    if (down.length) add('weakness', `Worse than ${B.name} for some ${key === 'activity' ? 'activity' : 'taste-profile'} groups`, down.map(t).join('; '));
  }
  // 6. over time (descriptive: per-step values of a static list)
  const st = (track.steps || []).map((s, k) => ({ s, a: A.temporal?.[k], b: B.temporal?.[k] })).filter(x => x.s.users >= 30 && x.a && x.b && x.b.NDCG > 0);
  if (st.length >= 4) {
    const h = Math.floor(st.length / 2), gap = xs => mean(xs.map(x => x.a.NDCG / x.b.NDCG - 1));
    const g1 = gap(st.slice(0, h)), g2 = gap(st.slice(h));
    const txt = `NDCG@20 relative to ${B.name}: ${pct(g1)} in the first half of the test period (${st[0].s.start} – ${st[h - 1].s.end}), ${pct(g2)} in the second half (${st[h].s.start} – ${st[st.length - 1].s.end}); descriptive, per time step`;
    if (g2 < g1 - 0.05) add('weakness', 'Advantage erodes over the test period', txt);
    else if (g2 > g1 + 0.05) add('strength', 'Holds up better later in the test period', txt);
    else add('note', 'Stable relative accuracy over the test period', txt);
  }
  // 7. cost
  if (A.fitSec != null && B.fitSec != null) add('note', 'Cost', `training ${A.fitSec.toFixed(1)} s vs ${B.fitSec.toFixed(1)} s for ${B.name}` +
    (A.msPerUser != null && B.msPerUser != null ? `; recommendation ${A.msPerUser.toFixed(2)} vs ${B.msPerUser.toFixed(2)} ms per user` : '') + (A.declaredCost ? ' (declared by the submitter)' : ' (measured)'));
  return { baseline: B, items };
}

/** Pareto front (maximise y, x direction given) over points [{x, y, id}] */
export function pareto(points, xHigher = true) {
  const s = [...points].sort((p, q) => (xHigher ? q.x - p.x : p.x - q.x) || q.y - p.y), front = new Set(); let best = -Infinity;
  for (const p of s) if (p.y > best) { front.add(p.id); best = p.y; }
  return front;
}
