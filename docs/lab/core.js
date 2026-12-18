// RecLab evaluation core: sparse user rows, top-K selection, and the official metrics.
// Every official metric is a standard one from the literature (see METRICS for the formula and source); the
// course project's own diagnostics (TailRecall, HeadRatio, HeadGap) live in caseStudyMetrics and are never ranked.

export const KS = [10, 20, 50];

// ------------------------------------------------------------------------------------------------ sparse rows
/** CSR rows of item ids per user (sorted, unique). */
export function csr(nUsers, us, is) {
  const ptr = new Int32Array(nUsers + 1);
  for (const u of us) ptr[u + 1]++;
  for (let u = 0; u < nUsers; u++) ptr[u + 1] += ptr[u];
  const idx = new Int32Array(ptr[nUsers]), fill = ptr.slice(0, nUsers);
  for (let j = 0; j < us.length; j++) idx[fill[us[j]]++] = is[j];
  for (let u = 0; u < nUsers; u++) idx.subarray(ptr[u], ptr[u + 1]).sort();
  return { ptr, idx, row: u => idx.subarray(ptr[u], ptr[u + 1]) };
}
export function concat(a, b) {
  const c = (x, y, T) => { const o = new T(x.length + y.length); o.set(x); o.set(y, x.length); return o; };
  return { u: c(a.u, b.u, Int32Array), i: c(a.i, b.i, Int32Array), t: c(a.t, b.t, Float64Array) };
}

/** Evaluation context of a dataset for a stage: 'valid' (fit on train, evaluate on valid) or 'test' (fit on
 * train+valid, evaluate on test). The training interactions define the mask and every popularity statistic. */
export function context(ds, stage = 'test') {
  const fit = stage === 'test' ? concat(ds.train, ds.valid) : ds.train;
  const truthSplit = stage === 'test' ? ds.test : ds.valid;
  const seen = csr(ds.nUsers, fit.u, fit.i), truth = csr(ds.nUsers, truthSplit.u, truthSplit.i);
  const users = [];
  for (let u = 0; u < ds.nUsers; u++) if (truth.ptr[u + 1] > truth.ptr[u]) users.push(u);
  const pop = new Float64Array(ds.nItems); for (const i of fit.i) pop[i]++;
  return { ds, stage, fit, seen, truth, users: Int32Array.from(users), pop, longTail: longTail(pop), nUsers: ds.nUsers, nItems: ds.nItems };
}

/** Long-tail set Γ of Abdollahpouri et al. (2019): the short head is the most popular items that together account
 * for 80% of the training interactions; all other items are long tail. Ties broken by item id. */
export function longTail(pop, headShare = 0.8) {
  const ix = Array.from(pop, (_, i) => i).sort((a, b) => pop[b] - pop[a] || a - b);
  let tot = 0; for (const c of pop) tot += c;
  const tail = new Uint8Array(pop.length).fill(1);
  let cum = 0;
  for (const i of ix) { if (cum >= headShare * tot) break; tail[i] = 0; cum += pop[i]; }
  return tail;
}

// ------------------------------------------------------------------------------------------------ top-K
/** Indices of the K largest scores, excluding `seen` (sorted Int32Array). Ties go to the lower item id. */
export function topK(scores, seen, K) {
  const n = scores.length, heapI = new Int32Array(K), heapS = new Float64Array(K);
  let size = 0, s = 0;
  const worse = (a, b) => heapS[a] < heapS[b] || (heapS[a] === heapS[b] && heapI[a] > heapI[b]);
  const swap = (a, b) => { const ti = heapI[a]; heapI[a] = heapI[b]; heapI[b] = ti; const ts = heapS[a]; heapS[a] = heapS[b]; heapS[b] = ts; };
  const down = p => { for (;;) { const l = 2 * p + 1, r = l + 1; let m = p; if (l < size && worse(l, m)) m = l; if (r < size && worse(r, m)) m = r; if (m === p) return; swap(p, m); p = m; } };
  for (let i = 0; i < n; i++) {
    while (s < seen.length && seen[s] < i) s++;
    if (s < seen.length && seen[s] === i) continue;
    const v = scores[i];
    if (size < K) {
      heapI[size] = i; heapS[size] = v; let c = size++;
      while (c > 0) { const p = (c - 1) >> 1; if (worse(c, p)) { swap(c, p); c = p; } else break; }
    } else if (v > heapS[0] || (v === heapS[0] && i < heapI[0])) { heapI[0] = i; heapS[0] = v; down(0); }
  }
  const out = Array.from({ length: size }, (_, k) => k).sort((a, b) => heapS[b] - heapS[a] || heapI[a] - heapI[b]);
  return { items: Int32Array.from(out, k => heapI[k]), scores: Float64Array.from(out, k => heapS[k]) };
}

// ------------------------------------------------------------------------------------------------ metrics
export const METRICS = {
  'Recall': { group: 'Accuracy', higher: true, def: 'hits in top-K / |test items of u|, averaged over users',
    src: 'Standard; RecBole, Elliot' },
  'Precision': { group: 'Accuracy', higher: true, def: 'hits in top-K / K, averaged over users', src: 'Standard; RecBole, Elliot' },
  'NDCG': { group: 'Accuracy', higher: true, def: 'Σ_k rel_k/log2(k+1) / IDCG, binary relevance, IDCG over min(|T_u|,K) hits',
    src: 'Järvelin & Kekäläinen (2002); as in RecBole' },
  'MRR': { group: 'Accuracy', higher: true, def: '1/rank of the first hit in top-K (0 if none)', src: 'Standard; RecBole' },
  'MAP': { group: 'Accuracy', higher: true, def: 'Σ_k P@k·rel_k / min(|T_u|,K)', src: 'Standard; as in RecBole' },
  'HR': { group: 'Accuracy', higher: true, def: '1 if any test item is in top-K', src: 'Standard; RecBole "Hit"' },
  'ARP': { group: 'Popularity bias', higher: false, def: '1/|U_t| Σ_u Σ_{i∈L_u} φ(i)/|L_u|, φ(i) = training interactions of i',
    src: 'Abdollahpouri, Burke & Mobasher (FLAIRS 2019), Eq. 5' },
  'APLT': { group: 'Popularity bias', higher: true, def: '1/|U_t| Σ_u |L_u ∩ Γ| / |L_u|, Γ = long-tail items',
    src: 'Abdollahpouri et al. (2019), Eq. 6' },
  'ACLT': { group: 'Popularity bias', higher: true, def: '1/|U_t| Σ_u Σ_{i∈L_u} 1(i∈Γ)', src: 'Abdollahpouri et al. (2019), Eq. 7' },
  'Gini': { group: 'Popularity bias', higher: false, def: 'Gini index of how often each item is recommended (all items)',
    src: 'Used as the main exposure-concentration measure in the popularity-bias literature (Klimashevskaia et al. survey)' },
  'Coverage': { group: 'Beyond accuracy', higher: true, def: '|∪_u L_u| / |I| (aggregate diversity)', src: 'Adomavicius & Kwon (2012)' },
  'Novelty': { group: 'Beyond accuracy', higher: true, def: 'mean self-information log2(|U| / k_i) of recommended items, k_i = users who interacted with i',
    src: 'Zhou et al. (PNAS 2010), surprisal I(L)' },
  'Personalization': { group: 'Beyond accuracy', higher: true, def: '1 − q_ij/K averaged over all user pairs (q_ij = common items)',
    src: 'Zhou et al. (PNAS 2010), h(L)' },
  'PopRSP': { group: 'Fairness', higher: false, def: 'std/mean over the short-head and long-tail groups of P(R@K | g) = Σ_u |L_u ∩ g| / Σ_u |g \\ I_u⁺| (I_u⁺ = items the user already has); 0 = both groups recommended at the same rate',
    src: 'Zhu, Wang & Caverlee (SIGIR 2020), RSP; popularity groups as in Elliot PopRSP' },
  'PopREO': { group: 'Fairness', higher: false, def: 'std/mean over the short-head and long-tail groups of P(R@K | g, y=1) = Σ_u |L_u ∩ T_u ∩ g| / Σ_u |T_u ∩ g|; 0 = relevant items of both groups are found at the same rate',
    src: 'Zhu, Wang & Caverlee (SIGIR 2020), REO; popularity groups as in Elliot PopREO' },
  'UGF': { group: 'Fairness', higher: false, def: '|mean NDCG@K of advantaged users − mean NDCG@K of the others|, advantaged = top 5% of users by number of training interactions',
    src: 'Li et al. (WWW 2021), user-oriented group fairness, Eq. 2' },
};
export const PER_USER = ['Recall', 'Precision', 'NDCG', 'MRR', 'MAP', 'HR', 'ARP', 'APLT', 'ACLT', 'Novelty'];

/**
 * Evaluate recommendation lists. `lists`: Int32Array(users.length * L), row r = user ctx.users[r], best first
 * (-1 = empty slot). Returns per-user metric arrays (Float32Array, aligned with ctx.users) and aggregates, for every
 * K in KS with K <= L.
 */
export function evaluate(ctx, lists, L) {
  const { users, truth, pop, longTail: tail, nUsers, nItems } = ctx;
  const n = users.length, out = { perUser: {}, agg: {}, Ks: KS.filter(k => k <= L), users: n };
  // fairness: candidate items per group (all items minus the user's own), relevant items per group, advantaged users
  let nTail = 0; for (let i = 0; i < nItems; i++) nTail += tail[i];
  const nHead = nItems - nTail, adv = advantaged(ctx);
  let candH = 0, candT = 0, relH = 0, relT = 0;
  for (let r = 0; r < n; r++) {
    const S = ctx.seen.row(users[r]), sset = new Set(S);
    let st = 0; for (const i of S) st += tail[i];
    candH += nHead - (S.length - st); candT += nTail - st;
    for (const i of truth.row(users[r])) if (!sset.has(i)) { if (tail[i]) relT++; else relH++; }
  }
  const disc = Float64Array.from({ length: L }, (_, k) => 1 / Math.log2(k + 2));
  const info = Float64Array.from(pop, k => (k > 0 ? Math.log2(nUsers / k) : 0));
  for (const K of out.Ks) {
    const pu = Object.fromEntries(PER_USER.map(m => [m, new Float32Array(n)]));
    const recCount = new Float64Array(nItems), sum = Object.fromEntries(PER_USER.map(m => [m, 0]));
    let recH = 0, recT = 0, hitH = 0, hitT = 0, sa = 0, na = 0, so = 0, no = 0;   // sa/so: NDCG sums of advantaged / other users
    const put = (m, r, v) => { pu[m][r] = v; sum[m] += v; };   // averages in float64, per-user copies in float32
    for (let r = 0; r < n; r++) {
      const T = truth.row(users[r]), tset = new Set(T), base = r * L;
      let hits = 0, dcg = 0, rr = 0, ap = 0, phi = 0, lt = 0, nov = 0, len = 0;
      for (let k = 0; k < K; k++) {
        const it = lists[base + k];
        if (it < 0) continue;
        len++; recCount[it]++; phi += pop[it]; nov += info[it]; if (tail[it]) { lt++; recT++; } else recH++;
        if (tset.has(it)) { hits++; dcg += disc[k]; if (!rr) rr = 1 / (k + 1); ap += hits / (k + 1); if (tail[it]) hitT++; else hitH++; }
      }
      let idcg = 0; for (let k = 0; k < Math.min(T.length, K); k++) idcg += disc[k];
      put('Recall', r, hits / T.length); put('Precision', r, hits / K); put('NDCG', r, dcg / idcg); if (adv[users[r]]) { sa += dcg / idcg; na++; } else { so += dcg / idcg; no++; } put('MRR', r, rr);
      put('MAP', r, ap / Math.min(T.length, K)); put('HR', r, hits > 0 ? 1 : 0);
      put('ARP', r, len ? phi / len : 0); put('APLT', r, len ? lt / len : 0); put('ACLT', r, lt); put('Novelty', r, len ? nov / len : 0);
    }
    for (const m of PER_USER) { out.agg[`${m}@${K}`] = sum[m] / n; out.perUser[`${m}@${K}`] = pu[m]; }
    // list-level metrics
    let covered = 0, pairsCommon = 0;
    for (const c of recCount) { if (c > 0) covered++; pairsCommon += c * (c - 1) / 2; }
    out.agg[`Coverage@${K}`] = covered / nItems;
    out.agg[`Gini@${K}`] = gini(recCount);
    out.agg[`Personalization@${K}`] = n > 1 ? 1 - pairsCommon / (K * n * (n - 1) / 2) : 0;
    out.agg[`PopRSP@${K}`] = relStd([recH / candH, recT / candT]);
    out.agg[`PopREO@${K}`] = relStd([hitH / relH, hitT / relT]);
    out.agg[`UGF@${K}`] = na && no ? Math.abs(sa / na - so / no) : null;
  }
  return out;
}

/** Population standard deviation over mean (as numpy std/mean); null when undefined (a group is empty or both are 0). */
export function relStd(v) {
  if (v.some(x => !Number.isFinite(x))) return null;
  const m = v.reduce((a, b) => a + b, 0) / v.length;
  if (!(m > 0)) return null;
  return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length) / m;
}

/** Advantaged users of Li et al. (WWW 2021): the top 5% of all users by number of training interactions (ties by
 * user index). Returns a Uint8Array over user ids. */
export function advantaged(ctx, share = 0.05) {
  const nu = ctx.nUsers, cnt = Int32Array.from({ length: nu }, (_, u) => ctx.seen.ptr[u + 1] - ctx.seen.ptr[u]);
  const ix = Array.from({ length: nu }, (_, u) => u).sort((a, b) => cnt[b] - cnt[a] || a - b), adv = new Uint8Array(nu);
  for (let k = 0; k < Math.ceil(share * nu); k++) adv[ix[k]] = 1;
  return adv;
}

export function gini(x) {
  const s = Float64Array.from(x).sort(), n = s.length;
  let num = 0, den = 0;
  for (let j = 0; j < n; j++) { num += (2 * (j + 1) - n - 1) * s[j]; den += s[j]; }
  return den ? num / (n * den) : 0;
}

/** The course project's own diagnostics (src/eval2.py metrics), used only on the Case study page and to check that
 * this engine reproduces the project's numbers. head = top 20% items by training popularity (`head` can be given to
 * use the project's tie order). */
export function caseStudyMetrics(ctx, lists, L, K = 20, head = null) {
  const { users, truth, pop } = ctx, ni = pop.length;
  if (!head) {
    head = new Uint8Array(ni);
    Array.from(pop, (_, i) => i).sort((a, b) => pop[b] - pop[a] || a - b).slice(0, Math.ceil(0.2 * ni)).forEach(i => { head[i] = 1; });
  }
  let tr = 0, trN = 0, rh = 0, rhN = 0, gh = 0;
  for (let r = 0; r < users.length; r++) {
    const T = truth.row(users[r]), tset = new Set(T), tailT = new Set(Array.from(T).filter(i => !head[i]));
    let tailHits = 0;
    for (let k = 0; k < K; k++) { const it = lists[r * L + k]; rh += head[it]; rhN++; if (tailT.has(it)) tailHits++; }
    if (tailT.size) { tr += tailHits / tailT.size; trN++; }
    let h = 0; for (const i of T) h += head[i]; gh += h / T.length;
  }
  const headRatio = rh / rhN, truthHead = gh / users.length;
  return { [`TailRecall@${K}`]: tr / trN, [`HeadRatio@${K}`]: headRatio, HeadRatio_truth: truthHead, HeadGap: headRatio - truthHead };
}

// ------------------------------------------------------------------------------------------------ slices
/** Equal-time steps over the evaluation period (Protocol C-style reporting of a static list: the same standard
 * metrics computed on each step's interactions). Returns [{ start, end, ctx, rows }] where rows maps the step's
 * users to rows of the full list matrix. */
export function timeSteps(ctx, nSteps = 12) {
  const split = ctx.stage === 'test' ? ctx.ds.test : ctx.ds.valid;
  let t0 = Infinity, t1 = -Infinity; for (const t of split.t) { if (t < t0) t0 = t; if (t > t1) t1 = t; }
  const w = (t1 - t0) / nSteps || 1, row = new Map(Array.from(ctx.users, (u, r) => [u, r])), out = [];
  for (let s = 0; s < nSteps; s++) {
    const us = [], is = [];
    for (let j = 0; j < split.u.length; j++) { const k = Math.min(nSteps - 1, Math.floor((split.t[j] - t0) / w)); if (k === s) { us.push(split.u[j]); is.push(split.i[j]); } }
    const truth = csr(ctx.nUsers, us, is), users = [];
    for (let u = 0; u < ctx.nUsers; u++) if (truth.ptr[u + 1] > truth.ptr[u]) users.push(u);
    out.push({ start: t0 + s * w, end: t0 + (s + 1) * w, rows: Int32Array.from(users, u => row.get(u)),
      ctx: { ...ctx, truth, users: Int32Array.from(users) } });
  }
  return out;
}
/** rows of a list matrix (L columns) for a subset of users */
export function pickRows(lists, L, rows) {
  const out = new Int32Array(rows.length * L);
  rows.forEach((r, k) => out.set(lists.subarray(r * L, r * L + L), k * L));
  return out;
}

/** User groups used for slicing (not metrics): activity tertiles by number of training interactions, and the
 * popularity-profile groups of Abdollahpouri et al. (UMAP 2021): niche / diverse / blockbuster = bottom 20%, middle
 * 60%, top 20% of users by the share of short-head items in their profile. */
export function userGroups(ctx) {
  const n = ctx.users.length, act = new Float64Array(n), headShare = new Float64Array(n);
  ctx.users.forEach((u, r) => { const s = ctx.seen.row(u); act[r] = s.length; let h = 0; for (const i of s) h += 1 - ctx.longTail[i]; headShare[r] = s.length ? h / s.length : 0; });
  const cuts = (a, qs) => { const s = Float64Array.from(a).sort(); return qs.map(q => s[Math.min(s.length - 1, Math.floor(q * s.length))]); };
  const [a1, a2] = cuts(act, [1 / 3, 2 / 3]), [p1, p2] = cuts(headShare, [0.2, 0.8]);
  const activity = Uint8Array.from(act, x => (x < a1 ? 0 : x < a2 ? 1 : 2));
  const profile = Uint8Array.from(headShare, x => (x < p1 ? 0 : x < p2 ? 1 : 2));
  return { activity, profile, labels: { activity: ['low activity', 'medium activity', 'high activity'], profile: ['niche', 'diverse', 'blockbuster'] },
    cuts: { activity: [a1, a2], profileHeadShare: [p1, p2] } };
}

/** Share of all recommendation slots (top-K) going to each decile of items ranked by training popularity. */
export function exposureByDecile(ctx, lists, L, K = 20) {
  const ix = Array.from(ctx.pop, (_, i) => i).sort((a, b) => ctx.pop[b] - ctx.pop[a] || a - b), dec = new Uint8Array(ctx.nItems);
  ix.forEach((i, r) => { dec[i] = Math.min(9, Math.floor(10 * r / ix.length)); });
  const c = new Float64Array(10); let tot = 0;
  for (let r = 0; r < ctx.users.length; r++) for (let k = 0; k < K; k++) { const it = lists[r * L + k]; if (it >= 0) { c[dec[it]]++; tot++; } }
  return Array.from(c, x => x / tot);
}

/** Identifies a split by its sizes, so a dataset loaded in the browser can be matched to a reference track (the
 * course project's pre-split files and protocol A on the official raw file give the same fingerprint). */
export function fingerprint(stats, ctx) {
  return [stats.users, stats.items, stats.train, stats.valid, stats.test, ctx.users.length].join('-');
}
/** Mean share of long-tail items among each evaluation user's test interactions (descriptive reference for APLT). */
export function truthTailShare(ctx) {
  let s = 0;
  for (const u of ctx.users) { const T = ctx.truth.row(u); let t = 0; for (const i of T) t += ctx.longTail[i]; s += t / T.length; }
  return s / ctx.users.length;
}

/** Everything the platform keeps about one run on one evaluation context: aggregates, per-user arrays (for
 * significance tests and slices), per-step accuracy and exposure by popularity decile. */
export function analyze(ctx, lists, L, steps) {
  const ev = evaluate(ctx, lists, L);
  const temporal = steps.map(s => { if (!s.rows.length) return null; const e = evaluate(s.ctx, pickRows(lists, L, s.rows), L).agg; return { NDCG: e['NDCG@20'], Recall: e['Recall@20'] }; });
  return { agg: ev.agg, perUser: ev.perUser, temporal, exposure: exposureByDecile(ctx, lists, L), L };
}

// ------------------------------------------------------------------------------------------------ submissions
/**
 * Read a submitted recommendation file "user,item,rank" (header optional; original dataset ids; rank 1 = best).
 * Checks it against the protocol and returns { lists, L, errors, warnings }.
 */
export function readSubmission(text, ctx, maxErrors = 20) {
  const { ds, users, seen } = ctx;
  const uIndex = new Map(ds.userIds.map((id, x) => [String(id), x])), iIndex = new Map(ds.itemIds.map((id, x) => [String(id), x]));
  const row = new Map(Array.from(users, (u, r) => [u, r]));
  const lines = text.split(/\r?\n/), sep = lines[0].includes('\t') ? '\t' : ',';
  const start = /[a-z]/i.test(lines[0]) ? 1 : 0;
  const per = new Map(), errors = [], warnings = [];
  const err = m => { if (errors.length < maxErrors) errors.push(m); else if (errors.length === maxErrors) errors.push('… more errors not shown'); };
  let unknownU = 0, notEval = 0;
  for (let k = start; k < lines.length; k++) {
    const l = lines[k].trim(); if (!l) continue;
    const [us, is, rs] = l.split(sep).map(s => s.trim().replace(/^"|"$/g, ''));
    const u = uIndex.get(us), i = iIndex.get(is), rank = Number(rs);
    if (u === undefined) { unknownU++; continue; }
    if (i === undefined) { err(`line ${k + 1}: item "${is}" is not in the training catalogue`); continue; }
    if (!Number.isInteger(rank) || rank < 1) { err(`line ${k + 1}: rank must be a positive integer`); continue; }
    if (!row.has(u)) { notEval++; continue; }
    if (!per.has(u)) per.set(u, []);
    per.get(u).push([rank, i, k + 1]);
  }
  if (unknownU) warnings.push(`${unknownU} lines name users that are not in this split (ignored)`);
  if (notEval) warnings.push(`${notEval} lines are for users without test interactions (ignored)`);
  let L = Infinity;
  for (const [, rs] of per) L = Math.min(L, rs.length);
  if (per.size < users.length) err(`${users.length - per.size} of ${users.length} evaluation users have no list (every test user needs one)`);
  if (!Number.isFinite(L)) L = 0;
  if (L < 10) err(`lists must have at least 10 items per user (shortest has ${L})`);
  const lists = new Int32Array(users.length * Math.max(L, 1)).fill(-1);
  for (const [u, rs] of per) {
    rs.sort((a, b) => a[0] - b[0]);
    const r = row.get(u), s = seen.row(u), got = new Set();
    for (let k = 0; k < rs.length; k++) {
      const [rank, i, line] = rs[k];
      if (k > 0 && rank === rs[k - 1][0]) err(`line ${line}: user ${ds.userIds[u]} has two items at rank ${rank}`);
      if (got.has(i)) err(`line ${line}: user ${ds.userIds[u]} gets item ${ds.itemIds[i]} twice`);
      got.add(i);
      if (binHas(s, i)) err(`line ${line}: item ${ds.itemIds[i]} is already in the training data of user ${ds.userIds[u]} (training items must be excluded)`);
      if (k < L) lists[r * L + k] = i;
    }
  }
  return { lists, L, errors, warnings, users: per.size };
}
function binHas(a, x) { let lo = 0, hi = a.length - 1; while (lo <= hi) { const m = (lo + hi) >> 1; if (a[m] === x) return true; if (a[m] < x) lo = m + 1; else hi = m - 1; } return false; }

/** Write lists (internal ids) as a submission file with original ids. */
export function writeSubmission(ctx, lists, L) {
  const { ds, users } = ctx, out = ['user,item,rank'];
  for (let r = 0; r < users.length; r++) for (let k = 0; k < L; k++) { const it = lists[r * L + k]; if (it >= 0) out.push(`${ds.userIds[users[r]]},${ds.itemIds[it]},${k + 1}`); }
  return out.join('\n') + '\n';
}
