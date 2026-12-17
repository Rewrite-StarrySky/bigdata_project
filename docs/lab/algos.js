// RecLab built-in baselines. Every algorithm follows one interface, the same one the future plug-in editor exposes:
//   fit(ctx, params, progress) -> model        ctx = core.context(ds, stage); trains on ctx.fit only
//   score(model, u, out)                       writes a score for every item into out (Float64Array(nItems))
// Re-rankers take a base algorithm's candidate list. `card` is the design-level description shown in the platform;
// the measured strengths and weaknesses come from the report, never from here.
import { csr, topK } from './core.js';
import { mulberry32 } from './data.js';

// ------------------------------------------------------------------------------------------------ helpers
function randn(rnd) { let u = 0, v = 0; while (u === 0) u = rnd(); v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
function itemUsers(ctx) { return csr(ctx.nItems, ctx.fit.i, ctx.fit.u); }

/** Cholesky factorisation in place (lower triangle, row-major n x n). Returns false if not positive definite. */
function cholesky(A, n, progress = null) {
  for (let j = 0; j < n; j++) {
    if (progress && j % 100 === 0) { const x = j / n; progress(x * x * (3 - 2 * x)); }   // share of the work done by column j
    let d = A[j * n + j];
    for (let k = 0; k < j; k++) d -= A[j * n + k] * A[j * n + k];
    if (d <= 0) return false;
    d = Math.sqrt(d); A[j * n + j] = d;
    for (let i = j + 1; i < n; i++) {
      let s = A[i * n + j];
      const ri = i * n, rj = j * n;
      for (let k = 0; k < j; k++) s -= A[ri + k] * A[rj + k];
      A[ri + j] = s / d;
    }
  }
  return true;
}
function cholSolve(L, n, b, x) {  // L L^T x = b
  for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i * n + k] * x[k]; x[i] = s / L[i * n + i]; }
  for (let i = n - 1; i >= 0; i--) { let s = x[i]; for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k]; x[i] = s / L[i * n + i]; }
}

/** Gram matrix GᵀG (lower triangle) of a row-major n x d matrix. */
export function gram(G, d) {
  const GtG = new Float64Array(d * d);
  for (let r = 0; r < G.length / d; r++) { const o = r * d; for (let a = 0; a < d; a++) { const ga = G[o + a]; if (!ga) continue; for (let c = 0; c <= a; c++) GtG[a * d + c] += ga * G[o + c]; } }
  return GtG;
}
/** iALS half-step for rows f0..f1-1 of F given fixed G: (GᵀG + α·Σ g gᵀ + reg·I) f = (1+α)·Σ g over the row's items.
 * F holds row f at (f - off)·d; a row whose system is not positive definite keeps its previous value.
 * The sequential fit and the browser's parallel fit both call this, so their results are identical. */
export function ialsRows(G, GtG, rows, f0, f1, d, alpha, reg, F, off) {
  const A = new Float64Array(d * d), b = new Float64Array(d), x = new Float64Array(d);
  for (let f = f0; f < f1; f++) {
    const its = rows.row(f);
    A.set(GtG); b.fill(0);
    for (const g of its) { const o = g * d; for (let a = 0; a < d; a++) { const ga = G[o + a]; b[a] += (1 + alpha) * ga; const s = alpha * ga; for (let c = 0; c <= a; c++) A[a * d + c] += s * G[o + c]; } }
    for (let a = 0; a < d; a++) { A[a * d + a] += reg; for (let c = a + 1; c < d; c++) A[a * d + c] = A[c * d + a]; }
    if (!cholesky(A, d)) continue;
    cholSolve(A, d, b, x); F.set(x, (f - off) * d);
  }
}
function ialsInit(ctx, p) {
  const d = p.factors, rnd = mulberry32(p.seed + 7);
  const X = Float64Array.from({ length: ctx.nUsers * d }, () => 0.01 * randn(rnd)), Y = Float64Array.from({ length: ctx.nItems * d }, () => 0.01 * randn(rnd));
  return { X, Y, d, ui: ctx.seen, iu: itemUsers(ctx) };
}

// ------------------------------------------------------------------------------------------------ algorithms
export const ALGOS = {
  random: {
    name: 'Random', kind: 'base', params: [{ key: 'seed', default: 0, grid: [0] }],
    card: { idea: 'Scores every item with a random number.', role: 'Lower bound: any useful method must beat it.',
      strengths: ['No popularity bias by construction', 'Maximal coverage'], weaknesses: ['No relevance signal'], cost: 'O(|I|) per user', refs: [] },
    fit: (ctx, p) => ({ seed: p.seed }),
    score: (m, u, out) => { const r = mulberry32(m.seed * 1000003 + u); for (let i = 0; i < out.length; i++) out[i] = r(); },
  },

  mostpop: {
    name: 'MostPop', kind: 'base', params: [],
    card: { idea: 'Recommends the items with the most training interactions, the same list for everyone (minus items already seen).',
      role: 'Non-personalised baseline; known to look strong in offline accuracy on popularity-skewed data.',
      strengths: ['Trivial to compute and explain', 'Good accuracy when demand is concentrated on a few items'],
      weaknesses: ['No personalisation', 'Maximal popularity bias and minimal coverage'], cost: 'O(|I|)',
      refs: ['Cremonesi, Koren & Turrin, Performance of recommender algorithms on top-N recommendation tasks, RecSys 2010'] },
    fit: ctx => ({ pop: ctx.pop }),
    score: (m, u, out) => out.set(m.pop),
  },

  recentpop: {
    name: 'RecentPop', kind: 'base', params: [{ key: 'share', default: 0.1, grid: [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2] }],
    card: { idea: 'Popularity counted only over the most recent share of training interactions (default: the last 10%).',
      role: 'Time-aware non-personalised baseline: tests whether "what is popular now" beats "what was popular overall".',
      strengths: ['Follows popularity drift', 'Trivial to update'], weaknesses: ['No personalisation', 'Ignores long-term taste'],
      cost: 'O(|I|)', refs: [] },
    fit: (ctx, p) => {
      const t = Array.from(ctx.fit.t).sort((a, b) => a - b), cut = t[Math.floor((1 - p.share) * (t.length - 1))];
      const c = new Float64Array(ctx.nItems);
      for (let j = 0; j < ctx.fit.i.length; j++) if (ctx.fit.t[j] >= cut) c[ctx.fit.i[j]]++;
      for (let i = 0; i < c.length; i++) c[i] += ctx.pop[i] * 1e-9;   // break ties by overall popularity
      return { pop: c };
    },
    score: (m, u, out) => out.set(m.pop),
  },

  itemknn: {
    name: 'ItemKNN', kind: 'base',
    params: [{ key: 'k', default: 100, grid: [100, 200, 500, 1000, 2000, 5000] }, { key: 'shrink', default: 10, grid: [0, 10, 100, 1000] }],
    card: { idea: 'Item-based collaborative filtering: cosine similarity between item columns of the user-item matrix (with a shrink term), keep each item\'s k nearest neighbours, score = sum of similarities to the user\'s items.',
      role: 'Classic neighbourhood baseline; a strong competitor in reproducibility studies when tuned.',
      strengths: ['Explainable ("because you interacted with X")', 'No training loop; deterministic'],
      weaknesses: ['Long-tail items have few co-occurrences, so they get weak neighbours', 'Similarity is static over time'],
      cost: 'fit O(Σ_u |I_u|²), memory O(|I|·k)',
      refs: ['Sarwar et al., Item-based collaborative filtering recommendation algorithms, WWW 2001',
        'Deshpande & Karypis, Item-based top-N recommendation algorithms, TOIS 2004',
        'Ferrari Dacrema et al., Are we really making much progress?, RecSys 2019'] },
    fit: (ctx, p, progress) => {
      const ni = ctx.nItems, iu = itemUsers(ctx), ui = ctx.seen, k = Math.min(p.k, ni - 1);
      const deg = Float64Array.from({ length: ni }, (_, i) => iu.ptr[i + 1] - iu.ptr[i]);
      const nb = new Int32Array(ni * k).fill(-1), sim = new Float32Array(ni * k), co = new Float64Array(ni), touched = [];
      for (let i = 0; i < ni; i++) {
        for (const u of iu.row(i)) for (const j of ui.row(u)) { if (co[j] === 0) touched.push(j); co[j]++; }
        co[i] = 0;
        const cand = [];
        for (const j of touched) if (j !== i && co[j] > 0) cand.push([j, co[j] / (Math.sqrt(deg[i] * deg[j]) + p.shrink)]);
        for (const j of touched) co[j] = 0;
        touched.length = 0;
        cand.sort((a, b) => b[1] - a[1] || a[0] - b[0]);
        for (let x = 0; x < Math.min(k, cand.length); x++) { nb[i * k + x] = cand[x][0]; sim[i * k + x] = cand[x][1]; }
        if (progress && i % 500 === 0) progress(i / ni);
      }
      return { nb, sim, k, seen: ui };
    },
    score: (m, u, out) => {
      out.fill(0);
      for (const i of m.seen.row(u)) for (let x = 0; x < m.k; x++) { const j = m.nb[i * m.k + x]; if (j < 0) break; out[j] += m.sim[i * m.k + x]; }
    },
  },

  ials: {
    name: 'iALS', kind: 'base',
    params: [{ key: 'factors', default: 64, grid: [64] }, { key: 'reg', default: 100, grid: [10, 100, 1000] },
      { key: 'alpha', default: 0.5, grid: [0.05, 0.1, 0.25, 0.5, 2] }, { key: 'iters', default: 15, grid: [15] }, { key: 'seed', default: 0, grid: [0] }],
    card: { idea: 'Matrix factorisation for implicit feedback: every user-item pair is a positive or negative example, observed pairs get confidence 1+α; solved by alternating least squares.',
      role: 'The standard latent-factor baseline for implicit data; competitive with recent models when tuned.',
      strengths: ['Uses all unobserved pairs as weak negatives without sampling', 'Each ALS step has a closed form; scales linearly in interactions'],
      weaknesses: ['Sensitive to regularisation and α (needs tuning)', 'Static: no notion of time', 'Latent factors favour popular items'],
      cost: 'per iteration O(|R|·d² + (|U|+|I|)·d³)',
      refs: ['Hu, Koren & Volinsky, Collaborative filtering for implicit feedback datasets, ICDM 2008',
        'Rendle et al., Revisiting the performance of iALS on item recommendation benchmarks, RecSys 2022'] },
    fit: (ctx, p, progress) => {
      const { X, Y, d, ui, iu } = ialsInit(ctx, p);
      const half = (F, G, rows, nF) => ialsRows(G, gram(G, d), rows, 0, nF, d, p.alpha, p.reg, F, 0);
      for (let it = 0; it < p.iters; it++) { half(X, Y, ui, ctx.nUsers); half(Y, X, iu, ctx.nItems); if (progress) progress((it + 1) / p.iters); }
      return { X, Y, d };
    },
    /** the same computation with the rows of each half-step spread over a pool of workers (see lab/pool.js) */
    fitPar: async (ctx, p, progress, pool) => {
      const { X, Y, d, ui, iu } = ialsInit(ctx, p);
      pool.setRows({ ui, iu });
      for (let it = 0; it < p.iters; it++) {
        await pool.ialsHalf(X, Y, 'ui', ctx.nUsers, gram(Y, d), d, p);
        await pool.ialsHalf(Y, X, 'iu', ctx.nItems, gram(X, d), d, p);
        if (progress) progress((it + 1) / p.iters);
      }
      return { X, Y, d };
    },
    score: (m, u, out) => {
      const { X, Y, d } = m, o = u * d;
      for (let i = 0; i < out.length; i++) { let s = 0; const q = i * d; for (let a = 0; a < d; a++) s += X[o + a] * Y[q + a]; out[i] = s; }
    },
  },

  ease: {
    name: 'EASE', kind: 'base', maxItems: 5000,
    params: [{ key: 'lambda', default: 2000, grid: [500, 2000, 5000, 10000, 20000, 50000, 100000] }],
    card: { idea: 'A linear item-item model B learned in closed form: minimise ||X − XB||² + λ||B||² with diag(B)=0; B = −P/diag(P) with P = (XᵀX + λI)⁻¹.',
      role: 'A strong, simple baseline; often matches or beats deep models on top-N benchmarks.',
      strengths: ['Closed form, no sampling or epochs', 'Captures negative item-item relations'],
      weaknesses: [`Needs a dense |I|×|I| inverse: O(|I|³) time, O(|I|²) memory (offered only up to 5,000 items)`, 'Static over time'],
      cost: 'O(|I|³)', refs: ['Steck, Embarrassingly shallow autoencoders for sparse data, WWW 2019'] },
    fit: (ctx, p, progress) => {
      const n = ctx.nItems;
      if (n > 5000) throw new Error(`EASE needs a ${n}×${n} inverse; offered only up to 5,000 items`);
      const ui = ctx.seen, G = new Float64Array(n * n);
      for (let u = 0; u < ctx.nUsers; u++) { const r = ui.row(u); for (let a = 0; a < r.length; a++) { const ra = r[a] * n; for (let c = 0; c <= a; c++) G[ra + r[c]]++; } }
      for (let a = 0; a < n; a++) { G[a * n + a] += p.lambda; for (let c = a + 1; c < n; c++) G[a * n + c] = G[c * n + a]; }
      // progress follows the work: the factorisation, the triangular solves and the product each take about n³/6 steps
      const cube = x => 1 - (1 - x) ** 3;
      if (progress) progress(0.02);
      if (!cholesky(G, n, progress && (f => progress(0.02 + 0.33 * f)))) throw new Error('EASE: Gram matrix not positive definite');
      // P = (L Lᵀ)⁻¹ = Mᵀ M with M = L⁻¹. Row c of Mᵀ (column c of M) solves L m = e_c and is zero before c, so it is
      // written over the upper triangle of G, which the Cholesky factor (lower triangle) does not use; row c of L is
      // only needed up to that solve. Every loop then reads memory contiguously.
      const m = G;
      for (let c = 0; c < n; c++) {
        const rc = c * n;
        m[rc + c] = 1 / G[rc + c];
        for (let i = c + 1; i < n; i++) { const ri = i * n; let s = 0; for (let k = c; k < i; k++) s -= G[ri + k] * m[rc + k]; m[rc + i] = s / G[ri + i]; }
        if (progress && c % 100 === 0) progress(0.35 + 0.325 * cube(c / n));
      }
      const P = new Float32Array(n * n);
      for (let r = 0; r < n; r++) {
        const rr = r * n;
        for (let c = r; c < n; c++) { const rc = c * n; let s = 0; for (let k = c; k < n; k++) s += m[rr + k] * m[rc + k]; P[rr + c] = P[rc + r] = s; }
        if (progress && r % 100 === 0) progress(0.675 + 0.325 * cube(r / n));
      }
      const diag = Float64Array.from({ length: n }, (_, i) => P[i * n + i]);
      for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) P[r * n + c] = r === c ? 0 : -P[r * n + c] / diag[c];
      return { B: P, n, seen: ui };
    },
    score: (m, u, out) => { out.fill(0); const n = m.n; for (const i of m.seen.row(u)) { const o = i * n; for (let j = 0; j < n; j++) out[j] += m.B[o + j]; } },
  },
};

// λ is a trade-off, so reference runs report several values instead of tuning it on accuracy (which would always pick the
// smallest change). The candidate pool has to contain long-tail items at all: on MovieLens-1M an iALS top-100 holds none
// on average and a top-1,000 about 190 per user, so the pool is 1,000 (pool·K per user stays small).
const XQ_PARAMS = [{ key: 'lambda', default: 0.9, grid: [0.5, 0.75, 0.9] }, { key: 'pool', default: 1000, grid: [1000] }];
export const RERANKERS = {
  'xquad-binary': {
    name: 'xQuAD (binary)', params: XQ_PARAMS,
    card: { idea: 'Re-ranks the top-1,000 candidates of any model, adding a bonus for long-tail items until the list contains one; the bonus is weighted by the user\'s own share of long-tail items.',
      role: 'Post-processing popularity-bias mitigation that works on top of any recommender.',
      strengths: ['Model-agnostic', 'Personalised to each user\'s long-tail tolerance'], weaknesses: ['Minimal change: stops after one long-tail item', 'Costs some accuracy', 'When users\' profiles hold few long-tail items, only λ close to 1 changes the lists'],
      cost: 'O(pool·K) per user', refs: ['Abdollahpouri, Burke & Mobasher, Managing popularity bias in recommender systems with personalized re-ranking, FLAIRS 2019',
        'Santos, Macdonald & Ounis, Exploiting query reformulations for web search result diversification, WWW 2010'] },
  },
  'xquad-smooth': {
    name: 'xQuAD (smooth)', params: XQ_PARAMS,
    card: { idea: 'As binary xQuAD, but the bonus shrinks smoothly with the share of each category (short head / long tail) already in the list.',
      role: 'Post-processing popularity-bias mitigation that works on top of any recommender.',
      strengths: ['Model-agnostic', 'Promotes several long-tail items, personalised to the user'], weaknesses: ['Costs some accuracy; λ sets the trade-off', 'When users\' profiles hold few long-tail items, only λ close to 1 changes the lists'],
      cost: 'O(pool·K) per user', refs: ['Abdollahpouri, Burke & Mobasher, FLAIRS 2019 (Eq. 4, "Smooth xQuAD")'] },
  },
};

// ------------------------------------------------------------------------------------------------ running
/** Top-L lists for ctx.users. spec = { algo, params, rerank?: { id, params } }. Returns { lists, L, fitMs, recMs }. */
export function run(ctx, spec, L = 50, progress = null) {
  const A = ALGOS[spec.algo], t0 = performance.now();
  const model = A.fit(ctx, { ...defaults(A.params), ...spec.params }, progress && (f => progress('fit', f)));
  return recommend(ctx, spec, A, model, L, progress, performance.now() - t0);
}
/** as run(), but an algorithm with fitPar trains on the worker pool (identical results, less waiting) */
export async function runAsync(ctx, spec, L = 50, progress = null, pool = null) {
  const A = ALGOS[spec.algo];
  if (!pool || !A.fitPar) return run(ctx, spec, L, progress);
  const t0 = performance.now();
  const model = await A.fitPar(ctx, { ...defaults(A.params), ...spec.params }, progress && (f => progress('fit', f)), pool);
  return recommend(ctx, spec, A, model, L, progress, performance.now() - t0);
}
function recommend(ctx, spec, A, model, L, progress, fitMs) {
  const t1 = performance.now();
  const users = ctx.users, lists = new Int32Array(users.length * L).fill(-1), sc = new Float64Array(ctx.nItems);
  const R = spec.rerank && RERANKERS[spec.rerank.id], rp = R && { ...defaults(R.params), ...spec.rerank.params };
  const pool = R ? rp.pool : L;
  for (let r = 0; r < users.length; r++) {
    const u = users[r];
    A.score(model, u, sc);
    const top = topK(sc, ctx.seen.row(u), pool);
    const out = R ? xquad(top, ctx, u, rp.lambda, spec.rerank.id === 'xquad-smooth', L) : top.items;
    lists.set(out.subarray(0, L), r * L);
    if (progress && r % 200 === 0) progress('recommend', r / users.length);
  }
  return { lists, L, fitMs, recMs: performance.now() - t1, msPerUser: (performance.now() - t1) / users.length };
}
export function defaults(params) { return Object.fromEntries(params.map(p => [p.key, p.default])); }

/** xQuAD for popularity (Abdollahpouri et al. 2019, Eq. 4) with categories short head Γ' and long tail Γ.
 * P(v|u): candidate scores min-max normalised to [0,1]; P(c|u): share of the user's training items in c;
 * binary: Π_{i∈S}(1−P(i|c,S)) = 1 if S has no item of c yet, else 0; smooth: (1 − |S∩c|/|S|)^{|S|}. */
export function xquad(top, ctx, u, lambda, smooth, K) {
  const items = top.items, s = top.scores, n = items.length, tail = ctx.longTail;
  let lo = Infinity, hi = -Infinity; for (const v of s) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const rel = Float64Array.from(s, v => (hi > lo ? (v - lo) / (hi - lo) : 1));
  const prof = ctx.seen.row(u); let lt = 0; for (const i of prof) lt += tail[i];
  const pc = [1 - lt / prof.length, lt / prof.length];          // [P(short head|u), P(long tail|u)]
  const used = new Uint8Array(n), out = new Int32Array(Math.min(K, n)), cnt = [0, 0];
  for (let k = 0; k < out.length; k++) {
    const cover = c => (k === 0 ? 1 : smooth ? Math.pow(1 - cnt[c] / k, k) : cnt[c] > 0 ? 0 : 1);
    const bonus = [pc[0] * cover(0), pc[1] * cover(1)];
    let best = -1, bv = -Infinity;
    for (let j = 0; j < n; j++) {
      if (used[j]) continue;
      const v = (1 - lambda) * rel[j] + lambda * bonus[tail[items[j]]];
      if (v > bv) { bv = v; best = j; }
    }
    used[best] = 1; out[k] = items[best]; cnt[tail[items[best]]]++;
  }
  return out;
}
