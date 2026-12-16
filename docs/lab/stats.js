// Significance testing for paired per-user metrics, as commonly reported in RecSys / IR papers:
// paired t-test, Wilcoxon signed-rank test (normal approximation, as scipy.stats.wilcoxon for large n),
// Holm–Bonferroni correction for several comparisons, and percentile bootstrap confidence intervals.
import { mulberry32 } from './data.js';

export function mean(a) { let s = 0; for (const x of a) s += x; return s / a.length; }

/** 95% percentile bootstrap CI of the mean (B resamples of users, fixed seed). */
export function bootstrapCI(a, { B = 1000, seed = 2020, alpha = 0.05 } = {}) {
  const n = a.length, rnd = mulberry32(seed), means = new Float64Array(B);
  for (let b = 0; b < B; b++) { let s = 0; for (let j = 0; j < n; j++) s += a[Math.floor(rnd() * n)]; means[b] = s / n; }
  means.sort();
  return [means[Math.floor((alpha / 2) * B)], means[Math.min(B - 1, Math.ceil((1 - alpha / 2) * B) - 1)]];
}

// regularized incomplete beta I_x(a,b) (continued fraction, Numerical Recipes betacf)
function lgamma(x) {
  const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
  let y = x, t = x + 5.5; t -= (x + 0.5) * Math.log(t);
  let s = 1.000000000190015; for (const v of c) s += v / ++y;
  return -t + Math.log(2.5066282746310005 * s / x);
}
function betacf(a, b, x) {
  const FPMIN = 1e-300; let qab = a + b, qap = a + 1, qam = a - 1, c = 1, d = 1 - qab * x / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN; d = 1 / d; let h = d;
  for (let m = 1; m <= 300; m++) {
    const m2 = 2 * m; let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN; c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN; d = 1 / d; h *= d * c;
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN; c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN; d = 1 / d;
    const del = d * c; h *= del; if (Math.abs(del - 1) < 3e-16) break;
  }
  return h;
}
function ibeta(x, a, b) {
  if (x <= 0) return 0; if (x >= 1) return 1;
  const bt = Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  return x < (a + 1) / (a + b + 2) ? bt * betacf(a, b, x) / a : 1 - bt * betacf(b, a, 1 - x) / b;
}
/** two-sided p-value of Student's t with df degrees of freedom */
export function tTwoSided(t, df) { return ibeta(df / (df + t * t), df / 2, 0.5); }
/** two-sided p-value of a standard normal z */
export function zTwoSided(z) { return erfc(Math.abs(z) / Math.SQRT2); }
function erfc(x) {   // Numerical Recipes erfcc, |error| < 1.2e-7
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 +
    t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}

/** Paired t-test of a vs b (same users). */
export function pairedT(a, b) {
  const n = a.length; let m = 0; for (let j = 0; j < n; j++) m += a[j] - b[j]; m /= n;
  let ss = 0; for (let j = 0; j < n; j++) { const d = a[j] - b[j] - m; ss += d * d; }
  const sd = Math.sqrt(ss / (n - 1));
  if (sd === 0) return { diff: m, t: m === 0 ? 0 : Infinity, df: n - 1, p: m === 0 ? 1 : 0 };
  const t = m / (sd / Math.sqrt(n));
  return { diff: m, t, df: n - 1, p: tTwoSided(t, n - 1) };
}

/** Wilcoxon signed-rank test (zero differences dropped, average ranks for ties, tie-corrected variance,
 * normal approximation without continuity correction — the scipy.stats.wilcoxon defaults for large samples). */
export function wilcoxon(a, b) {
  const d = []; for (let j = 0; j < a.length; j++) { const x = a[j] - b[j]; if (x !== 0) d.push(x); }
  const n = d.length; if (!n) return { n: 0, z: 0, p: 1 };
  const ix = d.map((_, j) => j).sort((x, y) => Math.abs(d[x]) - Math.abs(d[y])), rank = new Float64Array(n);
  let tieTerm = 0;
  for (let s = 0; s < n;) {
    let e = s; while (e + 1 < n && Math.abs(d[ix[e + 1]]) === Math.abs(d[ix[s]])) e++;
    const r = (s + e) / 2 + 1, t = e - s + 1; for (let c = s; c <= e; c++) rank[ix[c]] = r;
    tieTerm += t * t * t - t; s = e + 1;
  }
  let wPlus = 0; for (let j = 0; j < n; j++) if (d[j] > 0) wPlus += rank[j];
  const mu = n * (n + 1) / 4, sigma = Math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - tieTerm / 48);
  const z = (wPlus - mu) / sigma;
  return { n, z, p: zTwoSided(z) };
}

/** Holm–Bonferroni adjusted p-values (same order as input). */
export function holm(ps) {
  const m = ps.length, ix = ps.map((_, j) => j).sort((x, y) => ps[x] - ps[y]), adj = new Array(m);
  let run = 0;
  ix.forEach((j, k) => { run = Math.max(run, Math.min(1, (m - k) * ps[j])); adj[j] = run; });
  return adj;
}
