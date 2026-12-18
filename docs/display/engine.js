// RecLab display page: the course project's in-browser engine, restored unchanged from commit 83d3d21.
// Checked against the Python lists by display/test.html.
// Recommendation engine that runs in the browser. Mirrors pipeline/export.py (ref_rank / ref_lists), which mirrors
// src/trp.py, src/ctrp.py and src/eval2.py:
//   MF      score = u . i
//   DDC     score = u_ddc . i            (u_ddc = u + a*|u|*e_pop + b*|u|*e_pref, learned offline by src/ddc.py)
//   TRP     score = u . i + lam*sc*prior_i, prior_i = log1p(count_i in the M most recent interactions) / std
//   C-TRP   top-K head-only + top-K tail-only candidates merged by TRP score, then a head quota
//           round(K * (1 - rho*(1 - h_u))) (Python round = half to even) with the rest filled by tail items.

export const K = 20;

async function bin(url, Type) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return new Type(await r.arrayBuffer());
}
async function json(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

export class Dataset {
  static async load(ds, root = 'data') {
    const base = `${root}/${ds}`;
    const meta = await json(`${base}/meta.json`);
    const d = new Dataset(meta);
    const counts = await bin(`${base}/counts.u32`, Uint32Array);
    d.counts = [];
    for (let t = 0; t <= meta.steps.length; t++) d.counts.push(counts.subarray(t * d.ni, (t + 1) * d.ni));
    d.bb = {};
    for (const bb of Object.keys(meta.backbones)) {
      const [I, U, Ud] = await Promise.all(['I', 'U', 'Ud'].map(p => bin(`${base}/${p}_${bb}.f32`, Float32Array)));
      d.bb[bb] = { ...meta.backbones[bb], I, U, Ud };
    }
    [d.static, d.replay] = await Promise.all([json(`${base}/static.json`), json(`${base}/replay.json`)]);
    // posters: pipeline/tmdb.py fills tmdb.json (the committed file is an empty placeholder); only datasets with titles
    d.tmdb = meta.titles ? await json(`${base}/tmdb.json`).catch(() => null) : null;
    return d;
  }

  constructor(meta) {
    this.meta = meta; this.ni = meta.n_items; this.dim = meta.dim;
    this.head = Uint8Array.from(meta.head);
    this.titles = meta.titles;
    this.priorCache = new Map();
  }

  title(i) { return this.titles ? this.titles[i] : `Movie #${i}`; }

  // TMDB poster URL and page for item i, or null
  poster(i, size = 'w185') {
    const m = this.tmdb && this.tmdb.items[i];
    return m && m[1] ? `${this.tmdb.image_base}${size}${m[1]}` : null;
  }
  tmdbPage(i) {
    const m = this.tmdb && this.tmdb.items[i];
    return m ? `https://www.themoviedb.org/movie/${m[0]}` : null;
  }

  // prior at step t (t = -1 .. n_steps-1); counts row t+1
  prior(t) {
    if (!this.priorCache.has(t)) this.priorCache.set(t, priorFromCounts(this.counts[t + 1]));
    return this.priorCache.get(t);
  }

  // trend of item i at step t: recent-window count now vs one step earlier (windows have equal size M)
  trend(i, t) {
    const now = this.counts[t + 1][i], prev = this.counts[t][i];
    if (now >= Math.max(prev * 1.1, prev + 2)) return 1;
    if (now <= Math.min(prev / 1.1, prev - 2)) return -1;
    return 0;
  }

  userVec(bb, j, ddc = false) {
    const src = ddc ? this.bb[bb].Ud : this.bb[bb].U;
    return Float64Array.from(src.subarray(j * this.dim, (j + 1) * this.dim));
  }

  // items a sample user had consumed before step t (history + earlier test steps)
  seenBefore(j, t) {
    const u = this.meta.users[j], s = new Set(u.hist);
    for (const [i, st] of u.test) if (st < t) s.add(i);
    return s;
  }
  truthAt(j, t) {
    return new Set(this.meta.users[j].test.filter(([, st]) => st === t).map(([i]) => i));
  }

  scores(bb, uvec) {
    const { I } = this.bb[bb], n = this.ni, dm = this.dim, s = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let acc = 0; const o = i * dm;
      for (let k = 0; k < dm; k++) acc += uvec[k] * I[o + k];
      s[i] = acc;
    }
    return s;
  }

  // engine: 'MF' | 'DDC' | 'TRP' | 'TRP-frozen' | 'C-TRP'
  recommend({ bb, engine, uvec, uddc, seen, t, hu, rho = 0 }) {
    if (engine === 'MF') return rank(this.scores(bb, uvec), seen);
    if (engine === 'DDC') return rank(this.scores(bb, uddc), seen);
    const s = this.scores(bb, uvec), p = this.prior(engine === 'TRP-frozen' ? 0 : t), w = this.bb[bb].lam_scale;
    for (let i = 0; i < s.length; i++) s[i] += w * p[i];
    if (engine === 'TRP' || engine === 'TRP-frozen') return rank(s, seen);
    return calibrate(s, seen, this.head, hu, rho);
  }

  // ---- cold start ("Try it yourself"): approximations, labelled as such in the UI
  coldUser(bb, items) {
    const { I } = this.bb[bb], dm = this.dim, u = new Float64Array(dm);
    for (const i of items) for (let k = 0; k < dm; k++) u[k] += I[i * dm + k] / items.length;
    const nh = items.filter(i => this.head[i]).length;
    const g = this.meta.hu_global, k = this.meta.hu_k;
    const hu = (nh + k * g) / (items.length + k);
    // DDC: population-mean alpha/beta; e_pref from the chosen items as in src/ddc.py epref (top 30% by u.i)
    const D = this.bb[bb].ddc, norm = Math.hypot(...u);
    if (!D) return { uvec: u, uddc: null, hu };   // the group has no DDC run for this backbone
    const ranked = [...items].sort((a, b) => dot(u, I, b, dm) - dot(u, I, a, dm));
    const sel = ranked.slice(0, Math.max(1, Math.floor(items.length * D.topk)));
    const pref = new Float64Array(dm);
    for (const i of sel) {
      const n = Math.hypot(...I.subarray(i * dm, (i + 1) * dm));
      for (let k2 = 0; k2 < dm; k2++) pref[k2] += I[i * dm + k2] / n / sel.length;
    }
    const pn = Math.hypot(...pref);
    const uddc = u.map((x, k2) => x + D.a_mean * norm * D.epop[k2] + D.b_mean * norm * pref[k2] / pn);
    return { uvec: u, uddc, hu };
  }
}

function dot(u, I, i, dm) { let a = 0; for (let k = 0; k < dm; k++) a += u[k] * I[i * dm + k]; return a; }

export function priorFromCounts(c) {
  const n = c.length, v = new Float64Array(n);
  let mean = 0;
  for (let i = 0; i < n; i++) { v[i] = Math.log1p(c[i]); mean += v[i]; }
  mean /= n;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += (v[i] - mean) ** 2;
  const sd = Math.sqrt(ss / n);              // numpy .std(): population standard deviation
  for (let i = 0; i < n; i++) v[i] /= sd;
  return v;
}

// indices sorted by score desc, then item id asc; excludes `seen`; optional pool filter (head flag === want)
export function rank(s, seen, n = K, pool = null, want = 1) {
  const idx = [];
  for (let i = 0; i < s.length; i++) {
    if (seen.has(i)) continue;
    if (pool && pool[i] !== want) continue;
    idx.push(i);
  }
  idx.sort((a, b) => (s[b] - s[a]) || (a - b));
  return idx.slice(0, n);
}

export function bankersRound(x) {
  const f = Math.floor(x), d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

export function calibrate(s, seen, head, hu, rho) {
  const h = rank(s, seen, K, head, 1), t = rank(s, seen, K, head, 0);
  const cand = [...h, ...t].sort((a, b) => (s[b] - s[a]) || (a - b));
  if (rho === 0) return cand.slice(0, K);
  let nh = bankersRound((1 - rho * (1 - hu)) * K);
  const hs = cand.filter(i => head[i]), ts = cand.filter(i => !head[i]);
  nh = Math.min(nh, hs.length);
  const nt = Math.min(K - nh, ts.length); nh = K - nt;
  const keep = new Set([...hs.slice(0, nh), ...ts.slice(0, nt)]);
  return cand.filter(i => keep.has(i)).slice(0, K);
}
