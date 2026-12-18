// RecLab unit tests (node pipeline/lab_test.mjs). Hand-computed toy cases for every metric, the statistics, the
// submission checks and the preprocessing rules.
import assert from 'node:assert/strict';
import { parseInteractions, FORMATS, preprocess, quantile, checksum } from '../docs/lab/data.js';
import { context, evaluate, readSubmission, longTail, topK } from '../docs/lab/core.js';
import { pairedT, wilcoxon, holm, bootstrapCI } from '../docs/lab/stats.js';
import { ALGOS, run } from '../docs/lab/algos.js';

let n = 0;
const close = (a, b, tol = 1e-9, msg = '') => { assert.ok(Math.abs(a - b) <= tol, `${msg}: ${a} vs ${b}`); n++; };
const ok = (c, msg) => { assert.ok(c, msg); n++; };

// ---- quantile = pandas linear
close(quantile([1, 2, 3, 4], 0.8), 3.4, 1e-12, 'quantile');

// ---- toy dataset: hand-built split (bypass preprocess)
const ds = { name: 'toy', protocol: 'presplit', nUsers: 3, nItems: 6, userIds: ['a', 'b', 'c'], itemIds: ['0', '1', '2', '3', '4', '5'],
  train: { u: Int32Array.from([0, 0, 1, 1, 1, 2]), i: Int32Array.from([0, 1, 0, 2, 3, 0]), t: Float64Array.from([1, 2, 3, 4, 5, 6]) },
  valid: { u: new Int32Array(0), i: new Int32Array(0), t: new Float64Array(0) },
  test: { u: Int32Array.from([0, 0, 1]), i: Int32Array.from([2, 4, 4]), t: Float64Array.from([7, 8, 9]) } };
const ctx = context(ds, 'test');
ok(ctx.users.length === 2, 'two evaluation users');
// pop = [3,1,1,1,0,0], total 6; head covers 80% = 4.8 -> items 0 (3), 1 (4), 2 (5) -> head {0,1,2}; tail {3,4,5}
ok(Array.from(longTail(ctx.pop)).join('') === '000111', 'long tail = items 3,4,5');
// user a: truth {2,4}; list [4,3,2] ; user b: truth {4}; list [5,4,1]
const L = 3, lists = Int32Array.from([4, 3, 2, 5, 4, 1]);
// evaluate needs K in KS <= L; use a private K by calling with L=10 padding
const pad = new Int32Array(2 * 10).fill(-1); pad.set([4, 3, 2], 0); pad.set([5, 4, 1], 10);
const ev = evaluate(ctx, pad, 10), A = ev.agg;
// user a: hits at ranks 1 and 3 -> recall 1, precision 2/10, ndcg = (1 + 1/2)/(1 + 1/log2 3), mrr 1, map (1/1 + 2/3)/2
// user b: hit at rank 2 -> recall 1, precision 1/10, ndcg = (1/log2 3)/1, mrr 1/2, map (1/2)/1
const d3 = 1 / Math.log2(3);
close(A['Recall@10'], 1, 1e-7, 'Recall');
close(A['Precision@10'], (0.2 + 0.1) / 2, 1e-7, 'Precision');
close(A['NDCG@10'], ((1 + 0.5) / (1 + d3) + d3) / 2, 1e-7, 'NDCG');
close(A['MRR@10'], 0.75, 1e-7, 'MRR');
close(A['MAP@10'], ((1 + 2 / 3) / 2 + 0.5) / 2, 1e-7, 'MAP');
close(A['HR@10'], 1, 1e-7, 'HR');
// ARP: a -> (pop4 0 + pop3 1 + pop2 1)/3 = 2/3 ; b -> (0 + 0 + 1)/3 = 1/3 ; mean 0.5
close(A['ARP@10'], 0.5, 1e-7, 'ARP');
// APLT: a -> {4,3} tail of 3 = 2/3 ; b -> {5,4} = 2/3 ; ACLT: 2 and 2
close(A['APLT@10'], 2 / 3, 1e-7, 'APLT'); close(A['ACLT@10'], 2, 1e-7, 'ACLT');
// Novelty: info = log2(3/k); k: item1 1, item2 1, item3 1, items 4,5 never trained -> 0 by convention
const l3 = Math.log2(3);
close(A['Novelty@10'], ((0 + l3 + l3) / 3 + (0 + 0 + l3) / 3) / 2, 1e-6, 'Novelty');
// Coverage: items {1,2,3,4,5} of 6 ; Gini over counts [0,1,1,1,2,1]
close(A['Coverage@10'], 5 / 6, 1e-12, 'Coverage');
{ const s = [0, 1, 1, 1, 1, 2], nn = 6; let num = 0; s.forEach((x, j) => { num += (2 * (j + 1) - nn - 1) * x; }); close(A['Gini@10'], num / (nn * 6), 1e-12, 'Gini'); }
// Personalization: one pair, common items {4} -> 1 - 1/10
close(A['Personalization@10'], 0.9, 1e-12, 'Personalization');
// PopRSP: head {0,1,2}, tail {3,4,5}; seen a {0,1}, b {0,2,3}. Recommended head 2 (a:2, b:1), tail 4;
// candidates head (a {2}) + (b {1}) = 2, tail (a {3,4,5}) + (b {4,5}) = 5 -> P = [1, 0.8], std/mean = 0.1/0.9
close(A['PopRSP@10'], 1 / 9, 1e-12, 'PopRSP');
// PopREO: relevant head {a:2} = 1, tail {a:4, b:4} = 2; found head 1, tail 2 -> P = [1, 1] -> 0
close(A['PopREO@10'], 0, 1e-12, 'PopREO');
// UGF: 3 users, ceil(5% of 3) = 1 advantaged = b (3 training items); |NDCG(b) - NDCG(a)|
close(A['UGF@10'], Math.abs(d3 - 1.5 / (1 + d3)), 1e-12, 'UGF');

// ---- topK masks seen items and breaks ties by lower id
{ const t = topK(Float64Array.from([5, 5, 9, 1, 5]), Int32Array.from([2]), 3); ok(Array.from(t.items).join() === '0,1,4', 'topK ties+mask'); }

// ---- submission checks (original ids)
{
  const good = 'user,item,rank\n' + ['a', 'b'].flatMap(u => ['2', '3', '4', '5'].filter(i => !(u === 'b' && ['2', '3'].includes(i))).map((i, k) => `${u},${i},${k + 1}`)).join('\n');
  const r1 = readSubmission(good, ctx);
  ok(r1.errors.some(e => e.includes('at least 10')), 'too-short lists rejected');
  const bad = 'user,item,rank\na,0,1\na,9,2\nb,3,1\n';
  const r2 = readSubmission(bad, ctx);
  ok(r2.errors.some(e => e.includes('already in the training data')), 'training item rejected');
  ok(r2.errors.some(e => e.includes('not in the training catalogue')), 'unknown item rejected');
}

// ---- statistics
{
  const a = [0.5, 0.6, 0.7, 0.8, 0.9], b = [0.4, 0.6, 0.5, 0.7, 0.6];
  const t = pairedT(a, b);                      // reference: scipy.stats.ttest_rel -> t 2.7456258919345764, p 0.05160595781117475
  close(t.t, 2.7456258919345764, 1e-9, 't'); close(t.p, 0.05160595781117475, 1e-9, 't p');
  const w = wilcoxon([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 13]);
  // d = 1..11 positive, -1 ; |d| ties at 1 -> ranks 1.5,1.5 ; W+ = 78 - 1.5 = 76.5, n = 12
  const mu = 39, sig = Math.sqrt(12 * 13 * 25 / 24 - (8 - 2) / 48);
  close(w.z, (76.5 - mu) / sig, 1e-9, 'wilcoxon z');
  close(w.p, 0.003251806125512235, 1e-6, 'wilcoxon p (scipy, correction=False, method=approx)');
  const h = holm([0.01, 0.04, 0.03]); close(h[0], 0.03, 1e-12, 'holm'); close(h[2], 0.06, 1e-12, 'holm'); close(h[1], 0.06, 1e-12, 'holm');
  const ci1 = bootstrapCI([1, 2, 3, 4, 5]), ci2 = bootstrapCI([1, 2, 3, 4, 5]); ok(ci1[0] === ci2[0] && ci1[0] < 3 && ci1[1] > 3, 'bootstrap reproducible');
}

// ---- preprocessing: dedupe keeps first, k-core, time cut, train-only ids
{
  const rows = [];
  for (let u = 1; u <= 3; u++) for (let i = 1; i <= 3; i++) rows.push(`${u}::${i}::5::${u * 10 + i}`);
  rows.push('1::1::4::99');                     // duplicate (1,1), later -> dropped
  rows.push('4::1::5::5');                      // user 4 has 1 interaction -> removed by 2-core
  const raw = parseInteractions(rows.join('\n'), FORMATS['ml-1m']);
  const p = preprocess(raw, { protocol: 'time', k: 2 });
  ok(p.stats.after_kcore === 9, 'dedupe + k-core');
  ok(p.userIds.join() === '1,2,3' && p.itemIds.join() === '1,2,3', 'ids sorted');
  const c = await checksum(p); ok(/^[0-9a-f]{64}$/.test(c), 'checksum');
  // protocol C: users consume items in these orders -> test = last, valid = the one before, train = the rest
  const seq = { 1: [1, 2, 3, 4], 2: [3, 4, 1, 2], 3: [2, 3, 4, 1] }, lr = [];
  for (const [u, its] of Object.entries(seq)) its.forEach((i, k) => lr.push(`${u}::${i}::5::${100 + k}`));
  const q = preprocess(parseInteractions(lr.join('\n'), FORMATS['ml-1m']), { protocol: 'loo', k: 2 });
  const pairs = sp => Array.from(sp.u, (u, j) => `${q.userIds[u]}:${q.itemIds[sp.i[j]]}`).sort().join();
  ok(pairs(q.test) === '1:4,2:2,3:1', 'protocol C: last interaction of each user is test');
  ok(pairs(q.valid) === '1:3,2:1,3:4' && q.train.u.length === 6, 'protocol C: the one before is valid, the rest train');
}

// ---- built-in algorithms run end to end on the toy data
for (const id of Object.keys(ALGOS)) {
  const r = run(ctx, { algo: id, params: id === 'ials' ? { factors: 2, iters: 2 } : id === 'ease' ? { lambda: 1 } : id === 'itemknn' ? { k: 3 } : {} }, 3);
  ok(r.lists.length === 6, `${id} runs`);
}
{ const r = run(ctx, { algo: 'mostpop', params: {} }, 3); ok(Array.from(r.lists.subarray(0, 3)).join() === '2,3,4', 'mostpop masks seen (user a saw 0,1)'); }

console.log(`lab_test: ${n} checks passed`);
