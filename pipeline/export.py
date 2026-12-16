"""Verify that the pipeline reproduces the group's seed-0 results, then export everything the web platform needs.

usage:  python pipeline/export.py [--handoff PATH] [--check] [--datasets ml1m douban]
  --check   only run the verification (nothing written except the DDC cache)

Writes docs/data/<ds>/:
  meta.json              steps, items (head flag, popularity, titles), sample users, per-backbone settings
  counts.u32             (n_steps+1) x n_items recent-window counts (row 0 = window before step 0, for trend arrows)
  I_<bb>.f32             item embeddings          (n_items x 64, float32, little endian)
  U_<bb>.f32 / Ud_<bb>.f32  sample users' backbone / DDC embeddings (150 x 64)
  static.json            standard test metrics (all test users): MF, DDC, rho grid of C-TRP and of the calibrated backbone
  parity.json            reference top-20 lists (float64) that docs/test.html checks the JS engine against
"""
import argparse, gzip, json, os, time
import numpy as np, pandas as pd
import common as C
from common import Data, Model, pools, calibrated, plain_topk, run_json, ddc_fit, prior_from_counts, OUT, REPO, K, BASES, STEP_NAME, STEP_DAYS

RHO_GRID = [round(float(x), 2) for x in np.arange(0, 1.0001, 0.05)]
CHECK_RHOS = {0.0: '0', 0.25: '0.25', 0.5: '0.5', 0.75: '0.75', 1.0: '1.0'}
CACHE = os.path.join(REPO, 'pipeline', 'cache')
KEEP = ['NDCG@20', 'Recall@20', 'TailRecall@20', 'HeadRatio@20', 'HeadRatio_truth', 'Coverage@20', 'AvgPop@20']
TOL, TOL_DDC = 1e-4, 0.002


def metrics(recs, d):
    m = C.metrics(recs, d.users, d.teg, d.pop, d.head, K)
    return {k: round(float(m[k]), 6) for k in KEEP}


def fit_ddc(d, m):
    """DDC on the refit backbone for the group's validated number of epochs (runs/<base>_ddc_full_s0); cached.
    Returns None when the group has no DDC run for this backbone (Douban LightGCN)."""
    ref = run_json(m.base + '_ddc_full_s0')
    if ref is None:
        return None
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f'{m.base}_ddc.npz')
    if os.path.exists(path):
        z = np.load(path); return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    ep = ref['test']['best_epoch']; t0 = time.perf_counter()
    out = ddc_fit(m.U, m.I, d.trva, d.tvg, d.nu, d.ni, 0, ep)
    out.update(secs=time.perf_counter() - t0, best_ep=ep, ref_ndcg=ref['test']['NDCG@20'])
    np.savez(path, **out)
    return out


def static_eval(d, m, D):
    users, mask, hu = d.users, d.mask, d.hu[d.users]
    res = {'MF': metrics(plain_topk(m.U, m.I, users, mask), d)}
    if D is not None:
        res['DDC'] = metrics(plain_topk(D['Ud'], m.I, users, mask), d)
    cand_t = pools(m.trp_fn(d.prior0), users, mask, d.head)
    cand_m = pools(lambda ub: m.U[ub] @ m.I.T, users, mask, d.head)
    res['C-TRP'] = {str(r): metrics(calibrated(cand_t, d.head, hu, r), d) for r in RHO_GRID}
    res['CalBackbone'] = {str(r): metrics(calibrated(cand_m, d.head, hu, r), d) for r in RHO_GRID}
    return res


def check(d, m, D, S):
    """Compare with the group's stored seed-0 results. Returns rows (name, ours, ref, ok)."""
    rows = []
    def add(name, ours, ref, tol=TOL):
        if ref is not None:
            rows.append((name, ours, ref, abs(ours - ref) <= tol))
    base = run_json(m.base); trpj = run_json(m.base + '_trp'); ctrpj = run_json(m.base + '_ctrp')
    add('MF NDCG@20', S['MF']['NDCG@20'], base['test']['NDCG@20'] if base else None)
    add('MF HeadRatio@20', S['MF']['HeadRatio@20'], base['test']['HeadRatio@20'] if base else None)
    add('TRP R-G NDCG@20', S['C-TRP']['0.0']['NDCG@20'], trpj['R-G']['NDCG@20'])
    if ctrpj:
        for r, key in CHECK_RHOS.items():
            ref = ctrpj.get(f'TRP R-G|rho={key}')
            if ref:
                for k in ['NDCG@20', 'TailRecall@20', 'HeadRatio@20']:
                    add(f'C-TRP rho={r} {k}', S['C-TRP'][str(r)][k], ref[k])
        ref = ctrpj.get('MF|rho=1.0')
        if ref:
            add('Calibrated backbone rho=1 NDCG@20', S['CalBackbone']['1.0']['NDCG@20'], ref['NDCG@20'])
    if D is not None:
        add(f'DDC NDCG@20 (retrained, tol {TOL_DDC})', S['DDC']['NDCG@20'], D['ref_ndcg'], tol=TOL_DDC)
    return rows


# ---------------------------------------------------------------- float64 reference engine (spec of docs/engine.js)
def ref_rank(s, banned, pool=None, n=K):
    ok = np.ones(len(s), bool); ok[list(banned)] = False
    if pool is not None:
        ok &= pool
    idx = np.where(ok)[0]
    o = np.lexsort((idx, -s[idx]))  # score desc, then item id asc
    return idx[o][:n]


def ref_lists(s, banned, head, hu, rhos):
    out = {'top': ref_rank(s, banned).tolist()}
    h = ref_rank(s, banned, head); t = ref_rank(s, banned, ~head)
    ids = np.concatenate([h, t]); cand = ids[np.lexsort((ids, -s[ids]))]
    for r in rhos:
        if r == 0:
            out[str(r)] = cand[:K].tolist(); continue
        nh = int(round((1 - r * (1 - hu)) * K))  # Python round = half to even; engine.js mirrors it
        hs = cand[head[cand]]; ts = cand[~head[cand]]
        nh = min(nh, len(hs)); nt = min(K - nh, len(ts)); nh = K - nt
        keep = set(hs[:nh].tolist()) | set(ts[:nt].tolist())
        out[str(r)] = [x for x in cand.tolist() if x in keep][:K]
    return out


def export(d, models, ddcs, statics, sample):
    od = os.path.join(OUT, d.ds); os.makedirs(od, exist_ok=True)
    Cn = d.step_counts(); assert Cn.max() < 2 ** 32
    Cn.astype('<u4').tofile(os.path.join(od, 'counts.u32'))
    sidx = np.array(sample)
    te = d.te.assign(step=d.te_step)
    hist = d.trva.sort_values('ts', kind='stable').groupby('user').item.apply(list)
    users = []
    for u in sample:
        t = te[te.user == u]
        users.append({'id': int(u), 'hu': float(d.hu[u]), 'hist': sorted(set(int(x) for x in hist[u])),
                      'recent': [int(x) for x in hist[u][-10:][::-1]],
                      'test': [[int(i), int(s)] for i, s in zip(t.item.values, t.step.values)]})
    titles = None
    if d.ds == 'ml1m':
        tt = pd.read_csv(os.path.join(C.ROOT, 'data', 'ml1m_item_titles.csv'))
        tl = dict(zip(tt.item.values, tt.title.values)); titles = [str(tl.get(i, f'Movie #{i}')) for i in range(d.ni)]
    steps = []
    for k, s in enumerate(d.starts):
        steps.append({'start': pd.to_datetime(s, unit='s').strftime('%Y-%m-%d'),
                      'end': pd.to_datetime(min(s + d.L - 1, int(d.te.ts.max())), unit='s').strftime('%Y-%m-%d'),
                      'n': int((d.te_step == k).sum()), 'users': int(d.te[d.te_step == k].user.nunique())})
    bbs = {}
    for bb, m in models.items():
        D = ddcs[bb]
        np.asarray(m.I, '<f4').tofile(os.path.join(od, f'I_{bb}.f32'))
        np.asarray(m.U[sidx], '<f4').tofile(os.path.join(od, f'U_{bb}.f32'))
        np.asarray((D['Ud'] if D is not None else m.U)[sidx], '<f4').tofile(os.path.join(od, f'Ud_{bb}.f32'))
        rj = run_json(m.base)
        bbs[bb] = {'run': m.base, 'lam': m.lam, 'sc': m.sc, 'lam_scale': m.lam_scale,
                   'ddc': None if D is None else {
                       'a_mean': float(D['a'].mean()), 'b_mean': float(D['b'].mean()), 'epop': D['epop'].tolist(),
                       'epochs': int(D['best_ep']), 'refit_seconds': round(float(D['secs']), 2), 'topk': C.DCFG['topk']},
                   'backbone_train_minutes': rj['test'].get('train_minutes') if rj else None}
    meta = {'dataset': d.ds, 'n_users': d.nu, 'n_items': d.ni, 'dim': int(models['mf'].I.shape[1]), 'K': K,
            'step_name': STEP_NAME[d.ds], 'step_days': STEP_DAYS[d.ds], 'steps': steps, 'window_M': d.M,
            'test_users': int(len(d.users)), 'test_interactions': int(len(d.te)),
            'head': d.head.astype(int).tolist(), 'pop': d.pop.astype(int).tolist(), 'titles': titles,
            'hu_global': d.hu_global, 'hu_k': 10, 'backbones': bbs, 'users': users,
            'note': 'seed 0; head = top 20% items by train+valid interactions; TRP variant R-G'}
    json.dump(meta, open(os.path.join(od, 'meta.json'), 'w'), separators=(',', ':'))
    json.dump(statics, open(os.path.join(od, 'static.json'), 'w'), separators=(',', ':'))
    par = {'cases': []}
    for bb, m in models.items():
        I64 = m.I.astype(np.float64); U64 = m.U.astype(np.float64)
        Ud64 = (ddcs[bb]['Ud'] if ddcs[bb] is not None else m.U).astype(np.float64)
        for t in sorted({0, d.n_steps // 2, d.n_steps - 1}):
            prior = prior_from_counts(Cn[t + 1])
            for j, u in enumerate(sample[:20]):
                seen = set(users[j]['hist']) | {i for i, s in users[j]['test'] if s < t}
                mf = U64[u] @ I64.T
                par['cases'].append({'bb': bb, 'step': t, 'user_index': j, 'MF': ref_rank(mf, seen).tolist(),
                                     'DDC': ref_rank(Ud64[u] @ I64.T, seen).tolist(),
                                     'TRP': ref_lists(mf + m.lam_scale * prior, seen, d.head, d.hu[u], [0, 0.25, 0.5, 1.0])})
    json.dump(par, open(os.path.join(od, 'parity.json'), 'w'), separators=(',', ':'))
    print(f'  wrote {od}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--handoff', default=None); ap.add_argument('--check', action='store_true')
    ap.add_argument('--datasets', nargs='*', default=['ml1m', 'douban'])
    a = ap.parse_args(); C.setup(a.handoff)
    all_ok = True
    for ds in a.datasets:
        t0 = time.time(); d = Data(ds)
        print(f'== {ds}: {d.nu} users, {d.ni} items, {len(d.users)} test users, {d.n_steps} {STEP_NAME[ds]}s, M={d.M}', flush=True)
        models, ddcs, statics = {}, {}, {}
        for bb in BASES:
            m = Model(d, bb); D = fit_ddc(d, m); S = static_eval(d, m, D)
            models[bb], ddcs[bb], statics[bb] = m, D, S
            msg = 'no DDC run for this backbone' if D is None else f'DDC {int(D["best_ep"])} epochs, refit {float(D["secs"]):.1f}s'
            print(f'  [{bb}] lam {m.lam} sc {m.sc:.5f}  {msg}', flush=True)
            for name, ours, ref, ok in check(d, m, D, S):
                all_ok &= ok
                print(f'    {"PASS" if ok else "FAIL"}  {name:42s} ours {ours:.6f}  ref {ref:.6f}  diff {ours - ref:+.2e}', flush=True)
        if not a.check:
            with gzip.open(os.path.join(REPO, 'demo', 'data', f'{ds}.json.gz'), 'rt') as f:
                sample = [u['id'] for u in json.load(f)['users']]
            export(d, models, ddcs, statics, sample)
        print(f'  {ds} done in {time.time() - t0:.0f}s', flush=True)
    print('ALL CHECKS PASS' if all_ok else 'SOME CHECKS FAILED')


if __name__ == '__main__':
    main()
