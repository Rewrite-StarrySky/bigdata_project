"""Export everything the Streamlit demo needs (seed 0, MF backbone) into small JSON files, so the demo runs
on any laptop without torch or training. usage: python demo/build_data.py"""
import gzip, json, os, sys
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src'))
import rec, ddc, trp, tddc, eval2, prep, ctrp

K, N_USERS, RHOS = 20, 150, [0.25, 0.5, 1.0]


def titles(name, ni):
    if name != 'ml1m':
        return [f'Movie #{i}' for i in range(ni)]
    d = prep.load(name).sort_values('ts').drop_duplicates(['user', 'item'], keep='first'); d = prep.kcore(d, 10)
    t1 = d.ts.quantile(0.8); its = sorted(set(d[d.ts <= t1].item))
    mv = pd.read_csv(os.path.join(ROOT, 'data', 'raw', 'ml1m_movies.csv'), sep='\t', index_col=0, encoding='latin-1').set_index('movie_id')['title']
    return [str(mv.get(m, f'Movie {m}')) for m in its]


def build(name):
    s = 0; base = f'{name}_mf_s{s}_lr0.001_reg0.01'
    tr, va, te, nu, ni = rec.load(name)
    trg, vag, teg = rec.groups(tr), rec.groups(va), rec.groups(te)
    trva = pd.concat([tr, va]); tvg = rec.groups(trva)
    pop = np.bincount(trva.item.values, minlength=ni).astype(float); head = trp.heads(pop, ni)
    mask = {u: np.concatenate([trg.get(u, []), vag.get(u, [])]).astype(np.int64) for u in teg}
    U, I = ddc.base_emb(name, base, 'refit')
    # DDC: refit on train+valid for its validated number of epochs (same as the reported result)
    ep = json.load(open(os.path.join(ROOT, 'runs', base + f'_ddc_full_s{s}', 'result.json')))['test']['best_epoch']
    m, _, _ = ddc.fit(U, I, trva, tvg, nu, ni, 'full', s, epochs=ep); Ud, Id = (x.detach() for x in m.all())
    lam = json.load(open(os.path.join(ROOT, 'runs', base + '_trp', 'result.json')))
    sc = float((U @ I.T).std()); pri, _ = trp.window_stats(trva, nu, ni)
    Ut, It = trp.Scorer(U, I, pri['R'], lam['R-G']['lam'] * sc * np.ones(nu)).all()
    hu = ctrp.head_share(trva, head, nu)
    # demo users: test users with >= 5 test items, fixed sample
    cand_users = np.array(sorted(u for u in teg if len(teg[u]) >= 5))
    users = np.sort(np.random.default_rng(0).choice(cand_users, min(N_USERS, len(cand_users)), replace=False))
    lists = {}
    for nm, (A, B) in {'MF': (U, I), 'DDC': (Ud, Id), 'TRP': (Ut, It)}.items():
        r, _ = eval2.topk(lambda ub: A[ub] @ B.T, users, mask, K); lists[nm] = r
    hpen = torch.as_tensor(np.where(head, 0., -1e9), dtype=torch.float32); tpen = -1e9 - hpen
    hid, hsc = eval2.topk(lambda ub: Ut[ub] @ It.T + hpen, users, mask, K)
    tid, tsc = eval2.topk(lambda ub: Ut[ub] @ It.T + tpen, users, mask, K)
    ids = np.concatenate([hid, tid], 1); cand = np.take_along_axis(ids, np.argsort(-np.concatenate([hsc, tsc], 1), 1), 1)
    for rho in RHOS:
        lists[f'C-TRP|{rho}'] = eval2.calibrate(cand, head, 1 - rho * (1 - hu[users]), K)
    # popularity over time (10 equal-size windows of train+valid, plus the test period)
    w = tddc.windows_of(trva, 10)
    C = np.stack([np.bincount(trva.item.values[w == t], minlength=ni) for t in range(10)]
                 + [np.bincount(te.item.values, minlength=ni)], 1).astype(float)
    share = C / C.sum(0, keepdims=True) * 1000  # per-mille of all interactions in that period
    ts = trva.ts.values; edges = [pd.to_datetime(int(ts[w == t].min()), unit='s').strftime('%Y-%m') for t in range(10)]
    edges.append(pd.to_datetime(int(te.ts.min()), unit='s').strftime('%Y-%m') + ' (test)')
    used = set(np.concatenate([v.ravel() for v in lists.values()]).tolist())
    for u in users:
        used |= set(teg[u].tolist()); used |= set(tvg[u][-10:].tolist()) if u in tvg else set()
    top_by_window = [np.argsort(-C[:, t])[:10].tolist() for t in range(11)]
    for t in top_by_window:
        used |= set(t)
    tl = titles(name, ni)
    items = {int(i): {'t': tl[i], 'h': bool(head[i]), 'pop': int(pop[i]), 'tr': [round(float(x), 3) for x in share[i]]} for i in sorted(used)}
    hist = trva.sort_values('ts').groupby('user').item.apply(list)
    out = {'dataset': name, 'periods': edges, 'items': items, 'top_by_window': top_by_window,
           'head_truth': float(np.mean([head[teg[u]].mean() for u in teg])),
           'users': [{'id': int(u), 'hu': round(float(hu[u]), 3), 'n_hist': int(len(hist[u])),
                      'recent': [int(x) for x in hist[u][-10:][::-1]], 'truth': [int(x) for x in teg[u]],
                      'lists': {k: [int(x) for x in v[j]] for k, v in lists.items()}} for j, u in enumerate(users)]}
    h1 = pd.read_csv(os.path.join(ROOT, 'results', f'h1_{base}.csv'))
    out['h1'] = h1[['window', 'start', 'cos_to_global', 'spearman_proj_vs_windowpop', 'head20_jaccard_vs_T1']].to_dict('list')
    os.makedirs(os.path.join(HERE, 'data'), exist_ok=True)
    with gzip.open(os.path.join(HERE, 'data', f'{name}.json.gz'), 'wt') as f:
        json.dump(out, f)
    print(name, 'users', len(users), 'items', len(items))


if __name__ == '__main__':
    torch.set_num_threads(2)
    for n in sys.argv[1:] or ['ml1m', 'douban']:
        build(n)
