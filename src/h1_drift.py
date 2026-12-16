"""H1: does the popularity direction e_pop drift over time?

Uses the item embeddings of a model trained on the training period (fixed space) and recomputes
e_pop from the popularity observed in each time window (DDC Eq. 4: head 5% centroid - tail 5% centroid).

usage: python src/h1_drift.py <dataset> <run_name> [n_windows]
"""
import json, os, sys
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RHO = 0.05


def e_pop(I, pop, eligible):
    idx = np.where(eligible)[0]
    order = idx[np.argsort(-pop[idx], kind='stable')]
    n = max(1, int(round(RHO * len(order))))
    v = I[order[:n]].mean(0) - I[order[-n:]].mean(0)
    return v / np.linalg.norm(v)


def main(name, run, nw=10):
    p = os.path.join(ROOT, 'data', 'proc', name)
    tr, va, te = (pd.read_csv(os.path.join(p, f + '.csv')) for f in ['train', 'valid', 'test'])
    I = torch.load(os.path.join(ROOT, 'runs', run, 'emb.pt'))['I'].detach().numpy()
    ni = I.shape[0]
    first = tr.groupby('item').ts.min().reindex(range(ni)).values  # first appearance of each item
    pop_all = np.bincount(tr.item, minlength=ni).astype(float)
    g = e_pop(I, pop_all, np.ones(ni, bool))
    proj = I @ g
    # equal-count windows over the training period, then the validation and test periods
    edges = np.quantile(tr.ts, np.linspace(0, 1, nw + 1))
    wins = [(f'T{k + 1}', tr[(tr.ts >= edges[k]) & ((tr.ts < edges[k + 1]) if k < nw - 1 else (tr.ts <= edges[k + 1]))])
            for k in range(nw)] + [('valid', va), ('test', te)]
    rows, prev, heads = [], None, []
    for lab, w in wins:
        pw = np.bincount(w.item, minlength=ni).astype(float)
        elig = first <= w.ts.max()  # item already exists by the end of the window
        e = e_pop(I, pw, elig)
        h = set(np.argsort(-pw)[:int(np.ceil(0.2 * ni))])
        rows.append(dict(window=lab, start=str(pd.to_datetime(w.ts.min(), unit='s').date()),
                         end=str(pd.to_datetime(w.ts.max(), unit='s').date()), interactions=len(w),
                         cos_to_global=float(e @ g),
                         cos_to_prev=None if prev is None else float(e @ prev),
                         spearman_proj_vs_windowpop=float(spearmanr(proj[elig], pw[elig]).correlation),
                         spearman_windowpop_vs_trainpop=float(spearmanr(pw[elig], pop_all[elig]).correlation),
                         head20_jaccard_vs_T1=None if not heads else len(h & heads[0]) / len(h | heads[0])))
        prev = e; heads.append(h)
    out = os.path.join(ROOT, 'results'); os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, f'h1_{run}.csv'), index=False)
    print(df.to_string(index=False, float_format=lambda x: f'{x:.3f}'))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10)
