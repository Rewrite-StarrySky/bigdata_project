"""Replay the whole test period step by step (ML-1M: 30-day months, Douban: weeks) for every test user.

At the start of step t, each engine recommends a top-20 to every user who is active in step t, excluding what that
user consumed before t (train+valid and earlier test steps). A hit = a recommended item the user consumes in step t.
  MF, DDC      embeddings trained once before the test period, never updated
  TRP-frozen   TRP with the prior fixed at the start of the test period (ablation: no refresh)
  TRP, C-TRP   ours: the prior is recounted from the M most recent interactions before t (no retraining)

usage:  python pipeline/replay.py [--handoff PATH] [--datasets ml1m douban]
writes docs/data/<ds>/replay.json and prints a cumulative summary.
"""
import argparse, json, os, time
import numpy as np
import common as C
from common import setup, Data, Model, pools, calibrated, topk, plain_topk, prior_from_counts, OUT, K, BASES, STEP_NAME
from export import fit_ddc

RHOS = [0.25, 0.5, 0.75, 1.0]
ENGINES = ['MF', 'DDC', 'TRP-frozen', 'TRP'] + [f'C-TRP {r}' for r in RHOS]


def replay(d, m, D, sample):
    te = d.te.assign(step=d.te_step)
    by_step = [te[te.step == t].groupby('user').item.apply(list).to_dict() for t in range(d.n_steps)]
    consumed = {u: [] for u in d.users}
    fn0 = m.trp_fn(d.prior0)
    engines = [e for e in ENGINES if not (e == 'DDC' and D is None)]
    sidx = {u: j for j, u in enumerate(sample)}
    out = {e: {'hits': [], 'tail_hits': [], 'head_share': [], 'users_hit': []} for e in engines}
    out['_sample_hits'] = {e: [0] * len(sample) for e in engines}
    active_n, truth_n, upd_ms = [], [], []
    for t in range(d.n_steps):
        truth = by_step[t]; active = np.array(sorted(truth))
        mask = {u: np.concatenate([d.mask[u], np.array(consumed[u], dtype=np.int64)]) for u in active}
        t1 = time.perf_counter()
        c = d.counts0 if t == 0 else d.window_counts(d.starts[t])
        prior = prior_from_counts(c)
        upd_ms.append((time.perf_counter() - t1) * 1000)
        recs = {'MF': plain_topk(m.U, m.I, active, mask), 'TRP-frozen': topk(fn0, active, mask)[0]}
        if D is not None:
            recs['DDC'] = plain_topk(D['Ud'], m.I, active, mask)
        cand = pools(m.trp_fn(prior), active, mask, d.head); hu = d.hu[active]
        recs['TRP'] = cand[:, :K]
        for r in RHOS:
            recs[f'C-TRP {r}'] = calibrated(cand, d.head, hu, r)
        for e, R in recs.items():
            hits = tail = uh = 0
            for row, u in zip(R, active):
                s = set(truth[u]); h = [x for x in row if x in s]
                hits += len(h); tail += sum(not d.head[x] for x in h); uh += bool(h)
                if u in sidx:
                    out['_sample_hits'][e][sidx[u]] += len(h)
            out[e]['hits'].append(hits); out[e]['tail_hits'].append(tail)
            out[e]['head_share'].append(round(float(d.head[R].mean()), 4)); out[e]['users_hit'].append(uh)
        active_n.append(int(len(active))); truth_n.append(int(sum(len(v) for v in truth.values())))
        for u, items in truth.items():
            consumed[u].extend(items)
    out['_active'] = active_n; out['_truth_items'] = truth_n
    out['_prior_update_ms'] = [round(x, 3) for x in upd_ms]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--handoff', default=None); ap.add_argument('--datasets', nargs='*', default=['ml1m', 'douban'])
    a = ap.parse_args(); setup(a.handoff)
    for ds in a.datasets:
        t0 = time.time(); d = Data(ds)
        meta = json.load(open(os.path.join(OUT, ds, 'meta.json')))
        sample = [u['id'] for u in meta['users']]
        res = {'dataset': ds, 'step_name': STEP_NAME[ds], 'n_steps': d.n_steps, 'engines': ENGINES, 'backbones': {}}
        for bb in BASES:
            m = Model(d, bb); D = fit_ddc(d, m)
            r = replay(d, m, D, sample); res['backbones'][bb] = r
            tot = sum(r['_truth_items'])
            print(f'== {ds} [{bb}] {d.n_steps} {STEP_NAME[ds]}s, {sum(r["_active"])} user-steps, {tot} test items')
            print(f'   {"engine":12s} {"hits":>7s} {"hit rate":>9s} {"tail hits":>10s} {"head share":>11s}   cumulative hits at 25% / 50% / 75% / 100% of steps')
            for e in [e for e in ENGINES if e in r]:
                c = np.cumsum(r[e]['hits']); q = [c[max(0, int(np.ceil(f * d.n_steps)) - 1)] for f in (.25, .5, .75, 1)]
                hs = np.average(r[e]['head_share'], weights=r['_active'])
                print(f'   {e:12s} {c[-1]:7d} {c[-1] / tot:9.4f} {sum(r[e]["tail_hits"]):10d} {hs:11.2f}   {q}')
        json.dump(res, open(os.path.join(OUT, ds, 'replay.json'), 'w'), separators=(',', ':'))
        print(f'  {ds} done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
