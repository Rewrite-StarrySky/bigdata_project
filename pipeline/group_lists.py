"""Write the course project's recommendation lists as RecLab submission files, plus the Python metric values.

These are the engine gate's input: lab_build.mjs --check evaluates the same files with the JS engine and must
reproduce the numbers below (which pipeline/export.py --check already tied to runs/*/result.json).

usage: python pipeline/group_lists.py [--handoff PATH]
writes pipeline/cache/group_lists/<ds>_<bb>_<method>.csv and expected.json   (cache/ is not committed)
"""
import argparse, json, os
import numpy as np
import common as C
from common import Data, Model, pools, calibrated, BASES
from export import fit_ddc, metrics

OUT = os.path.join(C.REPO, 'pipeline', 'cache', 'group_lists')
L = 50


def write(path, users, lists):
    with open(path, 'w', newline='') as f:
        f.write('user,item,rank\n')
        for u, row in zip(users, lists):
            for k, it in enumerate(row):
                f.write(f'{u},{it},{k + 1}\n')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--handoff', default=None); a = ap.parse_args()
    C.setup(a.handoff); os.makedirs(OUT, exist_ok=True)
    expected = {}
    for ds in ['ml1m', 'douban']:
        d = Data(ds); users, mask, hu = d.users, d.mask, d.hu[d.users]
        for bb in BASES:
            m = Model(d, bb); D = fit_ddc(d, m)
            runs = {'mf': C.topk(lambda ub: m.U[ub] @ m.I.T, users, mask, L)[0],
                    'trp': C.topk(m.trp_fn(d.prior0), users, mask, L)[0]}
            if D is not None:
                runs['ddc'] = C.topk(lambda ub: D['Ud'][ub] @ m.I.T, users, mask, L)[0]
            cand = pools(m.trp_fn(d.prior0), users, mask, d.head)
            for r in [0.25, 0.5, 1.0]:
                runs[f'ctrp{r}'] = calibrated(cand, d.head, hu, r)
            for name, lists in runs.items():
                key = f'{ds}_{bb}_{name}'
                write(os.path.join(OUT, key + '.csv'), users, lists)
                expected[key] = metrics(lists[:, :C.K], d)
                print(key, expected[key]['NDCG@20'], flush=True)
    json.dump(expected, open(os.path.join(OUT, 'expected.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
