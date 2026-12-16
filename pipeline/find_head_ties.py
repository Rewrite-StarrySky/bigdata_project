"""Which of the items tied at the head/tail popularity boundary were 'head' in the group's runs?

trp.heads() uses np.argsort(-pop) (not a stable sort): the order of items with equal popularity depends on the NumPy
version and CPU, so the 20% cut can fall differently among tied items. This script tries every possible choice of tied
items and keeps the one that reproduces the group's stored seed-0 metrics (MF backbone: HeadRatio/TailRecall of MF
and of C-TRP at every stored rho). The result goes into common.HEAD_TIES.
usage:  python pipeline/find_head_ties.py
"""
import itertools, sys
import numpy as np
import common as C
from common import Data, Model, pools, calibrated, plain_topk, run_json, K


def main():
    C.setup()
    for ds in ['ml1m', 'douban']:
        C.HEAD_TIES.pop(ds, None)
        d = Data(ds); m = Model(d, 'mf')
        nh = int(np.ceil(0.2 * d.ni)); cut = np.sort(d.pop)[::-1][nh - 1]
        above = np.where(d.pop > cut)[0]; tied = np.where(d.pop == cut)[0]; need = nh - len(above)
        base, ctrp = run_json(m.base)['test'], run_json(m.base + '_ctrp')
        mf_lists = plain_topk(m.U, m.I, d.users, d.mask)
        fn = m.trp_fn(d.prior0)
        rows = []
        for combo in itertools.combinations(tied.tolist(), need):
            head = np.zeros(d.ni, bool); head[above] = True; head[list(combo)] = True
            hu = C.head_share(d.trva, head, d.nu)[d.users]
            err = abs(C.metrics(mf_lists, d.users, d.teg, d.pop, head)['HeadRatio@20'] - base['HeadRatio@20'])
            cand = pools(fn, d.users, d.mask, head)
            for r, key in [(0.25, '0.25'), (0.5, '0.5'), (0.75, '0.75'), (1.0, '1.0')]:
                mm = C.metrics(calibrated(cand, head, hu, r), d.users, d.teg, d.pop, head)
                ref = ctrp[f'TRP R-G|rho={key}']
                err += abs(mm['HeadRatio@20'] - ref['HeadRatio@20']) + abs(mm['TailRecall@20'] - ref['TailRecall@20'])
            rows.append((err, combo))
        rows.sort()
        print(f'{ds}: {len(tied)} items tied at popularity {int(cut)}, {need} of them are head')
        for err, combo in rows[:5]:
            print(f'   total abs error {err:.2e}  head among tied = {sorted(combo)}')


if __name__ == '__main__':
    main()
