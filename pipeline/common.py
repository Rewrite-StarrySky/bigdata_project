"""Shared code for the offline pipeline: a numpy port of the parts of src/ that the platform needs.

Why a port: the machine this was built on enforces Windows Smart App Control, which blocks PyTorch's unsigned DLLs, so
src/*.py (which import torch) cannot run here. Every function below is a line-by-line port of the src/ function named
in its docstring, and pipeline/export.py --check compares the results with the group's stored seed-0 runs
(runs/*/result.json) before anything is exported.
"""
import collections, json, os, pickle, zipfile
import numpy as np, pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_HANDOFF = os.environ.get('HANDOFF', os.path.join(os.path.dirname(REPO), 'demo_handoff', 'demo_handoff'))
OUT = os.path.join(REPO, 'docs', 'data')
K = 20
W = 10                                          # src/trp.py W
BASES = {'mf': '{ds}_mf_s0_lr0.001_reg0.01', 'lightgcn': '{ds}_lightgcn_s0_lr0.005_reg0.0001'}
STEP_DAYS = {'ml1m': 30, 'douban': 7}          # test-period step: ML-1M is sparse after the first months
STEP_NAME = {'ml1m': 'month', 'douban': 'week'}
ROOT = None


def setup(handoff=None):
    global ROOT
    ROOT = os.path.abspath(handoff or DEFAULT_HANDOFF)
    return ROOT


def run_json(name):
    p = os.path.join(ROOT, 'runs', name, 'result.json')
    return json.load(open(p)) if os.path.exists(p) else None


# ---------------------------------------------------------------- torch-free .pt reader
_DT = {'FloatStorage': np.float32, 'DoubleStorage': np.float64, 'HalfStorage': np.float16, 'LongStorage': np.int64,
       'IntStorage': np.int32, 'BoolStorage': np.bool_, 'ByteStorage': np.uint8}


def _rebuild(storage, offset, size, stride, *args):
    a = np.lib.stride_tricks.as_strided(storage[offset:], shape=tuple(size),
                                        strides=tuple(s * storage.itemsize for s in stride))
    return np.array(a)


def load_pt(path):
    """Reads a torch.save() zip (dict / state_dict of tensors) into numpy arrays."""
    zf = zipfile.ZipFile(path); pkl = [n for n in zf.namelist() if n.endswith('/data.pkl')][0]; prefix = pkl[:-len('data.pkl')]

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == 'torch._utils' and name in ('_rebuild_tensor_v2', '_rebuild_tensor'):
                return _rebuild
            if mod == 'torch._utils' and name == '_rebuild_parameter':
                return lambda data, *a: data
            if mod == 'torch' and name.endswith('Storage'):
                return name
            if mod == 'collections' and name == 'OrderedDict':
                return collections.OrderedDict
            return super().find_class(mod, name)

        def persistent_load(self, pid):
            typ, key = pid[1], pid[2]
            return np.frombuffer(zf.read(f'{prefix}data/{key}'), dtype=_DT[typ if isinstance(typ, str) else typ.__name__])

    return U(zf.open(pkl)).load()


def base_emb(ds, run):
    """src/ddc.py base_emb(..., 'refit'): emb.pt = backbone retrained on train+valid (MF or propagated LightGCN)."""
    e = load_pt(os.path.join(ROOT, 'runs', run, 'emb.pt'))
    return e['U'].astype(np.float32), e['I'].astype(np.float32)


# ---------------------------------------------------------------- ports of src/ helpers
def load(name):
    """src/rec.py load (data/<name>/ in the handoff folder)."""
    p = os.path.join(ROOT, 'data', name)
    tr, va, te = (pd.read_csv(os.path.join(p, f + '.csv')) for f in ['train', 'valid', 'test'])
    st = json.load(open(os.path.join(p, 'stats.json')))
    return tr, va, te, st['users'], st['items']


def groups(df):
    """src/rec.py groups"""
    return {u: g.item.values for u, g in df.groupby('user')}


def windows_of(data, w):
    """src/tddc.py windows_of"""
    edges = np.quantile(data.ts.values, np.linspace(0, 1, w + 1))
    return np.clip(np.searchsorted(edges, data.ts.values, side='right') - 1, 0, w - 1)


# Items tied at the head/tail popularity boundary that were 'head' in the group's runs. src/trp.py heads() uses the
# unstable np.argsort(-pop), so the tie order depends on the NumPy build; pipeline/find_head_ties.py recovers it from
# the stored seed-0 metrics (both give total abs error 0 against runs/*_ctrp and the MF HeadRatio).
HEAD_TIES = {'ml1m': [1674, 2235, 3079], 'douban': [1097, 4358]}


def heads(pop, ni, ds=None):
    """src/trp.py heads (top 20% by popularity), with the group's tie order at the boundary when known."""
    nh = int(np.ceil(0.2 * ni))
    h = np.zeros(ni, bool)
    if ds in HEAD_TIES:
        cut = np.sort(pop)[::-1][nh - 1]
        h[pop > cut] = True; h[HEAD_TIES[ds]] = True
        assert h.sum() == nh, 'HEAD_TIES does not match the popularity counts'
        return h
    h[np.argsort(-pop)[:nh]] = True
    return h


def head_share(data, head, nu, k=10):
    """src/ctrp.py head_share"""
    h = np.bincount(data.user.values, weights=head[data.item.values].astype(float), minlength=nu)
    n = np.bincount(data.user.values, minlength=nu); g = h.sum() / n.sum()
    return (h + k * g) / (n + k)


def prior_from_counts(c):
    """src/trp.py window_stats, prior 'R': log1p(count in the most recent window) / std"""
    v = np.log1p(c.astype(float))
    return v / v.std()


def topk(score_fn, users, mask, n=K):
    """src/eval2.py topk (masked items get -1e9; returns ids and scores, best first)."""
    ids = np.zeros((len(users), n), dtype=np.int64); scs = np.zeros((len(users), n), dtype=np.float32)
    for s in range(0, len(users), 2048):
        ub = users[s:s + 2048]; sc = np.array(score_fn(ub), dtype=np.float32)
        for j, u in enumerate(ub):
            m = mask.get(u)
            if m is not None and len(m):
                sc[j, m] = -1e9
        part = np.argpartition(-sc, n - 1, axis=1)[:, :n]
        ps = np.take_along_axis(sc, part, 1); o = np.argsort(-ps, axis=1, kind='stable')
        ids[s:s + len(ub)] = np.take_along_axis(part, o, 1); scs[s:s + len(ub)] = np.take_along_axis(ps, o, 1)
    return ids, scs


def calibrate(cand, head, target, k=K):
    """src/eval2.py calibrate (hard head quota, Python round = half to even)"""
    out = np.zeros((len(cand), k), dtype=np.int64)
    for r, row in enumerate(cand):
        nh = int(round(target[r] * k))
        h = row[head[row]]; t = row[~head[row]]
        nh = min(nh, len(h)); nt = min(k - nh, len(t)); nh = k - nt
        keep = set(h[:nh].tolist()) | set(t[:nt].tolist())
        out[r] = [x for x in row if x in keep][:k]
    return out


def metrics(rec, users, truth, pop, head, k=K):
    """src/eval2.py metrics"""
    disc = 1 / np.log2(np.arange(2, k + 2))
    R, N, TR, gt_head = [], [], [], []
    for row, u in zip(rec, users):
        t = set(truth[u].tolist()); hit = np.array([x in t for x in row])
        R.append(hit.sum() / len(t)); N.append((hit * disc).sum() / disc[:min(len(t), k)].sum())
        tail_t = {x for x in t if not head[x]}
        if tail_t:
            TR.append(sum(x in tail_t for x in row) / len(tail_t))
        gt_head.append(head[list(t)].mean())
    return {f'Recall@{k}': float(np.mean(R)), f'NDCG@{k}': float(np.mean(N)), f'TailRecall@{k}': float(np.mean(TR)),
            f'AvgPop@{k}': float(pop[rec].mean()), f'HeadRatio@{k}': float(head[rec].mean()),
            'HeadRatio_truth': float(np.mean(gt_head)), f'Coverage@{k}': float(len(np.unique(rec)) / len(pop))}


def score_std(U, I):
    """float((U @ I.T).std()) in torch: unbiased (n-1). Chunked two-pass in float64 to keep memory low."""
    n = U.shape[0] * I.shape[0]; s = 0.0
    for a in range(0, U.shape[0], 2048):
        s += float((U[a:a + 2048] @ I.T).astype(np.float64).sum())
    mean = s / n; ss = 0.0
    for a in range(0, U.shape[0], 2048):
        ss += float(((U[a:a + 2048] @ I.T).astype(np.float64) - mean).__pow__(2).sum())
    return (ss / (n - 1)) ** 0.5


# ---------------------------------------------------------------- dataset / model
class Data:
    """One dataset with the chronological split, as every script in src/ loads it."""
    def __init__(self, ds):
        tr, va, te, nu, ni = load(ds)
        self.ds, self.tr, self.va, self.te, self.nu, self.ni = ds, tr, va, te, nu, ni
        self.trva = pd.concat([tr, va])
        self.trg, self.vag, self.teg = groups(tr), groups(va), groups(te)
        self.tvg = groups(self.trva)
        self.pop = np.bincount(self.trva.item.values, minlength=ni).astype(float)
        self.head = heads(self.pop, ni, ds)
        self.mask = {u: np.concatenate([self.trg.get(u, []), self.vag.get(u, [])]).astype(np.int64) for u in self.teg}
        self.users = np.array(sorted(self.teg))
        self.hu = head_share(self.trva, self.head, nu)
        h = np.bincount(self.trva.user.values, weights=self.head[self.trva.item.values].astype(float), minlength=nu)
        n = np.bincount(self.trva.user.values, minlength=nu)
        self.hu_global = float(h.sum() / n.sum())        # g in ctrp.head_share (for cold-start users)
        w = windows_of(self.trva, W)
        self.win_last = w == W - 1
        self.M = int(self.win_last.sum())                # size of the most recent window (interactions)
        self.counts0 = np.bincount(self.trva.item.values[self.win_last], minlength=ni)
        self.prior0 = prior_from_counts(self.counts0)    # TRP R prior at the start of the test period
        self.L = STEP_DAYS[ds] * 86400
        self.t0 = int(te.ts.min())
        self.te_step = ((te.ts.values - self.t0) // self.L).astype(int)
        self.n_steps = int(self.te_step.max()) + 1
        self.starts = [self.t0 + k * self.L for k in range(self.n_steps)]
        allx = pd.concat([self.trva, te]).sort_values('ts', kind='stable')
        self._all_ts, self._all_it = allx.ts.values, allx.item.values

    def window_counts(self, start):
        """Item counts over the M most recent interactions before `start` (all users; nothing at or after `start`)."""
        idx = np.searchsorted(self._all_ts, start, 'left')
        return np.bincount(self._all_it[max(0, idx - self.M):idx], minlength=self.ni)

    def step_counts(self):
        """Window counts for step -1 (for trend arrows at step 0) and steps 0..n-1. Step 0 is the exact TRP window."""
        C = [self.window_counts(self.starts[0] - self.L)]
        for t, s in enumerate(self.starts):
            C.append(self.counts0.copy() if t == 0 else self.window_counts(s))
        return np.stack(C).astype(np.int64)


class Model:
    """A backbone (MF or LightGCN, refit on train+valid) with the TRP R-G settings from runs/<base>_trp."""
    def __init__(self, d, bb):
        self.bb, self.base = bb, BASES[bb].format(ds=d.ds)
        self.U, self.I = base_emb(d.ds, self.base)
        self.sc = score_std(self.U, self.I)
        self.lam = float(run_json(self.base + '_trp')['R-G']['lam'])
        self.lam_scale = self.lam * self.sc              # TRP adds lam*sc*prior_i to every score (lambda_u global)

    def trp_fn(self, prior):
        """src/trp.py Scorer: [U, w] . [I, prior] = U.I + w*prior, in float32."""
        p = (np.float32(self.lam_scale) * prior.astype(np.float32)).astype(np.float32)
        return lambda ub: self.U[ub] @ self.I.T + p


def plain_topk(U, I, users, mask):
    return topk(lambda ub: U[ub] @ I.T, users, mask)[0]


def pools(fn, users, mask, head):
    """C-TRP candidates as in src/ctrp.py run: top-K head-only and top-K tail-only, merged by score."""
    hpen = np.where(head, 0., -1e9).astype(np.float32)
    hid, hsc = topk(lambda ub: fn(ub) + hpen, users, mask)
    tpen = (-1e9 - hpen).astype(np.float32)
    tid, tsc = topk(lambda ub: fn(ub) + tpen, users, mask)
    ids = np.concatenate([hid, tid], 1); scs = np.concatenate([hsc, tsc], 1)
    return np.take_along_axis(ids, np.argsort(-scs, 1, kind='stable'), 1)


def calibrated(cand, head, hu_users, rho):
    if rho == 0:
        return cand[:, :K]
    return calibrate(cand, head, 1 - rho * (1 - hu_users), K)


# ---------------------------------------------------------------- DDC (port of src/ddc.py, numpy autograd by hand)
DCFG = dict(lr=1e-3, reg=1e-4, batch=8192, topk=0.3, rho=0.05)   # src/ddc.py DCFG (centroid e_pop, rule b_a)


def _normalize(v, axis=-1):
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, 1e-12)


def ddc_epop(I, pop, rho):
    o = np.argsort(-pop, kind='stable'); n = max(1, int(round(rho * len(o))))
    return _normalize(I[o[:n]].mean(0) - I[o[-n:]].mean(0))


def ddc_epref(U, I, grp, nu, topk_):
    out = np.zeros_like(U); In = _normalize(I)
    for u, items in grp.items():
        it = np.asarray(items); sc = I[it] @ U[u]
        sel = it[np.argsort(-sc, kind='stable')[:max(1, int(len(it) * topk_))]]
        out[u] = _normalize(In[sel].mean(0))
    return out


def ddc_fit(U, I, data, grp, nu, ni, seed, epochs):
    """src/ddc.py fit (variant 'full', rule 'b_a', no validation). Gradients written out by hand; Adam as in torch.
    Differences: a, b are initialised with numpy's RNG (torch's uniform_ stream cannot be reproduced without torch);
    the negative-sampling stream (np.random) is identical to the original."""
    np.random.seed(seed)
    pop = np.bincount(data.item.values, minlength=ni).astype(float)
    ep = ddc_epop(I.astype(np.float64), pop, DCFG['rho'])
    er = ddc_epref(U.astype(np.float64), I.astype(np.float64), grp, nu, DCFG['topk'])
    rng = np.random.RandomState(seed + 12345)
    a = rng.uniform(-0.5, 0.5, nu); b = rng.uniform(-0.5, 0.5, nu)
    norm = np.linalg.norm(U.astype(np.float64), axis=1)
    U64, I64 = U.astype(np.float64), I.astype(np.float64)
    m = {k: np.zeros(nu) for k in 'ab'}; v = {k: np.zeros(nu) for k in 'ab'}; step = 0
    b1, b2, eps, lr, reg = 0.9, 0.999, 1e-8, DCFG['lr'], DCFG['reg']
    ps = set(zip(data.user.values, data.item.values)); uu, ii = data.user.values, data.item.values
    erI = None
    for e in range(epochs):
        perm = np.random.permutation(len(uu))
        for s in range(0, len(perm), DCFG['batch']):
            bt = perm[s:s + DCFG['batch']]; u, i = uu[bt], ii[bt]; j = np.random.randint(0, ni, len(bt))
            for k in np.where([(x, y) in ps for x, y in zip(u, j)])[0]:
                while (u[k], j[k]) in ps:
                    j[k] = np.random.randint(ni)
            B = len(bt)
            pi = (er[u] * I64[i]).sum(1); pj = I64[j] @ ep           # e_pref,u . e_i   and   e_pop . e_j
            x = (U64[u] * I64[i]).sum(1) + b[u] * norm[u] * pi - (U64[u] * I64[j]).sum(1) - a[u] * norm[u] * pj
            gx = -np.exp(-np.logaddexp(0, x)) / B                     # d/dx of -mean(logsigmoid(x)) = -sigmoid(-x)/B
            ga = np.zeros(nu); gb = np.zeros(nu)
            np.add.at(gb, u, gx * norm[u] * pi + 2 * reg * b[u] / B)
            np.add.at(ga, u, -gx * norm[u] * pj + 2 * reg * a[u] / B)
            step += 1
            for key, p, g in (('a', a, ga), ('b', b, gb)):
                m[key] = b1 * m[key] + (1 - b1) * g; v[key] = b2 * v[key] + (1 - b2) * g * g
                bc1, bc2 = 1 - b1 ** step, 1 - b2 ** step
                p -= (lr / bc1) * m[key] / (np.sqrt(v[key]) / np.sqrt(bc2) + eps)
    Ud = U64 + (a * norm)[:, None] * ep[None, :] + (b * norm)[:, None] * er
    return dict(Ud=Ud.astype(np.float32), a=a, b=b, epop=ep)
