"""reclab.py: the RecLab protocol and metrics in one file (Python 3.8+, numpy and pandas only).

Use it to train on exactly the platform's split, write a submission file, and score it locally with the same
metrics the web platform uses (the two implementations are cross-checked to 1e-6).

    python reclab.py split ratings.dat --format ml-1m --protocol A --out split_ml1m_A
        -> split_ml1m_A/{train,valid,test}.csv  (user,item,ts with ORIGINAL ids) + stats.json; prints the checksum,
           which must equal the one the platform shows for the same file.
    python reclab.py evaluate split_ml1m_A my_recs.csv [--stage test]
        -> prints every metric as JSON.

From Python:
    import reclab
    s = reclab.load_split('split_ml1m_A')          # Split: s.train/.valid/.test DataFrames, s.users, s.items
    ...train your model on s.train (tune on s.valid), refit on train+valid...
    reclab.write_submission('my_recs.csv', user_ids, item_id_lists)   # original ids, best first, >= 10 per user
    print(reclab.evaluate(s, 'my_recs.csv'))

Protocols (identical to docs/lab/data.js):
  A  dedupe (user,item) keeping the earliest, iterative 10-core on users and items, global time cut at the 80% and
     90% timestamp quantiles (linear), valid/test keep users and items seen in train.
  B  same filtering, then a seeded shuffle (mulberry32, seed 2020) and an 80/10/10 cut by position.
Metrics: Recall, Precision, NDCG, MRR, MAP, HR, ARP, APLT, ACLT, Novelty (per user, averaged) and Coverage, Gini,
Personalization, PopRSP, PopREO, UGF (over all lists), at K = 10, 20, 50. Definitions and sources: see the platform's Metrics page.
"""
import argparse, hashlib, json, math, os, re, sys
import numpy as np
import pandas as pd

KS = (10, 20, 50)
FORMATS = {
    'ml-1m': dict(sep='::', header=None, cols=(0, 1, 3)),
    'ml-100k': dict(sep='\t', header=None, cols=(0, 1, 3)),
    'ml-csv': dict(sep=',', header=0, cols=(0, 1, 3)),
    'presplit': dict(sep=',', header=0, cols=(0, 1, 2)),
}
NAMES = dict(user=['user', 'user_id', 'userid', 'uid', 'customer_id', 'visitorid'],
             item=['item', 'item_id', 'itemid', 'movie_id', 'movieid', 'product_id', 'productid', 'asin', 'iid'],
             ts=['ts', 'timestamp', 'time', 'unix_time', 'unixtime', 'datetime', 'date'])
ISO = re.compile(r'^(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?))?(Z|[+-]\d{2}:?\d{2})?$')


# ---------------------------------------------------------------------------------------------- reading
def _ts(s):
    try:
        x = float(s)
        if math.isfinite(x):
            return x
    except ValueError:
        pass
    m = ISO.match(s)
    if not m:
        return float('nan')
    t = pd.Timestamp(f"{m.group(1)}T{m.group(2) or '00:00:00'}{m.group(3) or 'Z'}")
    return float(math.floor(t.value / 1e9))


def read_interactions(path, fmt=None):
    """Raw file -> DataFrame(user:str, item:str, ts:float) in file order."""
    with open(path, encoding='latin-1') as f:
        lines = f.read().splitlines()
    if fmt is None:
        fmt = guess_format(path, lines[0])
    if isinstance(fmt, str):
        F = FORMATS[fmt]
        sep, skip, cols = F['sep'], 1 if F['header'] == 0 else 0, F['cols']
    else:
        sep, skip, cols = fmt['sep'], 1, fmt['cols']
    U, I, T = [], [], []
    strip = lambda x: x.strip().strip('"')
    for line in lines[skip:]:
        if not line:
            continue
        f = line.split(sep)
        try:
            u, i, t = strip(f[cols[0]]), strip(f[cols[1]]), _ts(strip(f[cols[2]]))
        except IndexError:
            continue
        if not u or not i or not math.isfinite(t):
            continue
        U.append(u); I.append(i); T.append(t)
    return pd.DataFrame({'user': U, 'item': I, 'ts': np.array(T, dtype=float)})


def guess_format(path, first):
    n = os.path.basename(path).lower()
    if n == 'ratings.dat' or '::' in first: return 'ml-1m'
    if n == 'u.data': return 'ml-100k'
    if re.match(r'^userid,movieid,rating,timestamp', first, re.I): return 'ml-csv'
    if re.match(r'^user,item,ts\b', first, re.I): return 'presplit'
    sep = '\t' if '\t' in first else (';' if ';' in first and ',' not in first else ',')
    head = [h.strip().strip('"').lower() for h in first.split(sep)]
    cols = [next((j for j, h in enumerate(head) if h in NAMES[k]), -1) for k in ('user', 'item', 'ts')]
    if min(cols) < 0:
        raise ValueError('cannot find user, item and timestamp columns in the header')
    return dict(sep=sep, cols=cols)


# ---------------------------------------------------------------------------------------------- protocol
def _mulberry32(seed):
    a = seed & 0xFFFFFFFF
    M = 0xFFFFFFFF

    def imul(x, y):
        return ((x & M) * (y & M)) & M

    def rnd():
        nonlocal a
        a = (a + 0x6D2B79F5) & M
        t = a
        t = imul(t ^ (t >> 15), t | 1)
        t ^= (t + imul(t ^ (t >> 7), t | 61)) & M
        return ((t ^ (t >> 14)) & M) / 4294967296
    return rnd


def _id_order(ids):
    try:
        keys = [float(x) for x in ids]
        if all(math.isfinite(k) for k in keys) and all(x != '' for x in ids):
            return sorted(range(len(ids)), key=lambda j: (keys[j], j))
    except ValueError:
        pass
    return sorted(range(len(ids)), key=lambda j: (ids[j], j))


class Split:
    def __init__(self, train, valid, test, users, items, stats=None):
        self.train, self.valid, self.test = train, valid, test       # DataFrames: user, item (internal int), ts
        self.users, self.items = list(users), list(items)            # internal id -> original id (str)
        self.stats = stats or {}
        self.nu, self.ni = len(self.users), len(self.items)

    def original(self, df):
        return pd.DataFrame({'user': [self.users[u] for u in df.user], 'item': [self.items[i] for i in df.item], 'ts': df.ts.values})


def split(raw, protocol='A', k=10, q=(0.8, 0.9), seed=2020):
    """Apply protocol A ('time'), B ('random') or C ('loo', leave the last two of each user out) to a raw DataFrame."""
    protocol = {'A': 'time', 'B': 'random', 'C': 'loo'}.get(protocol, protocol)
    n0 = len(raw)
    uid = {u: j for j, u in enumerate(dict.fromkeys(raw.user))}
    iid = {i: j for j, i in enumerate(dict.fromkeys(raw.item))}
    userIds, itemIds = list(uid), list(iid)
    df = pd.DataFrame({'u': raw.user.map(uid).values, 'i': raw.item.map(iid).values, 't': raw.ts.values})
    df = df.iloc[np.argsort(df.t.values, kind='stable')]
    df = df.drop_duplicates(['u', 'i'], keep='first')
    while True:
        cu, ci = df.u.map(df.u.value_counts()), df.i.map(df.i.value_counts())
        nxt = df[(cu >= k) & (ci >= k)]
        if len(nxt) == len(df):
            break
        df = nxt
    if protocol == 'time':
        ts = np.sort(df.t.values)
        t1, t2 = np.quantile(ts, q[0]), np.quantile(ts, q[1])
        tr, va, te = df[df.t <= t1], df[(df.t > t1) & (df.t <= t2)], df[df.t > t2]
    elif protocol == 'random':
        r = list(range(len(df))); rnd = _mulberry32(seed)
        for a in range(len(r) - 1, 0, -1):
            b = int(math.floor(rnd() * (a + 1))); r[a], r[b] = r[b], r[a]
        c1, c2 = int(math.floor(0.8 * len(r))), int(math.floor(0.9 * len(r)))
        sh = df.iloc[r]
        tr, va, te = sh.iloc[:c1], sh.iloc[c1:c2], sh.iloc[c2:]
        t1, t2 = tr.t.max(), va.t.max()
    elif protocol == 'loo':
        rk = df.groupby('u').cumcount(ascending=False)
        tr, va, te = df[rk >= 2], df[rk == 1], df[rk == 0]
        t1, t2 = tr.t.max(), va.t.max()
    else:
        raise ValueError(protocol)
    inU, inI = set(tr.u), set(tr.i)
    uc = [c for c in _id_order(userIds) if c in inU]; ic = [c for c in _id_order(itemIds) if c in inI]
    um, im = {c: x for x, c in enumerate(uc)}, {c: x for x, c in enumerate(ic)}

    def mk(d):
        d = d[d.u.isin(inU) & d.i.isin(inI)]
        return pd.DataFrame({'user': d.u.map(um).values.astype(np.int64), 'item': d.i.map(im).values.astype(np.int64), 'ts': d.t.values})
    s = Split(mk(tr), mk(va), mk(te), [userIds[c] for c in uc], [itemIds[c] for c in ic])
    s.stats = _stats(s, dict(raw_interactions=n0, after_kcore=len(df), k_core=k, cut_train=t1, cut_valid=t2,
                             time_start=df.t.min(), time_end=df.t.max()))
    return s


def _day(t):
    return pd.Timestamp(int(t), unit='s').strftime('%Y-%m-%d')


def _gini(x):
    s = np.sort(np.asarray(x, dtype=float)); n = len(s)
    return float(((2 * np.arange(1, n + 1) - n - 1) * s).sum() / (n * s.sum())) if s.sum() else 0.0


def _stats(s, e):
    pop = np.bincount(s.train.item, minlength=s.ni).astype(float)
    srt = np.sort(pop)[::-1]; nh = int(math.ceil(0.2 * s.ni))
    return {**({k: e[k] for k in ('raw_interactions', 'after_kcore', 'k_core')} if 'raw_interactions' in e else {}),
            'users': s.nu, 'items': s.ni, 'train': len(s.train), 'valid': len(s.valid), 'test': len(s.test),
            'valid_users': int(s.valid.user.nunique()), 'test_users': int(s.test.user.nunique()),
            'density': len(s.train) / (s.nu * s.ni), 'time_start': _day(e['time_start']), 'cut_train': _day(e['cut_train']),
            'cut_valid': _day(e['cut_valid']), 'time_end': _day(e['time_end']),
            'item_pop_gini': _gini(pop), 'head20_share_of_train': float(srt[:nh].sum() / srt.sum())}


def _num(t):
    t = float(t)
    return str(int(t)) if t.is_integer() and abs(t) < 1e21 else repr(t)


def canonical_text(s):
    out = []
    for name in ('train', 'valid', 'test'):
        d = getattr(s, name).sort_values(['user', 'item'], kind='stable')
        out.append(f'#{name}\n')
        out.extend(f'{s.users[u]},{s.items[i]},{_num(t)}\n' for u, i, t in zip(d.user, d.item, d.ts))
    return ''.join(out)


def checksum(s):
    return hashlib.sha256(canonical_text(s).encode('utf-8')).hexdigest()


def save_split(s, out):
    os.makedirs(out, exist_ok=True)
    for name in ('train', 'valid', 'test'):
        d = s.original(getattr(s, name)); d['ts'] = [_num(t) for t in d.ts]
        d.to_csv(os.path.join(out, name + '.csv'), index=False)
    json.dump({**s.stats, 'checksum': checksum(s)}, open(os.path.join(out, 'stats.json'), 'w'), indent=1)


def load_split(path):
    """Read a split written by save_split (original ids) and rebuild the internal ids exactly as split() does."""
    parts = {n: pd.read_csv(os.path.join(path, n + '.csv'), dtype={'user': str, 'item': str}) for n in ('train', 'valid', 'test')}
    tr = parts['train']
    uu, ii = list(tr.user.unique()), list(tr.item.unique())       # unique() once: calling it per element is O(n^2)
    users = [uu[j] for j in _id_order(uu)]
    items = [ii[j] for j in _id_order(ii)]
    um, im = {u: x for x, u in enumerate(users)}, {i: x for x, i in enumerate(items)}
    conv = lambda d: pd.DataFrame({'user': d.user.map(um).values.astype(np.int64), 'item': d.item.map(im).values.astype(np.int64), 'ts': d.ts.astype(float).values})
    st = json.load(open(os.path.join(path, 'stats.json'))) if os.path.exists(os.path.join(path, 'stats.json')) else {}
    return Split(conv(parts['train']), conv(parts['valid']), conv(parts['test']), users, items, st)


# ---------------------------------------------------------------------------------------------- submissions
def write_submission(path, user_ids, item_lists):
    """user_ids: original user ids; item_lists: per user, original item ids best first (>= 10, training items excluded)."""
    with open(path, 'w', newline='') as f:
        f.write('user,item,rank\n')
        for u, items in zip(user_ids, item_lists):
            for k, i in enumerate(items):
                f.write(f'{u},{i},{k + 1}\n')


def topk_lists(scores, s, users, K=50, stage='test'):
    """scores: array (len(users), n_items) over internal ids. Masks the user's training items (train, plus valid for
    stage 'test'); ties go to the lower item id. Returns original-id lists."""
    seen = pd.concat([s.train, s.valid]) if stage == 'test' else s.train
    g = seen.groupby('user').item.apply(np.array).to_dict()
    out = []
    for r, u in enumerate(users):
        sc = np.asarray(scores[r], dtype=float).copy(); sc[g.get(u, [])] = -np.inf
        o = np.lexsort((np.arange(len(sc)), -sc))[:K]
        out.append([s.items[i] for i in o])
    return out


def _context(s, stage):
    fit = pd.concat([s.train, s.valid]) if stage == 'test' else s.train
    truth = s.test if stage == 'test' else s.valid
    seen = fit.groupby('user').item.apply(lambda x: set(x.values)).to_dict()
    T = truth.groupby('user').item.apply(lambda x: set(x.values)).to_dict()
    pop = np.bincount(fit.item.values, minlength=s.ni).astype(float)
    order = sorted(range(s.ni), key=lambda i: (-pop[i], i)); tot = pop.sum(); tail = np.ones(s.ni, bool); cum = 0.0
    for i in order:
        if cum >= 0.8 * tot:
            break
        tail[i] = False; cum += pop[i]
    return dict(users=sorted(T), truth=T, seen=seen, pop=pop, tail=tail)


def read_submission(s, path, stage='test'):
    """-> (users, lists of internal item ids, L); raises ValueError with the first problems found."""
    c = _context(s, stage)
    um, im = {u: x for x, u in enumerate(s.users)}, {i: x for x, i in enumerate(s.items)}
    d = pd.read_csv(path, dtype={'user': str, 'item': str})
    errs = []
    d = d[d.user.isin(um)]
    bad = d[~d.item.isin(im)]
    if len(bad): errs.append(f'{len(bad)} rows name items that are not in the training catalogue')
    d = d[d.item.isin(im)].copy(); d['u'] = d.user.map(um); d['i'] = d.item.map(im)
    d = d[d.u.isin(c['truth'])].sort_values(['u', 'rank'], kind='stable')
    lists = d.groupby('u').i.apply(list).to_dict()
    miss = [u for u in c['users'] if u not in lists]
    if miss: errs.append(f'{len(miss)} of {len(c["users"])} evaluation users have no list')
    L = min((len(v) for v in lists.values()), default=0)
    if L < 10: errs.append(f'lists must have at least 10 items per user (shortest has {L})')
    for u, v in lists.items():
        if len(set(v)) != len(v): errs.append(f'user {s.users[u]} has a repeated item'); break
        if c['seen'].get(u, set()) & set(v): errs.append(f'user {s.users[u]} gets an item from its training data'); break
    if errs:
        raise ValueError('; '.join(errs))
    return c, [lists[u][:L] for u in c['users']], L


def evaluate(s, recs, stage='test'):
    """recs: path of a submission file. Returns {metric@K: value}."""
    c, lists, L = read_submission(s, recs, stage)
    pop, tail, n = c['pop'], c['tail'], len(c['users'])
    info = np.where(pop > 0, np.log2(s.nu / np.maximum(pop, 1)), 0.0)
    disc = 1 / np.log2(np.arange(2, L + 2))
    out = {}
    for K in [k for k in KS if k <= L]:
        acc = {m: [] for m in ('Recall', 'Precision', 'NDCG', 'MRR', 'MAP', 'HR', 'ARP', 'APLT', 'ACLT', 'Novelty')}
        rec = np.zeros(s.ni)
        for u, lst in zip(c['users'], lists):
            T, top = c['truth'][u], lst[:K]
            rel = np.array([i in T for i in top], float); hits = rel.sum()
            rec[top] += 1
            ranks = np.nonzero(rel)[0]
            acc['Recall'].append(hits / len(T)); acc['Precision'].append(hits / K)
            acc['NDCG'].append((rel * disc[:K]).sum() / disc[:min(len(T), K)].sum())
            acc['MRR'].append(1 / (ranks[0] + 1) if len(ranks) else 0.0)
            acc['MAP'].append(sum((j + 1) / (r + 1) for j, r in enumerate(ranks)) / min(len(T), K))
            acc['HR'].append(1.0 if hits else 0.0)
            acc['ARP'].append(pop[top].mean()); acc['APLT'].append(tail[top].mean()); acc['ACLT'].append(float(tail[top].sum()))
            acc['Novelty'].append(info[top].mean())
        for m, v in acc.items():
            out[f'{m}@{K}'] = float(np.mean(v))
        out[f'Coverage@{K}'] = float((rec > 0).sum() / s.ni)
        out[f'Gini@{K}'] = _gini(rec)
        out[f'Personalization@{K}'] = float(1 - (rec * (rec - 1) / 2).sum() / (K * n * (n - 1) / 2)) if n > 1 else 0.0
        out.update(_fairness(s, c, lists, K, acc['NDCG']))
    return out


def _rel_std(v):
    v = np.asarray(v, float)
    return float(np.std(v) / np.mean(v)) if np.all(np.isfinite(v)) and np.mean(v) > 0 else None


def _fairness(s, c, lists, K, ndcg):
    """PopRSP and PopREO as in Elliot (short head / long tail, Zhu et al. SIGIR 2020) and UGF of Li et al. (WWW 2021):
    |mean NDCG of the top 5% of users by training interactions - mean NDCG of the others|."""
    head, tail = set(np.nonzero(~c['tail'])[0]), set(np.nonzero(c['tail'])[0])
    num = np.zeros(2); den = np.zeros(2); hit = np.zeros(2); rel = np.zeros(2)
    for u, lst in zip(c['users'], lists):
        top, seen, T = set(lst[:K]), c['seen'].get(u, set()), c['truth'][u]
        num += [len(top & head), len(top & tail)]; den += [len(head - seen), len(tail - seen)]
        found = top & T
        hit += [len(found & head), len(found & tail)]; rel += [len((head & T) - seen), len((tail & T) - seen)]
    cnt = np.array([len(c['seen'].get(u, ())) for u in range(s.nu)])
    adv = set(sorted(range(s.nu), key=lambda u: (-cnt[u], u))[:math.ceil(0.05 * s.nu)])
    g = np.array([u in adv for u in c['users']]); nd = np.asarray(ndcg)
    ugf = float(abs(nd[g].mean() - nd[~g].mean())) if g.any() and (~g).any() else None
    return {f'PopRSP@{K}': _rel_std(num / den), f'PopREO@{K}': _rel_std(hit / rel), f'UGF@{K}': ugf}


# ---------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('split'); a.add_argument('file'); a.add_argument('--format', default=None)
    a.add_argument('--protocol', default='A', choices=['A', 'B', 'C']); a.add_argument('--out', required=True)
    b = sub.add_parser('evaluate'); b.add_argument('split_dir'); b.add_argument('recs'); b.add_argument('--stage', default='test', choices=['valid', 'test'])
    x = ap.parse_args(argv)
    if x.cmd == 'split':
        s = split(read_interactions(x.file, x.format), x.protocol)
        save_split(s, x.out)
        print(json.dumps({**s.stats, 'checksum': checksum(s)}, indent=1))
    else:
        print(json.dumps(evaluate(load_split(x.split_dir), x.recs, x.stage), indent=1))


if __name__ == '__main__':
    main()
