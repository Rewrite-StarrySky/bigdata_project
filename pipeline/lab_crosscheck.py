"""Cross-check reclab.py against the JS engine (docs/lab/core.js) on the same submission files.

usage: python pipeline/lab_crosscheck.py --node <node.exe> [--handoff PATH]
Every metric at every K must agree to 1e-6 (relative 1e-9 for ARP). Also checks that reclab.split() gives the same
checksum as data.js on a raw file when one is available (--raw ratings.dat --format ml-1m).
"""
import argparse, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
import reclab

JS = r"""
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
const [,, repo, dir, mode, a, b, c] = process.argv;
const D = await import(pathToFileURL(repo + '/docs/lab/data.js'));
const C = await import(pathToFileURL(repo + '/docs/lab/core.js'));
if (mode === 'eval') {
  const read = f => D.parseInteractions(fs.readFileSync(dir + '/' + f + '.csv', 'utf8'), D.FORMATS.presplit);
  const ds = D.fromPreSplit({ train: read('train'), valid: read('valid'), test: read('test') });
  const ctx = C.context(ds, 'test'), sub = C.readSubmission(fs.readFileSync(a, 'utf8'), ctx);
  console.log(JSON.stringify(C.evaluate(ctx, sub.lists, sub.L).agg));
} else {
  const raw = D.parseInteractions(fs.readFileSync(a, 'latin1'), D.FORMATS[b]);
  const ds = D.preprocess(raw, { protocol: c });
  console.log(JSON.stringify({ checksum: await D.checksum(ds), stats: ds.stats }));
}
"""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--node', required=True); ap.add_argument('--handoff', default=os.path.join(REPO, '..', 'demo_handoff', 'demo_handoff'))
    ap.add_argument('--raw'); ap.add_argument('--format'); a = ap.parse_args()
    js = os.path.join(HERE, 'cache', '_crosscheck.mjs'); os.makedirs(os.path.dirname(js), exist_ok=True); open(js, 'w').write(JS)
    def run(*x):
        r = subprocess.run([a.node, '--max-old-space-size=8192', js, REPO.replace('\\', '/'), *x], capture_output=True, text=True)
        if r.returncode:
            sys.exit(f'node failed (exit {r.returncode}) on {x}:\n{r.stderr.strip()}')
        return json.loads(r.stdout)
    gl = os.path.join(HERE, 'cache', 'group_lists'); worst = 0; n = 0; fails = 0
    for ds in ('ml1m', 'douban'):
        d = os.path.join(a.handoff, 'data', ds); s = reclab.load_split(d)
        for f in sorted(x for x in os.listdir(gl) if x.startswith(ds + '_') and x.endswith('.csv'))[:4]:
            p = os.path.join(gl, f); py = reclab.evaluate(s, p); j = run(d, 'eval', p)
            for k, v in py.items():
                if v is None or j.get(k) is None:
                    n += 1
                    if not (v is None and j.get(k) is None): fails += 1; print('FAIL', f, k, v, j.get(k))
                    continue
                diff = abs(v - j[k]) / (abs(v) if k.startswith('ARP') else 1); worst = max(worst, diff); n += 1
                if diff > (1e-9 if k.startswith('ARP') else 1e-6): fails += 1; print('FAIL', f, k, v, j[k])
            print(f, 'ok', flush=True)
    if a.raw:
        for prot in ('A', 'B', 'C'):
            s = reclab.split(reclab.read_interactions(a.raw, a.format), prot); j = run('.', 'split', a.raw, a.format, {'A': 'time', 'B': 'random', 'C': 'loo'}[prot])
            same = reclab.checksum(s) == j['checksum']; n += 1
            if not same: fails += 1
            print(f'split {prot}: python {reclab.checksum(s)[:16]} js {j["checksum"][:16]}', 'ok' if same else 'FAIL')
    print(f'CROSS-CHECK {"FAILED" if fails else "PASS"}: {n} values, worst diff {worst:.2e}')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
