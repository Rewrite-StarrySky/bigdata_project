"""Collect the evidence shown on the platform's Evidence page into docs/data/evidence.json.

Sources (nothing typed in by hand except the seed-2020 Tmall values, which only exist as the notebook's printout):
  results/h1_<ds>_mf_s0_lr0.001_reg0.01.csv   H1: drift of the popularity direction per window
  results/final.md                            main table, 3 seeds, mean ± std and paired p vs MF
  results/generality.md                       TRP vs PDA anchor, MF vs LightGCN
  experiments/tmall/results/to_*.json         DDC on Tmall, chronological split, seeds 1 and 2
usage:  python pipeline/evidence.py
"""
import glob, json, os, re
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'docs', 'data', 'evidence.json')


def md_tables(path):
    """Markdown tables under '### title' headings -> {title: {'cols': [...], 'rows': [[...]]}}."""
    out, title, cur = {}, 'table', None
    for line in open(path, encoding='utf-8'):
        line = line.rstrip('\n')
        if line.startswith('#'):
            title = line.lstrip('#').strip(); cur = None; continue
        if not line.startswith('|'):
            cur = None; continue
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if all(re.fullmatch(r':?-+:?', c) for c in cells if c):
            continue
        if cur is None:
            cur = out.setdefault(title, {'cols': cells, 'rows': []})
        else:
            cur['rows'].append(cells)
    return out


def main():
    ev = {'h1': {}, 'tables': {}, 'tmall': {}}
    for ds in ['ml1m', 'douban']:
        h = pd.read_csv(os.path.join(REPO, 'results', f'h1_{ds}_mf_s0_lr0.001_reg0.01.csv'))
        ev['h1'][ds] = h.astype(object).where(h.notna(), None).to_dict('list')
    ev['tables']['final'] = md_tables(os.path.join(REPO, 'results', 'final.md'))
    ev['tables']['generality'] = md_tables(os.path.join(REPO, 'results', 'generality.md'))
    runs = []
    for f in sorted(glob.glob(os.path.join(REPO, 'experiments', 'tmall', 'results', 'to_*.json'))):
        r = json.load(open(f)); m, d = r['mf']['test'], r['ddc']['test']
        runs.append({'split': 'chronological', 'mf_reg': r['args']['mf_reg'], 'seed': r['args']['seed'],
                     'mf_mrr10': m['mrr@10'], 'ddc_mrr10': d['mrr@10'], 'change': d['mrr@10'] / m['mrr@10'] - 1,
                     'source': 'experiments/tmall/results/' + os.path.basename(f)})
    printed = 'printout of experiments/tmall/run_tmall_seeds.py (first run; result file not included)'
    for split, reg, mf, dd in [('chronological', 0.0, 0.0353, 0.0283), ('chronological', 0.001, 0.0348, 0.0352),
                               ('random', 0.0, 0.0595, 0.0666), ('random', 0.001, 0.0554, 0.0628)]:
        runs.append({'split': split, 'mf_reg': reg, 'seed': 2020, 'mf_mrr10': mf, 'ddc_mrr10': dd,
                     'change': dd / mf - 1, 'source': printed})
    ev['tmall'] = {'runs': runs, 'paper_random_split_gain': '+13% (DDC paper, as cited by the group)',
                   'metric': 'MRR@10, test set, dataset tmall-buy-merged (10-core, 80/10/10, full ranking)'}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(ev, open(OUT, 'w'), separators=(',', ':'), allow_nan=False)
    print('wrote', OUT, '| tmall runs', len(runs), '| tables', {k: list(v) for k, v in ev['tables'].items()})


if __name__ == '__main__':
    main()
