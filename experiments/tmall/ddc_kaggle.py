"""Reproduce DDC (Liu et al., KDD 2026) with its official code and RecBole, then re-test it against a tuned baseline.

Runs on Kaggle (GPU, internet on). Steps for one run:
  1. Train BPR-MF with the paper's RecBole config (10-core, random 80/10/10 split, full ranking, MRR@10 for early stopping).
     --weight_decay 0 reproduces the paper's baseline (RecBole default); >0 gives a regularized ("tuned") baseline.
  2. Compute e_pop from the trained item embeddings with the official get_e_pop.ipynb procedure (PCA on low/high pairs).
  3. Fine-tune with the official MFDebiasFinetune class (mfddc.py): rule b_a, e_pre top 30%, prediction 'full'.
  4. Write all valid/test metrics to results/<tag>.json.

usage: python ddc_kaggle.py --dataset tmall-buy-merged --weight_decay 0 --tag paper
"""
import argparse, copy, functools, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F

torch.load = functools.partial(torch.load, weights_only=False)  # RecBole checkpoints hold config objects (torch>=2.6)
# RecBole 1.2.0 predates NumPy 2: restore the removed aliases it uses
for _n, _t in [('float', float), ('int', int), ('bool', bool), ('object', object), ('float_', np.float64),
               ('complex_', np.complex128), ('unicode_', np.str_), ('int_', np.int64)]:
    try:
        getattr(np, _n)
    except AttributeError:
        setattr(np, _n, _t)

import recbole.evaluator.collector
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.model.general_recommender import BPR
from recbole.trainer import Trainer
from recbole.utils import init_seed, init_logger

# --- official monkey-patch (mf.py): keep rec.items so AveragePopularity can be computed ---
def _get_data_struct_new(self):
    for k in self.data_struct._data_dict:
        if isinstance(self.data_struct._data_dict[k], torch.Tensor):
            self.data_struct._data_dict[k] = self.data_struct._data_dict[k].cpu()
    ret = copy.deepcopy(self.data_struct)
    for k in ["rec.topk", "rec.meanrank", "rec.score", "rec.items", "data.label"]:
        if k in self.data_struct:
            del self.data_struct[k]
    return ret
recbole.evaluator.collector.Collector.get_data_struct = _get_data_struct_new

sys.path.insert(0, os.environ.get('DDC_REPO', './DDC'))
from mfddc import MFDebiasFinetune  # official DDC fine-tuning model


class BPRReg(BPR):
    """BPR-MF + L2 on the embeddings of the current batch (the usual BPR regularizer, as in LightGCN):
    reg * (||e_u||^2 + ||e_i||^2 + ||e_j||^2) / (2 * batch). Unlike optimizer weight_decay it does not shrink the
    embeddings of users/items that are absent from the batch. mf_reg = 0 gives exactly the official BPR."""
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.mf_reg = config['mf_reg'] or 0.0

    def calculate_loss(self, interaction):
        loss = super().calculate_loss(interaction)
        if self.mf_reg > 0:
            u = self.user_embedding(interaction[self.USER_ID]); i = self.item_embedding(interaction[self.ITEM_ID])
            j = self.item_embedding(interaction[self.NEG_ITEM_ID])
            loss = loss + self.mf_reg * (u.pow(2).sum() + i.pow(2).sum() + j.pow(2).sum()) / (2 * u.shape[0])
        return loss


def mf_config(a):
    return {  # identical to the official mf.py, plus weight_decay / epoch caps
        'data_path': a.data_path, 'train_batch_size': 8192, 'eval_batch_size': 8192,
        'load_col': {'inter': ['user_id', 'item_id'] + (['timestamp'] if a.order == 'TO' else [])},
        'user_inter_num_interval': '[10,inf)', 'item_inter_num_interval': '[10,inf)',
        'metrics': ['Recall', 'MRR', 'NDCG', 'Hit', 'Precision', 'MAP', 'AveragePopularity'],
        'eval_args': {'split': {'RS': [0.8, 0.1, 0.1]}, 'order': a.order, 'group_by': 'none',
                      'mode': {'valid': 'full', 'test': 'full'}},
        'epochs': a.max_epochs, 'eval_step': a.eval_step, 'stopping_step': a.stopping_step,
        'weight_decay': a.weight_decay, 'mf_reg': a.mf_reg, 'seed': a.seed, 'checkpoint_dir': f'./saved/{a.tag}',
        'show_progress': False}


def epop_official(item_emb, counts, seed=2020):
    """get_e_pop.ipynb: low = items with count <= lo, high = count >= hi (item_bins grid); shuffle, pair 80% for PCA on
    pair differences (contrast + recenter, 1 component); keep the (lo, hi) with best held-out pair accuracy.
    Ties broken by the widest gap (the authors' saved Tmall direction uses [5, 100])."""
    from sklearn.decomposition import PCA
    bins = [0, 5, 10, 15, 20, 30, 50, 75, 100, 200, 400, np.inf]
    E = item_emb; rng = np.random.RandomState(seed); best, bkey = None, (-1, -1)
    for lo in bins:
        for hi in bins:
            if not lo < hi or not np.isfinite(hi):
                continue
            L, H = np.where(counts <= lo)[0], np.where(counts >= hi)[0]
            if len(L) < 10 or len(H) < 10:
                continue
            L, H = rng.permutation(L), rng.permutation(H); n = min(len(L), len(H)); ntr = int(n * 0.8)
            D = E[H[:ntr]] - E[L[:ntr]]; D = D - D.mean(0)
            v = PCA(1).fit(D).components_[0]
            if (E[H[:ntr]] @ v).mean() < (E[L[:ntr]] @ v).mean():
                v = -v
            acc = float(((E[H[ntr:n]] @ v) > (E[L[ntr:n]] @ v)).mean()) if n > ntr else 0.
            key = (round(acc, 3), hi - lo)
            if key > bkey:
                bkey, best = key, (v, lo, hi, acc)
    return best


class LazyScores:
    """Stands in for the official code's full user x item score matrix (125k x 58k floats = 29 GB on Tmall, which
    exceeds Kaggle's RAM). mfddc.py only reads it as y_uio_all[user_id, items] to rank a user's own items for e_pre,
    so computing those scores on demand gives identical results."""
    def __init__(self, U, I):
        self.U, self.I = U, I

    def __getitem__(self, idx):
        u, items = idx
        return self.I[items] @ self.U[u]


def build_ddc(**kw):
    orig = torch.matmul
    def lazy_matmul(a, b, *args, **kwargs):
        if not args and not kwargs and a.dim() == 2 and b.dim() == 2 and a.shape[0] * b.shape[1] > 2e8:
            return LazyScores(a, b.t())
        return orig(a, b, *args, **kwargs)
    torch.matmul = lazy_matmul
    try:
        return MFDebiasFinetune(**kw)
    finally:
        torch.matmul = orig


def metrics(d):
    return {k: float(v) for k, v in d.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='tmall-buy-merged'); p.add_argument('--data_path', default='./dataset/')
    p.add_argument('--weight_decay', type=float, default=0.0); p.add_argument('--seed', type=int, default=2020)
    p.add_argument('--tag', default='paper'); p.add_argument('--max_epochs', type=int, default=50000)
    p.add_argument('--eval_step', type=int, default=5); p.add_argument('--stopping_step', type=int, default=10)
    p.add_argument('--ddc_max_epochs', type=int, default=50000); p.add_argument('--epre_topk', type=float, default=0.3)
    p.add_argument('--ddc_reg', type=float, default=1e-4); p.add_argument('--skip_ddc', action='store_true')
    p.add_argument('--mf_reg', type=float, default=0.0); p.add_argument('--load_model', default='')
    p.add_argument('--order', default='RO', choices=['RO', 'TO'])  # RO = paper's random split; TO = chronological
    a = p.parse_args(); os.makedirs('results', exist_ok=True); out = {'args': vars(a)}; t0 = time.time()

    # 1. baseline MF (BPR)
    config = Config(model='BPR', dataset=a.dataset, config_dict=mf_config(a))
    init_seed(config['seed'], config['reproducibility']); init_logger(config)
    dataset = create_dataset(config); print(dataset)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    model = BPRReg(config, train_data.dataset).to(config['device'])
    trainer = Trainer(config, model)
    if a.load_model:  # reuse an MF trained earlier with the same config and seed (same split), skip retraining
        trainer.saved_model_file = a.load_model; trainer.eval_collector.data_collect(train_data)  # what fit() would do
        best_valid_res = trainer.evaluate(valid_data, load_best_model=True, model_file=a.load_model, show_progress=False)
    else:
        best_valid, best_valid_res = trainer.fit(train_data, valid_data, saved=True, show_progress=False)
    test_res = trainer.evaluate(test_data, load_best_model=True, model_file=trainer.saved_model_file, show_progress=False)
    out['mf'] = {'valid': metrics(best_valid_res), 'test': metrics(test_res), 'model_file': trainer.saved_model_file,
                 'minutes': (time.time() - t0) / 60}
    print('MF test', out['mf']['test'], flush=True)
    json.dump(out, open(f'results/{a.tag}.json', 'w'), indent=1)
    if a.skip_ddc:
        return

    # 2. e_pop (official procedure) from the best checkpoint
    ck = torch.load(trainer.saved_model_file, map_location='cpu'); model.load_state_dict(ck['state_dict'])
    item_emb = model.item_embedding.weight.detach().cpu().numpy()
    counts = np.bincount(train_data.dataset.inter_feat[dataset.iid_field].numpy(), minlength=dataset.item_num)
    v, lo, hi, acc = epop_official(item_emb, counts)
    proj = item_emb @ v
    from scipy.stats import spearmanr
    out['e_pop'] = {'low_line': lo, 'high_line': hi, 'pair_acc': acc,
                    'spearman_projection_vs_popularity': float(spearmanr(proj[1:], counts[1:]).correlation)}
    print('e_pop', out['e_pop'], flush=True)

    # 3. DDC fine-tuning with the official class (settings from mfddc.py __main__, paper Sec. 5: k = 30%, rule b_a)
    t1 = time.time()
    config['eval_step'] = a.eval_step; config['stopping_step'] = a.stopping_step; config['epochs'] = a.ddc_max_epochs
    config['prediction_mode'] = 'full'; config['checkpoint_dir'] = f'./saved_finetune/{a.tag}'
    config['use_epre'] = True; config['epre_sort_mode'] = 'y_uio'; config['epre_select_mode'] = 'top'
    config['epre_agg_mode'] = 'mean'; config['epre_topk'] = a.epre_topk
    config['loss_combination'] = 'b_a'; config['reg_weight'] = a.ddc_reg; config['weight_decay'] = 0.0
    pre = BPRReg(config, train_data.dataset).cpu(); pre.load_state_dict(ck['state_dict'])
    ddc = build_ddc(config=config, dataset=train_data.dataset, pretrained_model=pre,
                           popularity_direction_norm=F.normalize(torch.tensor(v, dtype=torch.float), dim=0)).to(config['device'])
    tr2 = Trainer(config, ddc)
    _, ddc_valid = tr2.fit(train_data, valid_data, saved=True, show_progress=False)
    ddc_test = tr2.evaluate(test_data, load_best_model=True, show_progress=False)
    out['ddc'] = {'valid': metrics(ddc_valid), 'test': metrics(ddc_test), 'minutes': (time.time() - t1) / 60,
                  'alpha_mean': float(ddc.alphas.detach().mean()), 'beta_mean': float(ddc.betas.detach().mean())}
    # ablations at prediction time on the same fine-tuned alphas/betas (paper Table 5, lower block)
    for mode in ['no_pop', 'only_pop']:
        ddc.prediction_mode = mode; ddc.restore_user_e = None
        out['ddc'][f'test_{mode}'] = metrics(tr2.evaluate(test_data, load_best_model=False, show_progress=False))
    ddc.prediction_mode = 'full'
    json.dump(out, open(f'results/{a.tag}.json', 'w'), indent=1)
    m, d = out['mf']['test'], out['ddc']['test']
    print(f"\n[{a.tag}] MRR@10 MF {m['mrr@10']:.4f} -> DDC {d['mrr@10']:.4f} ({100 * (d['mrr@10'] / m['mrr@10'] - 1):+.1f}%) | "
          f"AvgPop@10 {m['averagepopularity@10']:.1f} -> {d['averagepopularity@10']:.1f}")


if __name__ == '__main__':
    main()
