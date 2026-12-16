# When Popularity Moves

**Does popularity debiasing still work when popularity drifts over time?**
Group 1 · NYCU Big Data Analytics Techniques and Applications, Fall 2026

Recommenders tend to over-recommend popular ("head") items. DDC (KDD 2026) removes popularity bias by learning one
static popularity direction in the embedding space from all training data. This project asks what happens when the
set of popular items changes over time, so that the direction learned from the past is out of date at test time.

## Repository layout

| Path | What it is |
|---|---|
| `demo/` | Streamlit demo. Runs on any laptop: all recommendations are precomputed (seed 0, MF backbone). |
| `demo/build_data.py` | Exports the demo data from the full project code (`src/`, `runs/`, `results/`, not included here). |
| `experiments/tmall/` | Re-test of DDC on its own Tmall dataset with the official DDC code, random vs. chronological split. |
| `experiments/tmall/ddc_kaggle.py` | MF (BPR) training, official `e_pop` procedure and official DDC fine-tuning, via RecBole 1.2.0. |
| `experiments/tmall/run_tmall_seeds.py` | Plain-text copy of the code embedded in the notebook (runs two configs on two GPUs). |
| `experiments/tmall/tmall_extra_seeds.ipynb` | Kaggle notebook (GPU T4 x2) used for seeds 1 and 2. |
| `experiments/tmall/results/` | Result files of those runs (`to_` = chronological split). |

## Run the demo

```bash
cd demo
pip install -r requirements.txt
streamlit run app.py
```

The browser opens at http://localhost:8501. Tabs: (1) how the popularity direction drifts over time,
(2) one user, four recommenders side by side (MF, DDC, TRP, C-TRP), (3) the results table and the
accuracy-vs-head-share figure. In tab 2, users are ordered with the clearest examples first.

Methods shown in the demo:

- **MF**: matrix factorization, no debiasing.
- **DDC**: static geometric debiasing (KDD 2026).
- **TRP** (ours): MF score plus a recency popularity prior.
- **C-TRP** (ours): TRP plus per-user calibration of the head/tail share; ρ = 0 is plain TRP, ρ = 1 matches the
  user's own past head share.

## DDC on Tmall: random vs. chronological split

Dataset `tmall-buy-merged`, 10-core, 80/10/10 split, full ranking, MF backbone. MRR@10 on the test set.
"No reg." is the paper's baseline setting; "reg 1e-3" adds L2 regularization to MF.

| Split | MF setting | Seed | MF | DDC | Change |
|---|---|---|---|---|---|
| Chronological | No reg. | 1 | 0.0365 | 0.0321 | −12.1% |
| Chronological | No reg. | 2 | 0.0351 | 0.0291 | −17.1% |
| Chronological | reg 1e-3 | 1 | 0.0353 | 0.0358 | +1.4% |
| Chronological | reg 1e-3 | 2 | 0.0346 | 0.0344 | −0.6% |

Seed 2020 (first run; result files not included here, values as printed by the notebook):
chronological no reg. 0.0353 → 0.0283 (−19.8%), reg 1e-3 0.0348 → 0.0352 (+1.1%);
random split no reg. 0.0595 → 0.0666 (+11.9%, the DDC paper reports about +13%), reg 1e-3 0.0554 → 0.0628 (+13.4%).

Under the random split DDC improves MRR@10 by about 12–13%; under the chronological split the gain disappears
(about 0% with a regularized MF, −12% to −20% with the paper's unregularized MF).

## Reproducing the Tmall runs

1. On Kaggle, enable GPU T4 x2 and internet, and add the Tmall buy interactions (`tmall-buy-merged.inter`) as input.
2. Set `SEED` in the notebook and run all. It clones the official DDC repository
   (https://github.com/LingFeng-Liu-AI/DDC), installs `recbole==1.2.0`, and takes about 3–4 hours.

The raw Tmall data (about 7.6 million interactions, 271 MB) is not included in this repository.
