# RecLab: an open benchmark for recommendation algorithms

Group 1 · NYCU Big Data Analytics Techniques and Applications, Fall 2026

RecLab lets anyone test a top-N recommendation algorithm (from a paper, or for their own product) under **fixed,
published rules**: the same split, full ranking over all items, the metrics the literature uses, significance tests
against tuned baselines, and a report of where the algorithm is strong and where it fails. Everything runs in the
browser: datasets and results never leave the user's machine.

It grew out of our course project, *When Popularity Moves*: under a time-based split, popularity drifts, and a
popularity-debiasing method that wins under a random split (DDC, KDD 2026) loses its advantage. Results depend on the
protocol, so a fair comparison needs a fixed one. The project is now the platform's case study.

## Using the platform (`docs/`)

GitHub Pages serves `docs/`. Locally:

```bash
python -m http.server 8000 --directory docs     # then open http://localhost:8000
```

**Languages**: English and Traditional Chinese (globe menu in the top bar; the browser language picks the default and the
choice is remembered). Fixed text is translated in `docs/i18n.js`; the lab engine itself stays English.

**New users**: the site opens with a short interactive tour on the first visit (restart it with *Tour* in the top bar), and
**Getting started** is the user manual: three paths (browse results, run a built-in baseline, evaluate your own model),
the submission checklist, how to read the report, and every error message with its fix.

**Public site**: Overview · Benchmarks (tracks, data profile, popularity drift) · Leaderboard (reference runs, sortable,
95% bootstrap intervals) · Metrics & protocol (every definition with its source).

**Workspace** (local to the browser):

1. **Data**: drop `ml-1m.zip` / `ml-100k.zip` as downloaded from GroupLens, `ratings.dat`, `u.data`, any CSV with user,
   item and timestamp columns, or pre-split `train.csv` + `valid.csv` + `test.csv`. The page applies the protocol and
   shows a SHA-256 checksum of the split; a split with the same sizes as a reference track is compared user by user
   with that track's reference runs.
2. **Run / submit**: run a built-in baseline in the browser, or upload your own lists (`user,item,rank`, original ids)
   with a short description, hyper-parameters, training time and whether you tuned on valid only.
3. **Runs**: your runs (IndexedDB, this browser only) next to the reference runs; export / import as JSON.
4. **Report**: metrics with confidence intervals; paired t-test or Wilcoxon against every reference run with Holm
   correction; measured strengths and weaknesses (fixed rules, each with its numbers and p-value); accuracy vs.
   popularity-bias trade-off with the Pareto front; results by user activity and taste profile; exposure by item
   popularity decile; accuracy over the test period; export to Markdown / CSV.
5. **Inspector**: per-user view of the profile, test interactions and each run's list.

### Protocols

| | Rule |
|---|---|
| **A** (official) | Drop duplicate (user, item) keeping the earliest; iterative 10-core; train ≤ 80% timestamp quantile < valid ≤ 90% quantile < test; valid/test keep users and items seen in train. Tune on train→valid, refit on train+valid, mask the user's train+valid items, rank all items. Same rules as the project's `src/prep.py`. |
| **B** | Same filtering, seeded shuffle (mulberry32, seed 2020), 80/10/10 by position. For comparison with papers that split randomly; future interactions leak into training. |
| **C** | Same filtering; per user in time order (ties keep file order) the last interaction is test, the one before valid, the rest train. The usual protocol of sequential-recommendation papers; users are cut at different times, so other users' later interactions can be in training. |

### Metrics (only standard ones, each with its source)

Accuracy: Recall, Precision, NDCG (binary relevance, IDCG over min(|T|, K)), MRR, MAP, HR · Popularity bias: ARP,
APLT, ACLT (Abdollahpouri, Burke & Mobasher, FLAIRS 2019; long tail = items outside the 80%-of-interactions short
head), Gini of exposure · Beyond accuracy: item Coverage (Adomavicius & Kwon 2012), Novelty and Personalization
(Zhou et al., PNAS 2010) · Fairness: PopRSP and PopREO (ranking-based statistical parity and equal opportunity of
Zhu, Wang & Caverlee, SIGIR 2020, over the short-head and long-tail groups, as in Elliot), UGF (Li et al., WWW 2021:
NDCG gap between the top 5% of users by training interactions and the rest). K = 10, 20, 50. The project's own diagnostics (TailRecall, HeadGap) appear only on the
Case study page.

### Built-in baselines

Random, MostPop, RecentPop, ItemKNN (cosine with shrink), iALS (Hu et al. 2008), EASE (Steck 2019; up to 5,000 items),
and the xQuAD popularity re-ranker, binary and smooth (Abdollahpouri et al. 2019), on top of the best personalised
baseline. Reference runs are tuned on valid by NDCG@20 over the grids in `docs/lab/algos.js`; the chosen values and
every grid point's valid score are stored in `docs/data/tracks/<track>/track.json`. The re-rankers take the top 1,000
candidates and are reported at λ = 0.5, 0.75 and 0.9: λ is a trade-off, not tuned on accuracy.

## Python helper: `reclab.py`

One file, numpy and pandas only; same protocol and metrics as the web engine.

```bash
python reclab.py split ratings.dat --format ml-1m --protocol A --out split_ml1m_A   # prints stats and checksum
python reclab.py evaluate split_ml1m_A my_recs.csv
```

## Building and verifying (`pipeline/`)

The web engine (`docs/lab/*.js`) is plain ES modules; Node runs the same files offline.

```bash
node pipeline/lab_test.mjs                          # unit tests: every metric on hand-computed cases, statistics vs scipy, submission checks
python pipeline/group_lists.py --handoff <dir>      # the project's lists as submission files (needs data/ and runs/)
node pipeline/lab_build.mjs --check                 # engine gate: JS engine vs the project's Python metrics
node pipeline/lab_build.mjs --refs ml-1m.A douban.A # tune and run the reference baselines, write docs/data/tracks/
node pipeline/lab_build.mjs --repro --datasets <dir with ml-1m/ratings.dat>   # protocol A on the raw file = project split
python pipeline/lab_crosscheck.py --node <node>     # reclab.py vs the JS engine
```

**Engine gate.** The project's 23 seed-0 lists (MF, LightGCN, DDC, TRP, C-TRP on ML-1M and Douban), scored by the JS
engine, reproduce the Python metrics of `pipeline/export.py` (which reproduce `runs/*/result.json`) to within 5e-7.

**Data published in `docs/data/tracks/`.** Aggregate metrics, per-user metric values indexed by position only (no
user or item ids, no interactions), item-popularity curves and drift statistics. Raw data is never redistributed:
MovieLens must be downloaded from GroupLens. The Douban track is internal until the group confirms its source and
licence.

`pipeline/export.py` and `pipeline/common.py` are the numpy port of the project's `src/` code (the build machine blocks
PyTorch's DLLs) used by the engine gate; `export.py --check` ties them to the stored results (76 values within 3e-6).

## Repository layout

| Path | What it is |
|---|---|
| `docs/` | The platform (GitHub Pages). `docs/lab/` is the engine shared with Node. |
| `reclab.py` | Python helper (split, evaluate, write submissions). |
| `pipeline/` | Reference build, gates and tests. |
| `src/`, `results/` | The course project's experiment code (PyTorch) and result tables, unchanged. |
| `experiments/tmall/` | DDC re-tested on its own Tmall data with the official code, random vs. chronological split. |
| `demo/` | The first Streamlit demo, kept for reference. |

## Case study: DDC on Tmall, random vs. chronological split

Dataset `tmall-buy-merged`, 10-core, 80/10/10 split, full ranking, MF backbone, MRR@10 on test. "No reg." is the
paper's baseline setting; "reg 1e-3" adds L2 regularisation to MF.

| Split | MF setting | Seed | MF | DDC | Change |
|---|---|---|---|---|---|
| Chronological | No reg. | 1 | 0.0365 | 0.0321 | −12.1% |
| Chronological | No reg. | 2 | 0.0351 | 0.0291 | −17.1% |
| Chronological | reg 1e-3 | 1 | 0.0353 | 0.0358 | +1.4% |
| Chronological | reg 1e-3 | 2 | 0.0346 | 0.0344 | −0.6% |

Seed 2020 (values as printed by the notebook; result files not included): chronological no reg. 0.0353 → 0.0283
(−19.8%), reg 1e-3 0.0348 → 0.0352 (+1.1%); random split no reg. 0.0595 → 0.0666 (+11.9%; the DDC paper reports about
+13%), reg 1e-3 0.0554 → 0.0628 (+13.4%). To reproduce: on Kaggle (GPU T4 ×2, internet on) add
`tmall-buy-merged.inter` as input, set `SEED` in `experiments/tmall/tmall_extra_seeds.ipynb` and run all (about 3–4
hours; it clones https://github.com/LingFeng-Liu-AI/DDC and installs `recbole==1.2.0`).
