# When Popularity Moves

**Does popularity debiasing still work when popularity drifts over time?**
Group 1 · NYCU Big Data Analytics Techniques and Applications, Fall 2026

Recommenders tend to over-recommend popular ("head") items. DDC (KDD 2026) removes popularity bias by learning one
static popularity direction in the embedding space from all training data. This project asks what happens when the
set of popular items changes over time, so that the direction learned from the past is out of date at test time.

## The platform (`docs/`)

A single-page web app that recommends **live in the browser**: it ships the trained embeddings and computes every
top-20 list on the spot (no precomputed lists). Open it on GitHub Pages, or locally:

```bash
python -m http.server 8000 --directory docs
# then open http://localhost:8000
```

(Opening `index.html` directly from disk does not work: the page loads its data with `fetch`.)

| Tab | What it shows |
|---|---|
| **Platform** | One test user, three engines side by side (MF or LightGCN backbone, DDC, Ours = C-TRP). Step through the test period month by month (ML-1M) or week by week (Douban) with ◀ ▶ or Play: Ours recounts recent popularity at every step, MF and DDC stay fixed. ✓ = the user really watched it in that step. |
| **Replay** | The same replay over **all** test users: cumulative hits per engine, and the extra hits over the backbone. Includes TRP with a *frozen* prior, which isolates the effect of refreshing. |
| **Try it yourself** | Pick ≥ 5 titles and a point in time; all engines recommend for you. A new user's vector is approximated by the mean of the picked titles' vectors (labelled as such). |
| **Operator knob** | ρ from 0 to 1: accuracy (NDCG@20) vs. long-tail recall vs. popular share, on the standard test split. |
| **Cost** | Measured in your browser: time to recommend and to refresh the prior; measured offline: time to retrain DDC. |
| **Evidence** | H1 drift of the popularity direction, DDC on Tmall (random vs. chronological split), the 3-seed main table and the generality table. |

Engines: **MF / LightGCN** (backbone, no debiasing) · **DDC** (static geometric debiasing) · **TRP** (ours: backbone
score + λ·σ·recent-popularity prior) · **C-TRP** (ours: TRP + per-user head/tail calibration; ρ = 0 is TRP, ρ = 1
matches the user's own past share of popular titles). The group did not run DDC on Douban with LightGCN, so the
platform shows "not available" there.

### Replay results (all test users, seed 0, Ours at ρ = 0.25)

Computed by `pipeline/replay.py`. Hits = recommended titles the user watched in that step.

| Dataset · backbone | Backbone | DDC | TRP, frozen prior | Ours |
|---|---|---|---|---|
| ML-1M · MF (27 months) | 5,306 | 5,320 | 5,597 | 6,020 |
| ML-1M · LightGCN | 5,348 | 5,011 | 5,595 | 5,936 |
| Douban · MF (72 weeks) | 2,675 | 2,607 | 4,309 | 4,695 |
| Douban · LightGCN | 2,599 | n/a | 4,072 | 4,601 |

DDC ends at or below the backbone (ML-1M MF +14 hits, ML-1M LightGCN −337, Douban MF −68). Refreshing the prior every
step beats keeping it frozen in all four settings. On ML-1M the frozen prior's lead over the backbone almost stops
growing after the first quarter of the test period (MF: +226 → +291 hits) while the refreshed one keeps growing
(+354 → +714); on Douban both leads keep growing and the refreshed one stays ahead (+2,020 vs +1,634 hits with MF).
See the Replay tab, "Extra hits over the backbone".

### Movie posters (TMDB)

MovieLens-1M titles are matched to [TMDB](https://www.themoviedb.org/) by title and release year
(`pipeline/tmdb.py`), which writes TMDB ids and poster paths to `docs/data/ml1m/tmdb.json`; the browser loads the
posters from TMDB's image server. The TMDB token is read from the environment on the machine that runs the script and
is never stored in the repository or the website. Douban has no titles, so its items keep the colour cards.

```powershell
$env:TMDB_READ_TOKEN = '<API Read Access Token from themoviedb.org -> Settings -> API>'
python pipeline/tmdb.py --handoff <path to demo_handoff>
```

This product uses the TMDB API but is not endorsed or certified by TMDB.

## How the numbers were produced (`pipeline/`)

The pipeline reads the group's handoff folder (`data/`, `runs/`, which are not in this repository) and writes
`docs/data/`. It is a numpy port of the functions it needs from `src/`, because the machine it was built on blocks
PyTorch's DLLs (Windows Smart App Control); every ported function names its original in its docstring.

```bash
pip install numpy pandas scipy
python pipeline/export.py --handoff <path to demo_handoff> --check   # verification only
python pipeline/export.py --handoff <path to demo_handoff>           # verify + write docs/data/<ds>/
python pipeline/replay.py --handoff <path to demo_handoff>           # docs/data/<ds>/replay.json
python pipeline/evidence.py                                          # docs/data/evidence.json
```

**Verification.** `export.py --check` recomputes MF, TRP R-G, C-TRP at ρ ∈ {0, .25, .5, .75, 1} and the calibrated
backbone for both datasets and both backbones and compares them with the stored seed-0 results
(`runs/*/result.json`): all 76 values agree to within 3e-6. DDC is re-trained for the stored number of epochs and
agrees to within 0.002 NDCG@20. Two details were needed for an exact match:

- `src/trp.py heads()` sorts with the unstable `np.argsort`, so which items tied at the 20% popularity cut count as
  "head" depends on the NumPy build. `pipeline/find_head_ties.py` recovers the group's choice from the stored metrics
  (`common.HEAD_TIES`).
- The DDC port initialises α, β with numpy's RNG instead of torch's, hence the small DDC differences.

`docs/test.html` checks that the browser engine (`docs/engine.js`) returns exactly the same top-20 lists as the
float64 reference in `export.py` (1,680 lists: 20 users × 3 steps × 2 backbones × 2 datasets × 7 engines).

**Data in `docs/data/`.** Item embeddings, per-step item popularity counts, the 150 sample users already published
in `demo/` (their histories and test interactions), aggregate replay results and the metric tables. No other
user-level data is published.

## Repository layout

| Path | What it is |
|---|---|
| `docs/` | The platform (GitHub Pages serves this folder). |
| `pipeline/` | Offline export, verification and replay (see above). |
| `src/` | The group's experiment code (PyTorch), unchanged. |
| `results/` | The group's result tables and H1 drift files used by the Evidence tab. |
| `demo/` | The earlier Streamlit demo (precomputed lists), kept for reference. |
| `experiments/tmall/` | Re-test of DDC on its own Tmall dataset with the official DDC code, random vs. chronological split. |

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

### Reproducing the Tmall runs

1. On Kaggle, enable GPU T4 x2 and internet, and add the Tmall buy interactions (`tmall-buy-merged.inter`) as input.
2. Set `SEED` in the notebook and run all. It clones the official DDC repository
   (https://github.com/LingFeng-Liu-AI/DDC), installs `recbole==1.2.0`, and takes about 3–4 hours.

The raw Tmall data (about 7.6 million interactions, 271 MB) is not included in this repository.

## The earlier Streamlit demo

```bash
cd demo
pip install -r requirements.txt
streamlit run app.py
```
