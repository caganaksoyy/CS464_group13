# Who Is Playing? Pianist identification from expressive piano MIDI

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/caganaksoyy/CS464_group13/blob/main/notebooks/01_xgboost_baseline.ipynb) notebook 01 (XGBoost demo)

Given a segment of a classical piano performance in MIDI format, predict which pianist
played it. Many pianists in the dataset recorded the same pieces, so the notes alone
cannot reveal the answer; models must learn expressive style (timing, dynamics,
articulation, pedalling). Test sets contain only compositions never seen in training.

Data: ATEPP v1.2 (Zhang et al., ISMIR 2022), performance MIDI transcribed from audio.

**Status:** Final. Protocol v2, all models, ablations and confound analyses have been run on Colab (notebooks 02-06, saved with their outputs). The final report and presentation summarise the results below.

| Notebook | Phase | What it does |
|---|---|---|
| `00_setup_and_data_audit` | Milestone 1 | data audit: filtering, per-pianist statistics, duplicates |
| `01_xgboost_baseline` | Milestone 2 | progress-report XGBoost demo (protocol v1) |
| `02_protocol_v2_classical` | Final | protocol v2 (frozen splits), majority / logistic regression / XGBoost + search |
| `03_sequence_models` | Final | CNN, LSTM, Transformer, timing-only Transformer (GPU) |
| `03b_cnn_full_training` | Final | CNN trained the full 25 epochs (patience 25) |
| `04_ablations` | Final | feature-group ablations, ten split draws |
| `05_analyses` | Final | album effect, re-release experiment, importance, SHAP |
| `06_ta_feedback` | Final | feature distributions and statistics; LSTM hidden-size x learning-rate grid with loss analysis |

## Repository layout

```
configs/            YAML configs (data, xgb, baselines, sequence, ablations, work_aliases;
                    tiny.yaml = CPU smoke-test overrides)
src/pianist_id/     the library the notebooks import
  paths.py          Drive vs local storage locations
  colab.py          session setup used by every notebook
  pipeline.py       steps shared by notebooks 02-05 (cache, features, frozen splits, runs)
  evaluation.py     segment/performance metrics shared by every model
  analysis.py       confound and interpretation analyses (notebook 05)
  data/             archive extraction, metadata, MIDI parsing, note cache, segments,
                    splits, protocol v2 (canonical works, album groups, frozen splits)
  features/         handcrafted segment features, grouped by musical aspect
  models/           XGBoost, baselines, search; sequence/ = PyTorch CNN, LSTM, Transformer
  utils/            config loading, seeding, run logging
notebooks/          what you run on Colab (orchestration, plots, commentary)
tests/              pytest unit tests + notebook smoke runs on synthetic data
docs/               DATA_NOTES, DECISIONS, COLAB instructions
report/             final report (LaTeX source, figures, PDF)
```

## Running on Colab

See [docs/COLAB.md](docs/COLAB.md) for the one-time setup (optional GitHub token as a
Colab secret, Drive layout; the ATEPP zip is downloaded automatically if it is not on
Drive). Then open a notebook, e.g. with the badge above, and *Run all*.

| Notebook | Purpose | Runtime |
|---|---|---|
| `00_setup_and_data_audit.ipynb` | schema, quality tags, duplicates, per-pianist stats, MIDI properties | CPU, ~2–5 min |
| `01_xgboost_baseline.ipynb` | protocol v1 (progress report): segment features, XGBoost, work-disjoint vs random split, confusion matrix, feature-group importance | CPU, ~15–20 min |
| `02_protocol_v2_classical.ipynb` | protocol v2: note cache, v2 features, frozen work/random/album splits; majority, LogReg, XGBoost, validation-only search, tuned XGBoost | CPU, ~2–2.5 h (resumable) |
| `03_sequence_models.ipynb` | Transformer, CNN (piano roll), LSTM and a timing-only Transformer on the same splits | GPU (T4), ~2–3 h (resumable) |
| `04_ablations.ipynb` | feature-group ablations (content, pedal, velocity, timing only) on work and album splits; split-draw variance over ten work splits | CPU, ~1.5 h (resumable) |
| `05_analyses.ipynb` | final tables, album effect, album-date decades, re-release confound, Richter vs Schiff, permutation importance, SHAP | CPU, ~10–15 min |

## Local development (CPU)

```bash
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt -e .
.venv\Scripts\python -m pytest -q
```

The tests build a synthetic ATEPP-like archive (3 fake pianists with deliberately
different styles) and run every notebook top to bottom in tiny mode
(`pytest -m "not slow"` skips the notebook runs).

## Results

Final runs on Colab (protocol v2, commit `c8b56f9`; run folders `results/v2/baselines/20261213-225321`, `sequence_summary/20261214-095744`, `ablations/20261214-150130`, `analyses/20261214-172834`; after the TA feedback `sequence_summary/20261216-000310` (CNN, 25 epochs) and `ta_feedback/20261216-055117` (notebook 06)).
Performance-level metrics on the test set, mean ± std over seeds 0/1/2. A performance's pianist is the class with the highest mean segment log-probability.

### Main result: unseen compositions (work-disjoint split)

| Model | N=5 acc | N=5 macro-F1 | N=5 seg. acc | N=10 acc | N=10 macro-F1 |
|---|---|---|---|---|---|
| Majority class | 0.338 ± 0.056 | 0.101 ± 0.013 | 0.294 ± 0.029 | 0.175 ± 0.009 | 0.030 ± 0.001 |
| Logistic regression | 0.665 ± 0.032 | 0.649 ± 0.022 | 0.513 ± 0.043 | 0.561 ± 0.045 | 0.543 ± 0.031 |
| XGBoost (progress-report params) | 0.807 ± 0.046 | 0.799 ± 0.036 | 0.604 ± 0.055 | 0.733 ± 0.017 | 0.718 ± 0.008 |
| **XGBoost (tuned)** | **0.814 ± 0.049** | **0.808 ± 0.043** | **0.607 ± 0.050** | **0.743 ± 0.017** | **0.726 ± 0.005** |
| CNN (piano roll, full 25 epochs) | 0.793 ± 0.045 | 0.784 ± 0.039 | 0.591 ± 0.050 | – | – |
| CNN (piano roll, patience 5) | 0.751 ± 0.010 | 0.731 ± 0.007 | 0.574 ± 0.043 | – | – |
| LSTM (tuned: hidden 128, lr 3e-3) | 0.759 ± 0.032 | 0.747 ± 0.027 | 0.561 ± 0.039 | – | – |
| LSTM (first run: hidden 128, lr 1e-3) | 0.735 ± 0.030 | 0.720 ± 0.028 | 0.537 ± 0.036 | – | – |
| Transformer | 0.634 ± 0.082 | 0.617 ± 0.086 | 0.456 ± 0.042 | – | – |
| Transformer (timing only) | 0.540 ± 0.067 | 0.524 ± 0.047 | 0.389 ± 0.032 | – | – |

Chance is 0.20 (N=5) and 0.10 (N=10). Sequence models were run for N=5 on the work split only.
Over ten work-disjoint split draws (seeds 0-9) tuned XGBoost reaches 0.790 ± 0.038 (N=5, range 0.740-0.849) and 0.720 ± 0.043 (N=10).

![Model comparison, N=5, work-disjoint](docs/figures/final/models_n5.png)

![Ten work-disjoint split draws](docs/figures/final/draws.png)

### Neural model tuning and loss analysis (notebook 06, notebook 03b)

LSTM, validation performance macro-F1 (seed 0, N=5, work split):

| hidden \ lr | 3e-4 | 1e-3 | 3e-3 |
|---|---|---|---|
| 32 | 0.526 | 0.674 | 0.745 |
| 64 | 0.606 | 0.734 | 0.728 |
| 128 | 0.624 | 0.746 | **0.760** |

- The learning rate matters more than the hidden size; a smaller hidden state did not help. The tuned LSTM improves the test accuracy from 0.735 to 0.759.
- With larger capacity or learning rate the validation loss reaches its minimum after 2-4 epochs and then rises while the training loss keeps falling (hidden 128, lr 1e-3: 0.01 vs 2.94), i.e. the network memorises. Validation F1 still creeps up as the model becomes over-confident, so early stopping uses F1, not loss.
- The CNN's validation F1 fluctuates strongly between epochs, so patience 5 stopped it early; trained for all 25 epochs (best validation epoch kept) it reaches 0.793, 2 points below tuned XGBoost.

![LSTM loss curves](docs/figures/final/lstm_loss_curves.png)

### Feature distributions (notebook 06)

Kruskal-Wallis test across the five pianists on performance means, effect size epsilon²: asynchrony separates the pianists most (mean 0.15; melody lead alone 0.25), then pedal (0.07), content and dynamics (0.05); timing least (0.02). No single feature identifies a pianist. Several features are nearly redundant (vel_mean vs vel_p50, Spearman 0.99), which is why importance is measured per group.

![Feature separation](docs/figures/final/feature_separation.png)
![Feature distributions per pianist](docs/figures/final/feature_boxplots.png)

### Leakage: random vs work vs album split (tuned XGBoost, accuracy)

| N | Random | Work-disjoint | Album-disjoint |
|---|---|---|---|
| 5 | 0.851 ± 0.005 | 0.814 ± 0.049 | 0.555 ± 0.033 |
| 10 | 0.799 ± 0.012 | 0.743 ± 0.017 | 0.548 ± 0.013 |

![Tuned XGBoost on the three splits](docs/figures/final/splits.png)

In the work-disjoint test sets 90.5 % of the performances come from an album group that is also in training; they are recognised 82.8 % of the time, against 68.1 % for albums unseen in training (difference 14.7 points, 95 % bootstrap CI 7.3-22.1). CNN and Transformer show the same gap.

![Album seen vs unseen in training](docs/figures/final/album_effect.png)

### Feature-group ablations (tuned XGBoost, N=5, macro-F1)

| Features | Work | Album |
|---|---|---|
| all 43 | 0.808 | 0.546 |
| no content | 0.790 | 0.551 |
| content only | 0.313 | 0.287 |
| no pedal | 0.733 | 0.491 |
| no velocity | 0.714 | 0.505 |
| no pedal, no velocity | 0.594 | 0.466 |
| timing only | 0.577 | 0.489 |

![Feature-group ablations](docs/figures/final/ablations.png)

### Findings

- Pianists can be identified on unseen compositions well above chance (0.81 for N=5, 0.74 for N=10); XGBoost on handcrafted features beats the CNN, LSTM and Transformer at this data size, also after tuning the networks (best network: CNN, 0.793).
- Part of the accuracy comes from the recording: on unseen albums accuracy drops to 0.55. In 736 re-released copies of the same recording, pedal and velocity features change with the copy while timing features do not (median between-copy / between-performance variance: pedal 0.096, timing 0.001).
- A genuine style signal remains: timing and articulation alone reach 0.58 (work) and 0.49 (album) macro-F1.
- Richter is the hardest pianist (varied, often live recordings); Schiff is the easiest on the work split (F1 0.92) but drops most on unseen albums (0.45).

### More figures

| Recording sensitivity (re-release pairs) | Grouped permutation importance |
|---|---|
| ![](docs/figures/final/recording_sensitivity.png) | ![](docs/figures/final/permutation_importance.png) |

| SHAP per feature group and pianist | Sequence-model training curves |
|---|---|
| ![](docs/figures/final/shap_groups.png) | ![](docs/figures/final/training_curves.png) |

### Progress report (protocol v1, notebook 01)

XGBoost on handcrafted features, run folder `results/xgb_baseline/20261123-172958`, commit `6ea1b34`. These numbers are superseded by the final results above.

| N | Split | Perf. acc | Macro-F1 | Seg. acc |
|---|---|---|---|---|
| 5 | work-disjoint | 0.755 ± 0.032 | 0.761 ± 0.018 | 0.568 ± 0.017 |
| 5 | random | 0.847 ± 0.010 | 0.845 ± 0.010 | 0.672 ± 0.010 |
| 10 | work-disjoint | 0.649 ± 0.022 | 0.638 ± 0.025 | 0.434 ± 0.021 |
| 10 | random | 0.789 ± 0.013 | 0.769 ± 0.019 | 0.544 ± 0.014 |

## Citation

Zhang, H., Tang, J., Rafee, S. R. M., Dixon, S., & Fazekas, G. (2022). ATEPP: A Dataset
of Automatically Transcribed Expressive Piano Performance. *Proceedings of the 23rd
International Society for Music Information Retrieval Conference (ISMIR).*
Dataset license: CC BY 4.0.
