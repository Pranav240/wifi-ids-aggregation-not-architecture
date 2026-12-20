# Wi-Fi Intrusion Detection: Context vs. Architecture

Companion code for an ablation study on noise-robust Wi-Fi intrusion detection
using the AWID3 dataset.

> **Correction (December 2026).** The results first published here and in the
> ICCSIT 2026 presentation were inflated by a preprocessing error. Missing
> values were filled with a median computed separately for each attack folder,
> and since the folder is the class label, the filled values hinted at the
> answer. Stage 02 now fills each feature with a single median taken from
> training data only, and every number below comes from re-running all stages
> with that fix. The main conclusion holds; the claim that Random Forest beats
> the Transformer does not. Details are in [Correction notes](#correction-notes).

**Headline finding:** multi-packet aggregation drives noise robustness, not
model architecture and not packet ordering. Given the same 10-packet window,
Random Forest, CNN, LSTM and a tuned Transformer all land within 1.6 points of
each other on noisy data, and no model is reliably better than another.
Scored only on test windows that are not copies of training windows (stage
13), context still helps every model and packet order still does not matter,
but the Transformer falls 2.2–3.8 points behind Random Forest, CNN and LSTM.

---

## Results summary

Noisy-test accuracy, single run (seed 42) on the primary split:

| Model | Single-packet | 10-packet context | 10-packet noisy macro-F1 |
|---|---|---|---|
| Decision Tree | 56.10% | 57.40% | 0.557 |
| XGBoost | 61.38% | 80.88% | 0.775 |
| Random Forest | 67.75% | 85.51% | 0.836 |
| LSTM | 62.64% | 87.35% | 0.873 |
| CNN | 60.57% | **87.78%** | 0.877 |
| Transformer (BBOT-tuned) | — | 82.98% | 0.834 |

Clean-test accuracy is 90.3–91.4% for single packets and 93.3–94.8% with
10-packet context, so the noisy condition is where models separate.

Over 3 model seeds (42, 123, 2024) on the primary split, noisy accuracy is
LSTM 88.12 ± 1.44, CNN 87.85 ± 0.54, Random Forest 85.95 ± 0.34 and
Transformer 84.96 ± 1.37. Across data splits these differences are not
reliable (see [Uncertainty](#uncertainty)).

### Where the robustness actually comes from

Decomposed via mean-pooling (stage 09), Random Forest, noisy test, 3 seeds:

| Representation | Input dim | Noisy accuracy |
|---|---|---|
| Single packet | 18 | 69.25% |
| Mean-pooled window | 18 | 77.62% |
| Flattened window | 180 | 85.95% |

- **+8.4 pts** from aggregation alone (averaging the 10 packets)
- **+8.3 pts** from retaining individual packets beyond their average
- Window-size sweep (W = 1, 2, 5, 10 → 67.7%, 72.9%, 75.9%, 78.7%) rises at
  every step and flattens out, as a noise-averaging account predicts

### Ordering contributes nothing

Shuffling packet order *within* each window (stage 08), noisy accuracy, 3 seeds:

| Model | Ordered | Shuffled | Δ |
|---|---|---|---|
| Random Forest | 85.95% ± 0.34 | 86.18% ± 0.35 | +0.23 |
| Transformer | 84.96% ± 1.51 | 84.98% ± 3.37 | +0.02 |

Neither model changes beyond its seed-to-seed spread. The within/between-window
variance ratio is 0.337 (packets inside a window are ~3× more similar to each
other than windows are to one another), so the +8.3 pts above comes from the
spread of values inside a window, not their order.

### Uncertainty

Each model was trained on 3 data splits (seeds 42, 7, 2718) × 2 model seeds
(42, 123) with the same test noise (stage 10, plus CNN and LSTM under the same
protocol):

| Model | Noisy acc | Model-seed std | Split std |
|---|---|---|---|
| LSTM | 86.59% | 1.40 | 0.56 |
| CNN | 86.43% | 1.17 | 1.15 |
| Random Forest | 85.77% | 0.57 | 0.77 |
| Transformer | 84.99% | 1.40 | 1.18 |

The largest gap between any two models is 1.60 points (LSTM vs Transformer),
which is 1.23× their combined across-split std. Random Forest leads the
Transformer by 0.78 points (0.56× the combined std) and on 2 of 3 splits.
None of these gaps is large enough to call one architecture better.

### LightGBM vs XGBoost (added December 2026)

LightGBM does better on the full noisy test set, but not reliably on test
windows the models have never seen (stage 12). Noisy accuracy with 10-packet
context, 3 data splits × 2 model seeds, mean ± split std:

| Model | All test windows | Macro-F1 | Windows with no copy in training |
|---|---|---|---|
| XGBoost | 81.86% ± 1.04 | 0.790 | 92.74% ± 0.35 |
| LightGBM, same settings | 84.83% ± 0.31 | 0.822 | 93.40% ± 0.59 |
| LightGBM, library defaults | 81.67% ± 0.60 | 0.793 | 91.58% ± 0.30 |

- **The gain is mostly on copied windows.** About 36% of test windows are exact
  copies of a training window, and 86% of LightGBM's extra correct answers are
  on those. The full-set gap (+2.97 points) passes the rule set before the run:
  ahead on all 3 splits and over 2× the combined split std. Without the copies
  the gap is +0.67 points and fails it.
- **It depends on the settings.** With library defaults LightGBM is level with
  XGBoost on all windows and 1.16 points behind on uncopied ones.
- **On clean data there is no reliable difference** (95.19% vs 95.12%).
- **Single packets:** 62.57% vs 61.38% noisy, one run, so no claim is made.

Neither model was tuned. LightGBM uses XGBoost's number of trees, depth and
learning rate. The fill and scaling are refitted on each split's training
windows, so these rows are not directly comparable with the table above.

### Re-scored without copied test windows (added December 2026)

Stage 13 retrains every model exactly as published and scores it again on the
test windows that have no exact copy in training (1,167–1,184 of 1,857 per
split). Every Kr00k and Rogue AP test window is a copy, so these results cover
12 of the 14 classes and do not replace the tables above. Before anything else
ran, Decision Tree, Random Forest and XGBoost reproduced their published noisy
accuracy exactly.

Noisy accuracy, 10-packet context, 3 data splits × 2 model seeds, mean ± split
std:

| Model | All test windows | Without copies | Macro-F1 without copies |
|---|---|---|---|
| Random Forest | 85.93% ± 0.88 | 96.28% ± 0.62 | 0.930 |
| CNN | 88.71% ± 1.78 | 95.94% ± 0.22 | 0.932 |
| LSTM | 88.13% ± 0.50 | 94.63% ± 0.31 | 0.913 |
| LightGBM | 84.83% ± 0.31 | 93.40% ± 0.59 | 0.898 |
| XGBoost | 81.86% ± 1.04 | 92.74% ± 0.35 | 0.882 |
| Transformer (tuned) | 85.24% ± 1.13 | 92.47% ± 0.53 | 0.895 |
| Decision Tree | 60.50% ± 0.57 | 68.88% ± 2.26 | 0.607 |

The four claims, judged by rules fixed before the run:

| Claim | All test windows | Without copies |
|---|---|---|
| 10-packet context helps every model | holds | holds |
| Random Forest gains from averaging, then from individual packets | holds (67.71% → 79.63% → 85.93%) | holds (78.78% → 85.16% → 96.28%) |
| Shuffling packet order costs at most 1 point | fails (Transformer 1.41) | holds (Random Forest 0.10, Transformer −0.05) |
| No model reliably better than another | fails | fails |

- **The Transformer falls behind.** Without copies, Random Forest, CNN and LSTM
  each lead it on all 3 splits, by 2.17–3.81 points, more than 2× the combined
  split std. Its settings were tuned on validation data that contains copies.
- **Copies are the hard windows, not easy ones.** Accuracy rises without them,
  because they are concentrated in classes these 18 features cannot separate.
  One window occurs 1,038 times labelled Kr00k and 557 times labelled
  Disassociation.
- **Individual packets matter more than averaging once copies are removed:**
  +6.38 points from averaging and +11.12 from keeping each packet.
- **Read the verdicts with care.** 21 pairs were compared, so one can pass by
  chance. Neural network runs do not repeat exactly: on all test windows this
  re-run calls LSTM better than the Transformer, while the stage 10 table above
  does not. The 1-point shuffle limit is below the Transformer's seed spread
  (1.59), so the failure on all windows is not decisive either.

---

## Setup

```bash
python -m venv wifi_ids_env

# Windows
.\wifi_ids_env\Scripts\Activate.ps1
# Linux / macOS
source wifi_ids_env/bin/activate

pip install -r requirements.txt
```

### Raw data

Download AWID3 and point the pipeline at the directory containing the 13
per-attack-category folders (`1.Deauth`, `2.Disas`, … each holding multiple
CSV files):

```powershell
$env:WIFI_IDS_RAW_DIR = "D:\awid3_attacks"      # PowerShell
```
```bash
export WIFI_IDS_RAW_DIR=/data/awid3_attacks      # bash
```

Or edit `RAW_DIR` in `config.py`. Verify with:

```bash
python config.py
```

which prints the active configuration and validates it. Note that ~44 GB of
raw captures are needed for stages 01–02; every later stage reads only from
`data/prepared/`.

---

## Pipeline

Run in order. Stages 03–10 depend only on `data/prepared/`, so once 01–02b
have run you can re-run any downstream stage independently.

| Stage | Script | Purpose | Approx. runtime |
|---|---|---|---|
| 01 | `01_select_features.py` | Scans raw captures for attack rows; selects 18 features via missingness/variance filtering, XGBoost importance, and correlation pruning | ~10 min |
| 02 | `02_prepare_data.py` | Session-aware (MAC-grouped) non-overlapping 10-packet windowing, missing-value fill (one train-only median per feature), capped stratified sampling, train/val/test split, scaling | ~20 min |
| 02b | `02b_add_test_noise.py` | Builds the noisy test set using a corruption process deliberately distinct from training augmentation | < 1 min |
| 03 | `03_train_baselines.py` | DT / RF / XGBoost / CNN / LSTM on single packets — the deployment-realistic primary comparison | ~20 min |
| 04 | `04_train_transformer.py` | Optuna (TPE) hyperparameter search, then tuned and default Transformers on windowed input | ~45 min |
| 05 | `05_train_flattened_ablation.py` | Same five baselines given the Transformer's 10-packet context — isolates architecture from context | ~15 min |
| 06 | `06_multiseed_eval.py` | 3 model seeds for the four closest-performing models | ~15 min |
| 07 | `07_generate_figures.py` | Publication figures from saved result CSVs | < 1 min |
| 08 | `08_shuffle_test.py` | **Decisive:** shuffles packet order within windows to test whether ordering matters at all | ~20 min |
| 09 | `09_mean_pooling.py` | Mean-pooling baseline and window-size sweep — decomposes the aggregation effect | ~5 min |
| 10 | `10_split_variance.py` | Re-splits with 3 split seeds to measure split-induced variance | ~15 min |
| 12 | `12_lightgbm_benchmark.py` | LightGBM vs XGBoost on identical terms, with leak checks and a score on test windows that have no copy in training | ~30 min |
| 13 | `13_rescore_without_copies.py` | Retrains every model as published and re-checks the four main claims on test windows that are not copies of training windows; saves every prediction | ~40 min |

Runtimes are for CPU on a typical laptop; TensorFlow is CPU-only on native
Windows.

---

## Outputs

```
data/prepared/          windowed / flattened / single-packet .npz, scaler,
                        label encoder, selected features, config snapshot
data/results/
  baselines/            single-packet results, per-class reports, confusion matrices
  transformer/          Optuna trials, best params, tuned + default results
  flattened_ablation/   context-equalized results
  multiseed/            per-seed raw + mean±std summary
  shuffle_test/         ordered vs shuffled + verdict JSON
  mean_pooling/         representation comparison + window-size sweep
  split_variance/       variance decomposition + gap analysis
  lightgbm_benchmark/   LightGBM vs XGBoost: every run, reports, verdict JSON
  rescore_without_copies/  every run and prediction, claims verdict JSON
figures/                publication PNGs (300 DPI)
```

Every model directory contains per-class classification reports and confusion
matrices, not just aggregate accuracy.

---

## Design decisions worth knowing

**Train and test noise are deliberately different.** Training augmentation uses
Gaussian noise (0.10) and missing values (0.08). Test-time evaluation uses a
higher magnitude (0.25), a higher missing rate (0.15), *and* a sign-flip
corruption absent from training. `config.validate_config()` fails loudly if
these ever converge — evaluating on noise drawn from the training distribution
measures memorisation, not generalisation.

**Windows are non-overlapping and split at the window level.** Overlapping
windows would place near-duplicate samples on both sides of the train/test
boundary.

**Session grouping uses `wlan.sa`**, falling back to `wlan.ta` / `wlan.bssid`,
so a window never spans unrelated device conversations.

**Capture-session artefacts are excluded outright** (hardware clocks, fixed
radio channel/frequency). These can fingerprint which capture file a row came
from rather than encoding attack behaviour.

**Labels are derived from folder names**, not the raw `Label` column, because
the raw data contains casing and spelling drift (`Kr00k` vs `Kr00K`,
`Rogue_AP` vs `RogueAP`) that would otherwise fragment classes.

---
**Missing values are filled without using the label.** About half of all
feature values are blank, because many fields exist only for some protocols.
Each blank is filled with one median per feature, computed from training
windows only. The earlier version used a median per attack folder, which
leaked the class label (see [Correction notes](#correction-notes)).

---

## Known limitations

- **Noise is synthetic and uncalibrated.** The corruption process is not derived
  from measured wireless interference; sign-flipping in particular has no direct
  physical analogue. Claims should be read as robustness to synthetic
  feature-space perturbation, not to characterised RF conditions.
- **Which fields are blank reveals the protocol.** A Random Forest that sees
  *only* which fields are blank reaches 45.93% clean accuracy, against 8.40%
  for always guessing the largest class. It recognises protocol groups (SSDP,
  SSH, Kr00k, Rogue AP) but cannot separate attacks that share a protocol
  (Deauth, Disassociation, (Re)Association, Botnet). Shuffling the blank
  pattern so it carries no class information lowers noisy accuracy by 8–10
  points (Random Forest 85.51% → 77.44%). This is a property of the traffic,
  not of preprocessing, but models partly identify *which protocol is in use*
  rather than malicious behaviour.
- **The split is at window level, not session level.** Windows are built
  within sessions, but windows from the same session can fall in both train
  and test. With 23 sessions for 14 classes, a session-level split is not
  possible on this sample.
- **Many test rows are exact copies of training rows.** On the primary split
  this is 677 of 1,857 ten-packet windows (36.5%) and 8,793 of 18,570 single
  packets (47.4%), including every Kr00k and Rogue AP window and about 90% of
  Deauth and Disassociation. It affects every model in this README. Stages
  12 and 13 also report results without the copies.
- **Two classes share identical windows.** One window occurs 1,038 times as
  Kr00k and 557 times as Disassociation, so no model can tell those apart on
  these features.
- **Features were chosen before the split.** Stage 01 picks the 18 features
  using labelled rows that can later fall in the test set, and ranks them by
  XGBoost importance, which may favour XGBoost.
- **Two thin classes.** Rogue AP (130 windows) and SQL Injection (262) are
  limited by the raw data, not by sampling. Rogue AP has ~20 test windows, so
  its per-class metrics carry wide uncertainty.
- **Split variance is a lower bound.** Stage 10 re-splits the already-windowed,
  already-scaled pool rather than re-running stage 02 per split, so a small
  amount of scaler information crosses splits.
- **Window labels use majority vote**, so windows straddling a normal→attack
  transition are assigned to whichever dominates.
- **Single runs where stated.** The results summary table is one run per
  model; tuned vs default Transformer differ by 0.11 points (82.98% vs
  82.88%), well within run-to-run variation, and on macro-F1 the default is
  slightly ahead (0.843 vs 0.834).

---

## Correction notes

What changed, and why:

| | Before | After |
|---|---|---|
| Missing-value fill | Median per attack folder (= per class) | One median per feature, training data only |
| Clean accuracy | 98.7–99.7% | 90.3–94.8% |
| Random Forest, 10-packet, noisy | 97.74% | 85.51% |
| Transformer (tuned), noisy | 94.88% | 82.98% |
| Gain from 10-packet context (RF, 3 seeds) | +16.0 pts | +16.7 pts |
| RF − Transformer across splits | +3.50 pts (2.4× std, 3 of 3 splits) | +0.78 pts (0.56× std, 2 of 3 splits) |
| Shuffle effect (RF / Transformer) | −0.47 / +1.76 | +0.23 / +0.02 |
| Window sweep W = 1 → 10 | 79.3% → 92.8% | 67.7% → 78.7% |
| Optuna-selected Transformer | 3 layers, 4 heads, d=32, ff=64 | 2 layers, 8 heads, d=64, ff=256 |

Three statements in the original write-up were wrong independently of the fix:

- The results table was labelled "averaged over 3 model seeds" but showed
  single runs (seed 42).
- The variance table was described as 3 model seeds × 3 splits; stage 10 uses
  2 model seeds.
- Normal-class *recall* was said to rise under noise. It falls (Random Forest
  0.974 → 0.929 after the fix, and also in the original results); only
  precision drops sharply (0.974 → 0.564).

The Power BI report in [`powerbi/`](powerbi/) has been rebuilt from the corrected
results.

Unchanged by the fix: adding 10-packet context helps every model, packet
order does not matter, and no architecture is clearly better than the others.
Stage 13 supports the first two on test windows that are not copies of
training windows, but not the third: there the Transformer is behind Random
Forest, CNN and LSTM.

---

## Presentation

Presented orally at the 19th International Conference on Computer Science and Information Technology
(ICCSIT 2026), Paris, France, September 25-27, 2026 (Paper ID ZX1060). The
slides in [`slides/`](slides/) have been updated with the corrected results;
slide 2 of each deck explains the correction.

[![Certificate for Oral Presentation, ICCSIT 2026](docs/ICCSIT_2026_Oral_Presentation_Certificate.png)](docs/ICCSIT_2026_Oral_Presentation_Certificate.pdf)

---

## Citation

If you use this code, please cite the accompanying paper (presented at
ICCSIT 2026, Paris, September 25-27, 2026, Paper ID ZX1060).
