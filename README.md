# IoT Intrusion Detection — Explainable Soft-Voting Tree Ensemble

An **explainable, imbalance-aware multi-class intrusion detection system** for IoT
network traffic (CIC-IoT-2023, 8 attack categories), built on a **4-member
soft-voting tree ensemble** — RandomForest + ExtraTrees + XGBoost + LightGBM —
with SHAP/LIME explainability, a full ensemble ablation, and McNemar significance
testing against deep-learning baselines.

> **Result: macro-F1 = 0.9160** on the held-out test set — the best of all 8
> detectors evaluated, and **~11 macro-F1 points above both deep baselines**.

📓 **[`final-ids.ipynb`](final-ids.ipynb) is the main deliverable** — the complete
pipeline with every output, log line and figure from the run preserved inline.
The same code is also in [`main.py`](main.py) as a runnable script (the notebook
is large, so GitHub's viewer can be slow — `main.py` is the easy read).

---

## The problem

Classify each network-flow feature vector into one of **8 categories**: `Benign`,
`DDoS`, `DoS`, `Mirai`, `Recon`, `Spoofing`, `Web`, `BruteForce`. The dataset's 34
fine-grained classes are rolled up into these 8.

The hard part is **extreme class imbalance** — DDoS dominates, so accuracy is
misleading. The headline metric here is **macro-F1** (equal weight per class),
reported with MCC. The real test is the rare classes: BruteForce, Recon, Spoofing
and Web.

## System design

![System design](figures/system_design.png)

The pipeline: load and dedup the CIC-IoT-2023 CSVs → train-only scaling (no
leakage) → stratified 70/15/15 split → **feature selection by majority vote** of
RF importance + RFE + Mutual Information (25 features kept) → imbalance study
(class-weighted vs SMOTE) → train 5 tree learners + 2 deep baselines → soft-vote
ensemble → ablation, explainability, significance testing.

## Results

| Model | Macro-F1 | Accuracy | MCC |
|---|---|---|---|
| **Soft-vote ensemble (proposed)** | **0.9160** | **0.9917** | **0.9833** |
| BiLSTM | 0.8086 | — | — |
| 1-D CNN + Squeeze-Excitation | 0.8016 | — | — |

Full ensemble metrics: accuracy 0.9917 · macro-F1 0.9160 · macro-precision 0.9223 ·
macro-recall 0.9132 · MCC 0.9833 · ROC-AUC (macro OvR) 0.9992.

The deep baselines reach high raw accuracy but **collapse on the rare classes**,
which is exactly what macro-F1 exposes.

![Ensemble confusion matrix](figures/confusion_ensemble.png)

### Choosing the committee — the ablation

All **5 tree learners are trained** (RF, ExtraTrees, XGBoost, LightGBM, CatBoost),
and because soft voting just averages cached per-class probabilities, **all 26
possible committees are scored with the identical fitted learners, no retraining**.
That makes it a true ablation rather than 26 separate experiments.

| Committee | Macro-F1 | McNemar *p* vs proposed |
|---|---|---|
| **RF + ET + XGB + LGBM (proposed)** | **0.9160** | — |
| RF + XGB + LGBM (drop ExtraTrees) | 0.9157 | 0.72 — not significant, tied |
| RF + ET + XGB + LGBM + CB (all five) | 0.9145 | **0.024 — significantly worse** |
| RF + XGB + LGBM + CB (ET → CB) | 0.9142 | 0.027 — significantly worse |
| XGB + LGBM + CB (boosting only) | 0.9139 | 0.009 — significantly worse |

Three findings drive the final design:

- **CatBoost is trained but deliberately excluded.** Adding it *significantly
  degrades* the vote — it has the lowest precision and its errors overlap
  XGBoost's and LightGBM's, so it adds cost without adding diversity.
- **Bagging diversity matters.** The boosting-only committee is the worst of the
  focus set.
- The 3-member RF+XGB+LGBM is statistically **tied** (p = 0.72) but scores lower
  and rests on a single bagging model, so the balanced **2-bagging + 2-boosting**
  committee is the chosen design.

### Explainability

**Ensemble SHAP via member averaging.** Soft voting is linear and SHAP is
additive, so the mean of the members' SHAP values is a valid attribution for the
ensemble as a whole. Top features: `IAT`, `Number`, `Protocol Type`, `Variance`,
`Magnitude`.

![Ensemble SHAP feature importance](figures/shap_ensemble_bar_feature_importance.png)

**Cross-member agreement.** Pairwise Spearman ρ between the members' importance
rankings averages **ρ = 0.74** — the two boosters agree most (0.93), ExtraTrees is
the outlier (0.67). Evidence that the important features are a property of the
data, not an artifact of any one model.

![SHAP cross-member agreement](figures/shap_agreement_heatmap.png)

**LIME** supplies local, per-alert rationales — what made *this specific flow* get
flagged — which is what an analyst actually needs at triage time.

![LIME explanation for a BruteForce flow](figures/lime_bruteforce.png)

📁 **[`output_images/`](output_images/)** has all 41 figures from the run in order —
EDA and class distributions, the correlation heatmap, feature-importance rankings,
per-model confusion matrices, ROC curves, and the full SHAP set.

## Repository contents

| Path | What |
|---|---|
| `final-ids.ipynb` | The complete pipeline notebook, with all outputs preserved |
| `main.py` | The same code as a runnable script |
| `figures/` | The five headline figures shown above |
| `output_images/` | All 41 figures from the canonical run, in order |
| `requirements.txt` | Python dependencies |

## Running it

The **[CIC-IoT-2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html)**
dataset (UNB CIC) is not redistributed here — download it, then:

```bash
pip install -r requirements.txt
export IOT_DATA_DIR=/path/to/CICIoT2023   # directory containing the CSVs
python main.py
```

Outputs land in `outputs/{tables,figures,models}/`. On Kaggle the data path is
auto-detected from `/kaggle/input` — just attach the dataset and run the notebook.

Two flags at the top of `main.py` control the expensive stages:

```python
RUN_DL_MODELS = True   # train CNN1D / BiLSTM
RUN_XAI       = True   # tree SHAP, ensemble SHAP, agreement report, LIME
```

Both `True` is the full run (~4–5 h on a Kaggle GPU; SHAP over the sklearn forests
is the bottleneck). Both `False` gives ML-only results in ~15–20 min. Everything
else is configured in the `Config` dataclass — 8-class rollup, 70/15/15 split, 25
features, seed 42, GPU for the boosters.

To change the proposed ensemble, edit `ENSEMBLE_MEMBERS`; the vote, the SHAP/LIME
target, the saved model and the comparison table all follow automatically.

## Notes on reproducibility

The seed is fixed at 42 and the split is stratified, but exact digits still depend
on library and GPU versions and on which CSV rows the sampler draws — expect small
drift. All preprocessing is fit on **train only**, so there is no leakage into
validation or test.

## License

No license file yet — default copyright applies until one is added. The
CIC-IoT-2023 dataset carries **its own license from UNB CIC**; check their terms
before redistributing any data.
