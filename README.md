# CarePulse 30-Day Readmission: Team CleverCloves (DurEAdan)
Capital Youth Expo 2026 · Competition 06 · Applied AI/ML Challenge

## Contents
| Path | Description |
|---|---|
| `solution.ipynb` | Full reproducible pipeline: EDA, clinical feature engineering, stratified 5-fold CV, HistGradientBoosting (3 seeds) + spline logistic regression blend, OOF threshold tuning, submission, dashboards |
| `submission.csv` / `predictions.csv` | Final predictions: 2,400 rows, columns `id`, `readmitted_30d` (binary) |
| `figures/` | EDA and results dashboards, experiment table |
| `dashboard/` | Interactive Streamlit dashboard (loads precomputed results, so no retraining) |

## Results (stratified 5-fold out-of-fold)
| Metric | Value |
|---|---|
| Macro F1 | 0.7891 (all-zeros baseline 0.4527) |
| ROC-AUC | 0.9020 |
| Decision threshold | 0.345 |
| Fold Macro F1 | 0.772 – 0.809 |

## Reproduce
Place `train.csv`, `test.csv` and `sample_submission.csv` in this folder, then:
```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute solution.ipynb     # or open it and Run All (~2–4 min, CPU)
```
No external data, no pretrained models, no LLM API calls.

## Dashboard
```
cd dashboard
streamlit run app.py
```
Pages: Overview, Patient Population, Risk Factors, Model Performance, Patient Risk Lookup, Discharge Cohort.
