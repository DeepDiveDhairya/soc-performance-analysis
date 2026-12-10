# OnePlus & SoC Performance Analytics

GTU internship capstone | Dhairya Joshi | Rubixe data science internship

A Python regression and interactive analytics project exploring the relationship between mobile processor specifications and AnTuTu scores. The Streamlit dashboard includes hardware analytics, OnePlus catalogue insights, model evaluation and hypothetical predictions.

## Quick start

Tested notebook environment: Python 3.13.5, scikit-learn 1.8.0. Python 3.13 is recommended for reproducing the pinned environment. Streamlit runtime has not been tested here.

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute --inplace notebook.ipynb --ExecutePreprocessor.timeout=600
streamlit run app.py
```

Run from the repository root. The notebook regenerates figures, CSV metrics and `model/soc_pipeline.pkl`. Only load pickle/joblib artifacts you trust. The generated model is excluded from Git by default; the app has a training fallback.

## Dataset and methodology

- 2,117 SoCs; 184 labelled with AnTuTu; 593 OnePlus catalogue rows.
- Six features: process node, CPU clock, GPU cores, GPU clock, release year and manufacturer.
- Original random 80:20 split (147 train / 37 test, seed 42); median imputation, standardisation and one-hot encoding fitted inside pipelines.
- Eight model variants evaluated. Five-fold training CV; original three-fold Random Forest grid search. The tuned-model CV uses already-selected parameters and is optimistic (not nested). Selection between RF variants is based on training CV, not test performance.

## Reproduced results

| Model | Held-out R² | MAE | RMSE |
|---|---:|---:|---:|
| Random Forest | 0.8826 | 195487 | 328495 |
| Random Forest (tuned, exported) | 0.8811 | 193712 | 330600 |
| Extra Trees | 0.8601 | 201852 | 358559 |

See `results/model_metrics.csv` for all eight models. The tuned RF uses 100 trees, max depth 10 and min samples split 2. Its training CV mean R² is 0.8484; Extra Trees has the highest training CV mean (0.9219) but the project retains its original Random Forest focus.

![Observed feature correlations](figures/day10_heatmap.png)
![Held-out predictions](figures/actual_vs_predicted.png)
![Permutation importance](figures/day14_feature_importance.png)

## Limitations

The labelled sample is small; GPU fields are frequently missing. Random splits are not chronological validation, and the original split was previously examined. Correlations and what-if predictions are not causal. The dashboard's fixed-parameter full-data CV is distinct from notebook training-only CV, and its error range is not a calibrated prediction interval. No claim of production readiness or official OnePlus affiliation is made.

## Repository layout

- `notebook.ipynb`: executed, corrected analysis
- `app.py`: original dashboard with evaluation-label corrections
- `build_dataset.py`: original source-data conversion script
- `data/`: supplied CSVs and provenance notes
- `figures/`: ten data-derived charts
- `results/`: measured metrics, test predictions, correlations, importance and what-if predictions

## Attribution and publication

Data source: [GetTechAPI/TechAPI](https://github.com/GetTechAPI/TechAPI). See `data/README.md`. Confirm upstream licence, attribution, and internship publication permission before pushing to a public repository. No new source-code licence is assigned without the author's approval.
