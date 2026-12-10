# OnePlus & SoC Performance Analytics

**SoC Intelligence** · Machine learning & hardware analytics portfolio · Dhairya Joshi

A self-directed machine learning portfolio project, developed with AI-assisted development and selective reuse of third-party hardware data and code. It was not commissioned or supplied by Rubixe.

A Python regression and interactive analytics project exploring the relationship between mobile processor specifications and AnTuTu scores. The Streamlit dashboard includes hardware analytics, OnePlus catalogue insights, model evaluation and hypothetical predictions.

## Dashboard preview

[Browse all 16 dashboard screenshots](screenshots/README.md).

### Performance Overview

Benchmark totals, AnTuTu scores by release year, and manufacturer averages.

[![Release-year trends](screenshots/overview.png)](screenshots/overview.png)

### Hardware Analytics

Filter by manufacturer, release year and process node.

[![Hardware filters and benchmarks](screenshots/hardware_analytics.png)](screenshots/hardware_analytics.png)

### OnePlus Insights

Catalogue coverage, median RAM and median battery capacity.

[![OnePlus dashboard](screenshots/oneplus_insights.png)](screenshots/oneplus_insights.png)

### Model Lab

Hold-out and cross-validation metrics, model comparison and permutation importance.

[![Model evaluation and feature importance](screenshots/model_lab.png)](screenshots/model_lab.png)

### ML Prediction

Predicted score, empirical error range and comparison with existing chips.

[![Estimated benchmark](screenshots/ml_prediction.png)](screenshots/ml_prediction.png)

## Quick start

```bash
git clone https://github.com/DeepDiveDhairya/soc-performance-analysis.git
cd soc-performance-analysis
```


Tested notebook environment: Python 3.13.5, scikit-learn 1.8.0. Python 3.13 is recommended for reproducing the pinned environment. Local Streamlit execution has been confirmed by the author on macOS. No hosted dashboard is provided.

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute --inplace notebook.ipynb --ExecutePreprocessor.timeout=600
streamlit run app.py
```

Run from the repository root. The notebook regenerates figures, CSV metrics and `model/soc_pipeline.pkl`. Only load pickle/joblib artifacts you trust. A trained pipeline is included in `model/`; the app also has a training fallback.

## Dashboard features

- Overview: benchmark KPIs and generational trends.
- Hardware Analytics: manufacturer, process node and release-year filters.
- OnePlus Insights: phone specifications and chipset comparisons.
- Model Lab: evaluation metrics, predictions and feature importance.
- ML Prediction: configurable hardware inputs and what-if analysis.
- Dataset: inspect and download source tables.

## Architecture

```mermaid
flowchart TD
    A[TechAPI hardware JSON] --> B[build_dataset.py]
    B --> C[SoC and OnePlus CSVs]
    C --> D[EDA and labelled SoC selection]
    D --> E[Train-test split]
    E --> F[Imputation, scaling and encoding]
    F --> G[Regression and GridSearchCV]
    G --> H[Evaluation and charts]
    G --> I[Saved Random Forest pipeline]
    C --> J[Streamlit dashboard]
    I --> J
```

## Dataset and methodology

- 2,117 SoCs; 184 labelled with AnTuTu; 593 OnePlus catalogue rows.
- Six features: process node, CPU clock, GPU cores, GPU clock, release year and manufacturer.
- Original random 80:20 split (147 train / 37 test, seed 42); median imputation, standardisation and one-hot encoding fitted inside pipelines.
- Eight model variants evaluated. Five-fold training CV; original three-fold Random Forest grid search. The tuned-model CV uses already-selected parameters and is optimistic (not nested). Selection between RF variants is based on training CV, not test performance.

## Reproduced results

| Model | Held-out R² | MAE | RMSE |
|---|---:|---:|---:|
| Random Forest | 0.8826 | 195,487 | 328,495 |
| Random Forest (tuned) | 0.8811 | 193,712 | 330,600 |
| Decision Tree | 0.8685 | 211,527 | 347,659 |
| XGBoost | 0.8639 | 200,196 | 353,608 |
| Extra Trees | 0.8601 | 201,852 | 358,559 |
| Linear Regression | 0.8579 | 245,287 | 361,406 |
| Gradient Boosting | 0.8574 | 210,674 | 361,982 |
| Ridge | 0.8541 | 245,400 | 366,117 |

See `results/model_metrics.csv` for all eight models. The tuned RF uses 100 trees, max depth 10 and min samples split 2. Its training CV mean R² is 0.8484; Extra Trees has the highest training CV mean (0.9219) but the project retains its original Random Forest focus.

## Analytical visualisations

![Model comparison](figures/day13_model_comparison.png)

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

## Data source, attribution and licensing

**Data from [TechAPI](https://github.com/GetTechAPI/TechAPI)** ([source dataset](https://github.com/GetTechAPI/TechAPI/tree/develop/data)). The upstream hardware dataset is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). TechAPI-derived data and adaptations remain subject to CC BY-SA 4.0, including applicable share-alike requirements for adapted datasets; see [data provenance and modifications](data/README.md). The historical source revision is not recorded.

TechAPI software is separately licensed under MIT. Any reused upstream software retains its original copyright and licence notices; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Only selected portions of the project reuse TechAPI material, according to the developer; the exact code and data boundaries have not been independently established. No new project-wide source-code licence is granted here.

This personal portfolio project is not officially affiliated with OnePlus, TechAPI or Rubixe.
