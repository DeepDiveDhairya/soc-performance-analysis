# Revision notes
- Removed in-notebook package installation, absolute Mac paths, malformed duplicate model cells and Streamlit UI calls.
- Preserved input datasets, original six features, random seed, 80:20 split, baseline RF and tuning grid.
- Added clear Markdown stages, comparable training CV and held-out metrics for eight regressors, actual-data charts, held-out permutation importance and a model round-trip prediction check.
- Replaced synthetic and hard-coded graphs; documented limitations and benchmark-score provenance.
- Dashboard: corrected feature importance to use held-out data; clarified CV and uncertainty labels. Syntax checked during review; local Streamlit execution subsequently confirmed by the author on macOS.
- Reproduced baseline R² 0.8826; tuned R² 0.8811 and RMSE 330599.84. The prior RMSE 37850 was not reproduced.
- Original files remain unchanged; local database, empty notebook and original pickle not included. New trained model included in the published repository.

- Clarified self-directed project status and upstream dataset attribution; documented CC BY-SA 4.0 and MIT third-party notices.

- Refined attribution to distinguish selective TechAPI reuse from the broader personal project; retained applicable upstream licence notices.
