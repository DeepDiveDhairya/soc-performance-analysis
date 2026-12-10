# Revision notes
- Removed in-notebook package installation, absolute Mac paths, malformed duplicate model cells and Streamlit UI calls.
- Preserved input datasets, original six features, random seed, 80:20 split, baseline RF and tuning grid.
- Added clear Markdown stages, comparable training CV and held-out metrics for eight regressors, actual-data charts, held-out permutation importance and a model round-trip prediction check.
- Replaced synthetic and hard-coded graphs; documented limitations and benchmark-score provenance.
- Dashboard: corrected feature importance to use held-out data; clarified CV and uncertainty labels. Syntax checked, not runtime-tested (Streamlit unavailable).
- Reproduced baseline R² 0.8826; tuned R² 0.8811 and RMSE 330599.84. The prior RMSE 37850 was not reproduced.
- Original files remain unchanged; local database, empty notebook and original pickle not included. New trained model included locally but ignored by Git.
