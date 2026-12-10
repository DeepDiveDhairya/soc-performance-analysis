# Data provenance and licence

Selected third-party material: **Data from [TechAPI](https://github.com/GetTechAPI/TechAPI)**, sourced from its [develop/data directory](https://github.com/GetTechAPI/TechAPI/tree/develop/data). The exact historical source revision is not recorded.

The upstream [data licence](https://github.com/GetTechAPI/TechAPI/blob/develop/data/LICENSE.md) specifies [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/). TechAPI-derived portions and adaptations are distributed under CC BY-SA 4.0, including applicable share-alike requirements for adapted datasets. The project uses selected upstream material rather than the entire TechAPI dataset. Exact record-level source boundaries and rights in any other material have not been independently verified.

## Adaptations

The `build_dataset.py` script flattens JSON records into CSV, selects hardware fields, extracts maximum CPU clock and release year, and deduplicates OnePlus variants by base model after sorting by RAM. These are derived datasets, not independently measured benchmarks. Original records include source references; consult the upstream dataset for record-level provenance. The exact historical source revision remains unverified.

- `soc_all.csv`: 2,117 processor records; 184 observed AnTuTu scores.
- `oneplus_phones.csv`: 593 phone catalogue records.

Only the labelled SoC subset is used for supervised regression. Missing predictor values are imputed within training folds. Phone records are joined to SoC scores for exploratory analysis only.

Images and logos linked by TechAPI retain their individual licences and are not covered by the data licence. See [third-party notices](../THIRD_PARTY_NOTICES.md) for upstream software terms.
