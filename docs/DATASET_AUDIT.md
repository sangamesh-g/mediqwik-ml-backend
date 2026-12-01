# Dataset audit

Machine-readable counts, hashes, missingness, schemas and archive member lists are in [dataset_audit.json](../results/dataset_audit.json). The audit streams source files and avoids extracting unknown archives into the workspace.

| Resource | Use and limitations |
|---|---|
| Symptom2Disease | 1,200 English texts across 24 classes, 50 per class, with 47 exact repeated texts. Grouping connects records by token-set similarity. Residual paraphrase and author-template leakage remain possible. The exact release's redistribution terms need review. |
| DDXPlus English v2 | 49 pathology definitions and 223 evidence definitions. Structured synthetic presentations, separate release splits and generator-derived differential labels. Do not join rows with free text or use the supplied differential as model input. |
| NHAMCS ED 2022 | CDC public-use Stata file, 16,025 visits. Of these, 10,207 have triage codes 1–5. Negative and nontriaged codes are excluded from the study. Hospital triage and home urgency differ in setting, inputs and labels. |
| Zenodo 6054093 | CC BY 4.0 workbooks with app-level result coding and a reference urgency category. Useful for historical comparisons. Reusing cases as inputs requires confirmed vignette text, provenance and adjudication. |
| DDInter 2.0 | Local B/R CSVs and official A/D/H/L/P/V downloads, with ingredient names, IDs and severity. Partial lookup coverage and source labeling are preserved. |
| openFDA sample | Five U.S. labels. Suitable for provenance and label-field inspection. No validated patient-context and India-specific links. |
| SIDER2 | Local compounds, indications, effects and processed derivative. Confirm upstream terms and data mapping before indexing or redistributing. |
| TWOSIDES and DrugBank derivative | TWOSIDES compressed research copies and DrugBank-derived CSVs. Keep private pending upstream authorization and extraction audit. No ingestion. |
| LHS, Synthea and nSIDES | LHS is a synthetic sample archive. The Synthea path has a Java source file, and the nSIDES path holds release notes. No independent clinical labels for this pipeline. |

CDC field and provenance details are in the 2022 documentation. [CDC public-use sources](https://www.cdc.gov/nchs/nhamcs/documentation/index.html) · [DDXPlus](https://doi.org/10.6084/m9.figshare.22687585.v2) · [Zenodo](https://zenodo.org/records/6054093)


DDXPlus archive counts were 1,025,602 training, 132,448 validation and 134,529 test cases. Exact duplicate estimates across all six fields within each file were 10,162, 75 and 101 respectively.
