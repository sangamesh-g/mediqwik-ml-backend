# Model architecture

| Task | Input | Output | Local artifact | Runtime |
|---|---|---|---|---|
| Text disease ranking | Symptom2Disease word and character n-grams | Closed-set scores over 24 labels | artifacts/research_model.joblib | Required |
| Archived text baselines | Original symptom representations | 24 disease labels | Ten models under models/ | Offline |
| ED feasibility | NHAMCS ED 2022 demographic, presentation and triage vitals | Immediate/emergent versus other recorded triage | Metrics only | Offline |
| Structured synthetic disease experiment | DDXPlus age, sex and coded evidence | Synthetic pathology | Metrics only | Offline |
| Emergency screening | Text patterns and submitted intensity | Routing and reason codes | app/triage.py | Required |
| DDI lookup | Two normalized ingredient strings | Recorded source severity labels or unknown | artifacts/ddi.sqlite | Optional |
| Medication safety review | Independently reviewed evidence and complete patient context | Candidate and rejection records | Fictional fixtures only | Offline |

The 719 training cases for the runtime model fit word TF-IDF NB and logistic regression, character TF-IDF logistic regression and group-fold calibrated linear SVM. A weighted soft vote uses weights 1, 2, 2, 1. The 12,041,921-byte artifact uses scikit-learn 1.8.0 and joblib 1.5.3. The experiment JSON records exact parameters, label order and model digest.

The original ten files were verified against their committed bytes and version-compatible inference. The original split, training-row assignments and per-model scores were absent. The report lists each filename, size, type, classes and recoverable estimator configuration. [Archived-model inventory](../results/baseline_artifacts.json)

