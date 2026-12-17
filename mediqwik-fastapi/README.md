# Mediqwik research API

One FastAPI app serves the original Django-compatible API, V2 disease reference search, V3 patient-case retrieval, and V4 multi-label cosine classification. Disease candidates, urgency scores, and medication label matches are experimental. Similarity scores, reranker logits, and fused ranks do not represent diagnostic probabilities. The evaluations below do not establish clinical validation.

## Run locally

From `mediqwik-fastapi/` with Python 3.14:

```sh
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Open the [combined Swagger UI](http://127.0.0.1:8000/docs) or the [V2-only Swagger UI](http://127.0.0.1:8000/v2/docs). For an assessment, submit JSON such as:

```json
{"symptoms": "I have had a mild headache since morning.", "medical_history": []}
```

| Version | Routes | Code |
| --- | --- | --- |
| V1 | `GET /health`, `GET /conditions`, `POST /predict`, `POST /assess` | [v1.py](v1.py) |
| V2 | `GET /v2/health`, `GET /v2/conditions`, `POST /v2/predict`, `POST /v2/assess`, `POST /v2/medicine-lookup`, `GET /v2/medicine-labels` | [v2/](v2/) |
| V3 | `GET /v3/health`, `POST /v3/predict`, `POST /v3/assess` | [v3/](v3/) |
| V4 | `GET /v4/health`, `POST /v4/predict`, `POST /v4/assess` | [v4/](v4/) |

[main.py](main.py) loads the shared state and mounts all four versions. [shared/](shared/) contains inference and data paths. [data/](data/) contains datasets, label snapshots, trained artifacts, vector archives, Qdrant collections, and evaluation reports.

## How each request flows

### V1 · Original API

1. MiniLM embeds the English symptom description as a normalized 384-dimensional vector.
2. The multi-prototype cosine classifier compares that vector with six learned centroids per condition. The highest cosine similarity per label determines its rank. `/predict` returns the top labels from 22 supported conditions. The output can contain multiple ranked labels. Each training row has one reference diagnosis.
3. `/assess` also ranks four urgency labels using a separate six-prototype-per-class artifact. It retrieves OTC product labels by comparing symptom embeddings with label indications. Medical history is used to match warning passages by cosine similarity. The original response has no structured medication safety gate and medical history does not enter disease or urgency scoring.

### V2 · Disease reference search

1. BioMedBERT embeds the symptom description as a normalized 768-dimensional vector. A fitted logistic regression classifies the evidence as a possible everyday response, insufficient specificity, suitable for condition candidates, or emergency review. Only the candidate class proceeds to disease retrieval. An abstention means that no specific disease candidate was returned.
2. Embedded Qdrant retrieves up to 20 dense cosine matches and 16 sparse IDF-weighted token-prefix matches. The general scope is the default. `include_rare_phenotypes` adds the Orphanet/HPO profiles.
3. The BioMedBERT cross-encoder scores each unique candidate against the symptom text. Weighted reciprocal rank fusion combines dense, sparse, and cross-encoder ranks with weights 1, 2, and 2. The API returns up to three distinct topics with provenance, a fused rank score, a cross-encoder relevance logit, and cosine similarity.
4. The separate MiniLM urgency classifier scores Emergency, Urgent, Routine, and Insufficient context. The response combines its output with the evidence decision. An emergency result takes precedence, and an insufficient-evidence result may yield null urgency confidence. The calibrated score reflects the research dataset. Medical history is used by the medication branch. Disease and urgency inference use the symptom text.

### V4 · Multi-prototype multi-label cosine classifier (MPMLCC)

Send the same JSON as V3 to `POST /v4/predict` or `POST /v4/assess`. The API reuses the evidence gate, urgency assessment, medication checks and symptom references. V4 scores the BioMedBERT embedding directly against normalized K-means centers. Disease scoring does not use patient-case retrieval or rank fusion.

For each label, `ranking_score` is the highest cosine similarity across its prototypes. Every label meeting its own inclusive `threshold` appears in `disease_matches`, sorted by similarity without a top-K cap. Scores are uncalibrated and can have different ranges across labels. If the evidence gate allows classification but no label qualifies, `disease_match_status` is `below_label_thresholds`. The `sources` field identifies training datasets.

To rebuild, install the training dependencies and run `python -m v4.train` with the normalized V3 research splits under `data/research/v3/`. The runtime uses only the exported [model](data/artifacts/v4_mpmlcc.npz) and shared API assets. The script samples up to 12 training, 10 validation and 4 test cases per source and primary diagnosis. It checks group separation and fits up to three centers per label. Primary diagnoses have weight 1 and positive-weight simulator differential entries have weight 0.25. Each threshold maximizes validation F1, breaking ties toward higher thresholds. Labels without validation positives are disabled.

The [held-out evaluation](data/artifacts/v4_evaluation.json) measures the classifier before the evidence gate. Targets include the primary label and all listed positive-weight alternatives. Unlisted labels count as negatives for this benchmark, although the lists may be incomplete. Gretel provides only one label per example. DDXPlus alternatives represent simulated differential candidates, not simultaneous confirmed conditions. This experiment cannot establish clinical performance.

### V3 · Patient-case retrieval

1. The same BioMedBERT encoder and evidence gate process the symptom description. When the gate allows retrieval, Qdrant searches the separate patient-case collection, seeded from 565 training cases covering 70 normalized labels.
2. Qdrant returns up to 35 dense and 35 sparse case matches. Each channel keeps the order of the first occurrence of each diagnosis and contributes its top 20 labels. Reciprocal rank fusion combines the channels and returns up to three labels with source references. The serving path uses patient-case ranks alone. The V2 profile cross-encoder and the research prototype candidate generator run outside this V3 disease flow.
3. V3 reuses V2 urgency and medication assessment. Its disease collection has no rare-phenotype scope selector.

### V3 · Symptom relief when a diagnosis is uncertain

V3 can return `symptom_relief_references` when disease retrieval abstains. The label directory supplies candidate terms and a logistic regression uses BioMedBERT embeddings and word-order features to identify current symptom mentions in free text. The classifier was fitted on 1,694 authored synthetic examples, with 374 separate examples for threshold selection. On a 30-input authored challenge set, the previous exact lookup matched 18 inputs exactly and the trained classifier matched 24. It produced one extra mention and missed six expected mentions. See the [benchmark cases](data/v3_symptom_mention_benchmark.json) and [evaluation](data/artifacts/v3_symptom_mention_evaluation.json).

For `fever and cold`, the fever entry shows the acetaminophen label and its warnings. The cold entry links to public guidance. These entries provide general information. `medicines` remains subject to the medication assessment below. V3 suppresses the public references when the urgency or medication checks call for review, when medical history is supplied, or when the provided context reveals safety concerns. An incorrect urgency flag can still suppress results. See the [acetaminophen label](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=0005aafa-08f8-4990-a54d-cc097195708f) and [CDC cold guidance](https://www.cdc.gov/common-cold/treatment/).

### V2 and V3 · Medication and safety

1. Urgency can stop medication retrieval before the necessity classifier runs. Otherwise, a BioMedBERT-based logistic regression predicts medication necessity. Only an OTC-review prediction with a sufficient score margin continues.
2. The assessment checks the structured context for age, duration, stability, pregnancy or breastfeeding, alcohol use, allergies, current medicines, and conditions. It also checks `medical_history`. Unknown context or a reported safety concern can leave the medicine list empty. The reviewed label supports specific warnings for liver disease, warfarin, and possible duplicate acetaminophen. Other medicines or conditions require review.
3. Qdrant retrieves reviewed excerpts for headache, backache, minor muscle aches, and menstrual cramps from one US oral acetaminophen label. The BioMedBERT cross-encoder ranks them. An optional caller-supplied indication must agree with the best match. The response includes label provenance and warnings. A diagnosis is optional. `medicine_limit` caps the results. It does not fill the list or establish that a product is suitable.
4. `POST /v2/medicine-lookup` runs the same necessity and safety checks independently of disease retrieval. The self-care branch can return CDC and MedlinePlus references when the supplied cold indication and safety context meet its checks.
5. `GET /v2/medicine-labels?symptom=fever&symptom=cold` is a separate public label directory. It matches explicit symptom terms to six reviewed US labels or general cold guidance. It does not run patient-specific safety checks or an embedding model.

## Models and training status

### Pretrained weights used for inference

| Model and pinned source | Where it runs | Local preparation |
| --- | --- | --- |
| [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/855bcf54d21334332f75db10bdd48970ff0ef547) | V1 disease, urgency and medicine lookup, plus V2/V3 urgency | Frozen 384-dimensional ONNX encoder with normalized mean pooling. |
| [NeuML/biomedbert-base-embeddings](https://huggingface.co/NeuML/biomedbert-base-embeddings/tree/8df525f81a083b5bec36290ea6c224f368460c69) | V2 disease, V3 cases, shared evidence and medication branches | Frozen 768-dimensional encoder. Exported to ONNX and quantized locally. |
| [NeuML/biomedbert-base-reranker](https://huggingface.co/NeuML/biomedbert-base-reranker/tree/267c8a08d6fd806ae28c40f7f6bfb63539005074) | V2 disease passages and V2/V3 medicine indications | Frozen cross-encoder that reads a query and passage jointly. Exported to ONNX and quantized locally. |

### Fitted models and indexes

| Component | Fit or build process | Bundled output |
| --- | --- | --- |
| V1 disease | Per-label K-means on frozen MiniLM embeddings of Gretel training narratives. Held-out Gretel test after exact deduplication. | `prototypes.npz`, 22 labels and six centroids per label. |
| V1 urgency | Per-class K-means on frozen MiniLM embeddings of SweatSmile triage descriptions. A stratified validation subset selected six centroids per class. The source validation split evaluated the refit. | `urgency_prototypes.npz`, four classes. |
| V2/V3 evidence gate | Multiclass logistic regression on frozen BioMedBERT embeddings of 7,500 authored synthetic examples. Four-fold validation held out symptom families. Final fit used all examples. | `decision_model.npz`, `decision_vectors.npz` and [evaluation](data/artifacts/decision_evaluation.json). |
| V2/V3 urgency | Logistic regression on frozen MiniLM embeddings of 1,440 Smolify training rows and 121 authored supplement rows. Synthetic examples used a higher sample weight. Temperature was selected on validation data. | `urgency_v2_research.npz` and [evaluation](data/artifacts/urgency_v2_evaluation.json). |
| V2/V3 medication necessity | Seven-class logistic regression on BioMedBERT embeddings of 1,260 of the 10,000 synthetic rows, capped at 36 per family. Five-fold validation held out entire scenario families. | `medicine_necessity.npz` and [evaluation](data/artifacts/medicine_necessity_metrics.json). |
| V2 references and V3 patient cases | Encode reference passages or training cases with frozen BioMedBERT and build dense and sparse Qdrant indexes. Retrieval has no fitted disease classifier in either version. | `disease_vectors.npz`, `v3_patient_cases.npz`, and Qdrant collections. |
| Historical linear and prototype baselines | Compare logistic regression and cosine prototypes on frozen MiniLM embeddings from Sajjadhadi and Smolify. The retained disease baseline has 509 classes. The earlier urgency baseline is reused for offline comparison. | `disease_research.npz`, `urgency_research.npz` and [historical metrics](data/artifacts/research_metrics.json). |

### Fine-tuning experiments

The serving model weights above remain frozen. Fitting a classifier on embeddings, adding Qdrant records, and quantizing an ONNX export do not update the pretrained neural weights.

The V3 research code prepared 512 train-only pairs from the DDXPlus simulator's graded differential diagnoses. Two separate CPU smoke runs completed one epoch on eight pairs each and exported local checkpoints. The embedding run updated upper transformer layers using cosine triplet loss. The cross-encoder run used a pairwise ranking loss to favor the higher-weight diagnosis profile. The checkpoints live in the ignored `data/research/v3/*-training-smoke/` directories. They were tested for training and export. The served application loads the frozen ONNX checkpoints.

Other V3 experiments fit K-means prototypes on the same 565 indexed training cases and evaluated prototype-only and fused ranking. A separate logistic regression used the top prototype score and the lead over the second score to estimate top-one correctness. It fit on part of the validation data and chose a threshold on the remaining validation cases. These experimental models are offline. See the [V3 research report](v3/research/REPORT.md).

## Datasets and provenance

| Dataset or source | Use in this repository | Local data |
| --- | --- | --- |
| [Gretel Symptom to Diagnosis, revision 722cfb0](https://huggingface.co/datasets/gretelai/symptom_to_diagnosis/tree/722cfb0) | V1 disease prototype fit and held-out evaluation. V3 train-only case index and held-out retrieval benchmark. Also used in the free-text Colab baselines. | `data/gretel_train.jsonl`, `data/gretel_test.jsonl` |
| [SweatSmile Medical Symptom Triage, revision b8a7ddb](https://huggingface.co/datasets/sweatSmile/medical-symptom-triage-csv/tree/b8a7ddb84228c18871be5d55aa6293b50868812d) | V1 urgency prototype fit and Colab benchmark using the source train and validation parquet splits. | `data/colab-urgency/` |
| [Sajjadhadi Disease Diagnosis, revision d6112ce](https://huggingface.co/datasets/sajjadhadi/disease-diagnosis-dataset/tree/d6112cea985c4219069791c7c20010d81e945698) | The bundled train split supplies 698 V2 topic profiles and the historical MiniLM disease benchmark. The corpus builder extracts symptom text before the answer and aggregates common phrases per label. | `data/diagnosis.parquet` |
| [MedlinePlus Health Topic XML](https://medlineplus.gov/xml.html), archived December 5, 2026 | English symptom sections supply 219 V2 passages. The corpus builder prefers these titles where they overlap with Sajjadhadi. | `data/research/sources/`, built into `data/disease_passages.json` |
| [DDXPlus](https://mila-iqia.github.io/ddxplus/) and [pinned source files, revision 2ad986a](https://huggingface.co/datasets/aai530-group6/ddxplus/tree/2ad986acc1ec62fb4a94171acc43f4fdd5bfde53) | V2 builds 49 profiles from the first 12,000 synthetic train rows using positive binary symptoms. V3 normalizes a separate 24,000-train and 2,000-test source sample, preserving explicit negative evidence and evidence attributes. The train split contributes cases and grading for the fine-tuning experiments. The source test split contributes held-out cases to the retrieval benchmark. | `data/ddxplus-*`, `data/research/v3/` |
| [Human Phenotype Ontology v2026-09-01](https://github.com/obophenotype/human-phenotype-ontology/releases/tag/v2026-09-01) | Positive Orphanet annotations supply 4,355 optional rare-condition profiles, using the HPO term names and Orphanet IDs. These are phenotype references. | `data/research/sources/`, built into `data/disease_passages.json` |
| [Smolify Clinical Symptom Router, revision e46af18](https://huggingface.co/datasets/smolify/smolified-clinical-symptom-router/tree/e46af18) | User descriptions and assistant urgency labels supply the historical and V2/V3 urgency fits. Training scripts remove normalized duplicate and conflicting inputs, then sample up to 800 rows per class. | `data/router.parquet` |
| Mediqwik evidence and urgency examples | A total of 7,500 evidence variants across 32 families and 142 urgency supplement rows. The generators flag synthetic rows and retain authored or public provenance. Six evidence families draw on CDC, WHO, or MedlinePlus symptom descriptions. | `data/decision_examples.jsonl`, `data/urgency_supplement.jsonl` |
| Mediqwik medication necessity examples | A total of 10,000 synthetic rows from 35 families covering no medication, self-care, insufficient information, minor illness OTC review, contraindication review, prescription review, and emergencies. Each row carries source and synthetic metadata. | `data/medicine_necessity_examples.jsonl` |
| [DailyMed](https://dailymed.nlm.nih.gov/dailymed/) and [openFDA Drug Label API](https://open.fda.gov/apis/drug/label/) | V1 ranks four bundled US OTC labels sourced through openFDA. V2/V3 assessment retrieves reviewed passages from [one acetaminophen label](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=0005aafa-08f8-4990-a54d-cc097195708f). The standalone directory has six US labels checked against both sources. | `data/otc_lookup_catalog.json`, `data/medicine_label_references.json`, `data/symptom_label_directory.json` |
| [CDC common-cold guidance](https://www.cdc.gov/common-cold/treatment/) and [MedlinePlus Common Cold](https://medlineplus.gov/commoncold.html) | Public self-care references in the medication workflow and symptom directory. | Catalog source links |
| [MedRisk-Bench](https://huggingface.co/datasets/Medriskbench/Medrisk-Bench) | Evaluation-only sample of 40 prompts supplied without structured safety context. Measures empty-list behavior. | [Aggregate results](data/artifacts/medrisk_abstention_evaluation.json) |
| [MedCaseReasoning, revision 469a536](https://huggingface.co/datasets/zou-lab/MedCaseReasoning/tree/469a536) | V3 source-screening audit of 897 test prompts for diagnosis and late-care clues. The remaining 770 prompts form a review queue. | [Quality report](data/reports/v3/medcase_quality.json) |

The [V3 source audit](v3/research/REPORT.md#data-inventory-and-quality) records candidate cohorts investigated for future evaluation. They contributed zero cases to the serving index, training, or benchmark. The stand-alone [Gretel free-text notebook](../Mediqwik_Free_Text_Colab.ipynb) and [symptom ranking notebook](../Mediqwik_Symptom_Ranking_Colab.ipynb) benchmark TF-IDF with cosine prototypes. The [DDXPlus notebook](../Mediqwik_DDXPlus_Colab.ipynb) benchmarks prototypes on structured evidence from the [English Figshare release](https://doi.org/10.6084/m9.figshare.22687585.v2). The [urgency notebook](../colab-urgency/Mediqwik_Urgency_and_Label_Lookup.ipynb) covers the SweatSmile prototype fit and label lookup.

## Evaluation and limits

- V2 indexes 5,321 passages across 5,266 case-insensitive topics, with 949 general topics. These totals include overlapping concepts and rare phenotype profiles.
- Evidence-gate accuracy was 50.4% in synthetic family-held-out validation. The retrained urgency classifier scored 71.0% on 480 held-out Smolify rows. The earlier classifier scored 71.3% on the same split.
- Medication-necessity accuracy was 53.0% in family-held-out validation. At the margin threshold, 41 of 191 passes came from a class other than OTC review, before the structured checks. The MedRisk sample returned zero medicine references, which measures abstention for missing safety context.
- V3 removes exact evidence groups that cross the source split boundary, then separates train, validation, and test before sampling the case index. Its 137-case benchmark measures exact normalized label ranking. Shared synthetic distributions, near duplicates, and label aliases limit interpretation. See [V3 results](data/reports/v3/) and the [research report](v3/research/REPORT.md).

## Reproduce and test

From `mediqwik-fastapi/`, install `requirements-train.txt` for offline jobs. Rebuild references, models, or catalogs with the corresponding commands:

```sh
python -m v2.training.build_corpus MEDLINEPLUS_ZIP HP_OBO PHENOTYPE_HPOA
python -m v2.disease_search
python -m v2.training.build_decision_examples
python -m v2.training.train_decision
python -m v2.training.train
python -m v2.training.train_urgency_v2
python -m v2.training.build_medicine_examples
python -m v2.training.train_medicine_necessity
python -m v2.training.gather_labels
python -m v2.training.gather_symptom_labels
python -m v3.research.train_symptom_mentions
python -m unittest discover -s tests -v
```

`v2.training.train` rebuilds the historical baselines and supplies the reference urgency model used by the V2 evaluation. The [V1 benchmark script](https://github.com/sangamesh-g/mediqwik-ml-backend/blob/83d14be/mediqwik-fastapi/train.py) records the original disease fit. Re-export the pinned BioMedBERT weights with `python -m v2.training.export_biomed encoder ENCODER_DIRECTORY` or `python -m v2.training.export_biomed reranker RERANKER_DIRECTORY` after installing PyTorch, Transformers, safetensors, and ONNX. The [V3 reproduction commands](v3/research/REPORT.md#reproduction) cover data preparation, ablations, and fine-tuning. Review source label changes before refreshing bundled catalogs.

Runtime loads the bundled artifacts at startup. Local Qdrant uses `data/qdrant/` and seeds missing collections from vector archives. For a custom writable database path, set `MEDIQWIK_QDRANT_PATH` and use a single API worker per embedded database. Vercel defaults to in-memory Qdrant. Incoming symptoms are queried in memory.

GitHub Actions runs tests on pushes and pull requests. The separate V2/V3 Vercel project uses `mediqwik-fastapi/` as its root. Vercel Git-triggered deployment is disabled for `master`. The workflow deploys tested `master` pushes through the CLI using the repository secret `MEDIQWIK_VERCEL_TOKEN`. The original deployment uses `main`.
