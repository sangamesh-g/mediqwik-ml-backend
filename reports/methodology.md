# MediQwik research methodology

## Implementation sequence

1. Inventory the workspace and assess source identity, usage terms and label meaning.
2. Build deterministic source adapters and isolate split groups.
3. Fit separate models with the local MPNet encoder, tune on validation, then evaluate on held-out cases.
4. Add clinical context extraction, referral checks, medicine safety and FastAPI contracts.
5. Run synthetic software tests and save real application responses and model metrics.

## MPML-C

Sentence Transformers produce unit vectors for profiles, full narratives and context groups. Long texts use overlapping token windows with explicit checks against truncation. For each class, spherical K-means assigns normalized vectors by cosine similarity and projects each updated mean back onto the unit sphere. Initialization proceeds deterministically from the first point using the farthest cosine distance. Prototype counts grow with available class examples and are capped by the selected experiment setting. The algorithm is a local adaptation of established centroid and prototype learning. [Sentence-BERT](https://arxiv.org/abs/1908.10084), [Spherical K-means](https://www.cs.utexas.edu/~inderjit/public_papers/concept_mlj.pdf)

Nearest centroid typically represents each class with a single centroid. Prototypical Networks learn an embedding space episodically for distance-based few-shot classification. Here, the pretrained encoder stays fixed, classes can have multiple spherical centroids, and independent thresholds permit zero, one or multiple resulting classes. [NearestCentroid](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.NearestCentroid.html), [Prototypical Networks](https://arxiv.org/abs/1703.05175)

A class's score is the maximum cosine similarity across its prototypes and the selected input views. Validation compares whole, group and combined representations at prototype caps of 1, 3, 5, 10 and 20. Per-class thresholds maximize validation F1 subject to minimum 0.60 empirical precision and at least two positive and two negative validation examples. Without a qualifying threshold, that class abstains. Competing candidates supported by the same group are returned as alternatives. The contextual model can surface candidates associated with distinct groups for human review. The source data do not provide confirmed comorbid training labels.

The model is based on MPNet, using the pinned revision in the artifact metadata. The medical-domain compatibility experiment uses NeuML PubMedBERT under the same encoder interface and the same narrative validation partition. Its domain pretraining is a reason to compare results, and does not establish clinical superiority. Task-specific contrastive fine-tuning would require clinically adjudicated positives and hard negatives such as diseases with overlapping symptoms or negated evidence. The datasets used here cannot support that clinical fine-tuning claim. [MPNet model card](https://huggingface.co/sentence-transformers/all-mpnet-base-v2), [PubMedBERT model card](https://huggingface.co/NeuML/pubmedbert-base-embeddings)

## Evaluation limitations

| Experiment | Reference records | Supported classes | Micro-F1 |
| --- | ---: | ---: | ---: |
| MPNet on Symptom2Disease, held-out | 221 | 23 of 24 fitted | 0.686 |
| MPNet on DDXPlus, synthetic held-out | 135 | 21 of 49 fitted | 0.726 |
| MPNet on Symptom2Disease, validation | 228 | 23 of 24 fitted | 0.810 |
| PubMedBERT on the same Symptom2Disease validation split | 228 | See validation report | 0.773 |
| Medicine indications, held-out | 0 | 0 of 7 fitted | Unavailable |

The context-group-only models scored 0.303 and 0.343 micro-F1 on the narrative and synthetic holdouts, respectively. The warm API example with distinct respiratory and thirst/urination groups preserves both symptom groups and abstains from disease prediction. The manual routing decision to evaluate distinct groups with the contextual model has only software-test coverage for coexisting cases. [Narrative results](disease_evaluation.json), [DDXPlus results](disease_ddxplus_evaluation.json), [PubMedBERT validation](disease_symptom2disease_e2ec6aae66_validation.json), [API examples](api_examples.json)

The JSON reports contain measured micro and macro metrics, per-class support, exact match, Hamming loss, coverage, class coverage, and latency. The median model-loop time can include local cache reads and varies with CPU load. Prototype bytes measure the matrix only. The API examples include local process resident memory before startup, after model loading, and after warm synthetic requests. Real-patient throughput has no benchmark here.

The general narrative model uses lexical near-duplicate grouping and excludes clusters with conflicting labels. With unknown patient IDs, these controls cannot establish patient-level independence. DDXPlus uses publisher splits, positive binary symptoms and conservative cross-split profile filtering. Other evidence types and longitudinal context are omitted in that experiment. Both evaluations use single-condition labels and contain no independently adjudicated clinical open-set or comorbidity benchmark. Zero-support and rare-class results reflect that coverage.

Medicine model support requires independent label groups after deduplication. The supplied SPL sample did not produce a validation or test partition. Medicine retrieval therefore abstains. The explicit medicine assessment still returns known-positive interaction and ingredient overlap findings and preserves unknown information. Product safety also depends on factors and restrictions beyond the currently implemented label rules. Medical indication retrieval precision and unsafe candidate escape rate require adjudicated independent cases.

Urgency checks run before model execution and use a limited set of sourced red flags with structured and contextual input. Failures can arise from unsupported phrasing, uncertainty, scope and missing clinical context. Automated and end-to-end cases verify selected emergency and non-emergency paths. Population-level emergency sensitivity and clinical readiness require independent clinical evaluation. [NHS chest pain](https://www.nhs.uk/symptoms/chest-pain/), [NHS breathing difficulty](https://www.nhs.uk/symptoms/shortness-of-breath/), [NHS stroke symptoms](https://www.nhs.uk/conditions/stroke/symptoms/)
