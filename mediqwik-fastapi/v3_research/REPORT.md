# V3 research increment

The experimental code runs offline against a copied Qdrant snapshot. The original routes, the v2 paths, and the medication and urgency behavior are preserved. The optional tracing hook returns structured stage data to the research harness and does not log or expose symptom text through the HTTP API.

## Current architecture and failure risks

- The original routes reuse MiniLM and a maximum-cosine multi-prototype classifier over 22 names. The legacy training source has one reference diagnosis per row. Legacy scores are similarities.
- V2 uses frozen 768-dimensional BioMedBERT mean-pooled embeddings and an IDF-weighted sparse token-prefix representation. Qdrant retrieves up to 20 dense and 16 sparse hits. The general-scope filter runs before ranking.
- The candidate union is deduplicated by point identity, scored with the frozen biomedical cross-encoder and fused with reciprocal rank weights of 1 for dense, 2 for sparse, and 2 for the cross-encoder. Final deduplication uses case-insensitive condition names. Related names and synonym families may still occupy different positions.
- The evidence decision can abstain before retrieval. This hides whether the intended diagnosis would have been retrieved. The evaluation measures served results and unserved diagnostic rankings separately.
- Duration, negation, exposure, and severity reach the frozen disease model only as text. Sparse prefix features do not represent negation or temporal relationships. A diagnosed label in a source title or full write-up can also create leakage. The medicine and urgency pipelines are independent of the candidate-generation experiment.

## Data inventory and quality

The current disease index has 5,321 passages and 5,266 case-insensitive topic names. There are 949 general names. Source counts are 698 Sajjadhadi profiles, 219 MedlinePlus passages, 49 DDXPlus profiles, and 4,355 Orphanet/HPO profiles. Fourteen distinct normalized reference texts map to multiple condition names. There were zero exact duplicate passages under the same normalized name.

| Source | Local use and limitations |
|---|---|
| Gretel, pinned original splits | Individual symptom narratives with source diagnosis labels. Clinical verification and a row-level synthetic flag are unavailable. Eleven exact names overlap with Sajjadhadi. No exact normalized input text overlap was found after removing the Sajjadhadi answer suffix. This check cannot rule out paraphrases. |
| DDXPlus, pinned original train and test | Downloaded 24,000 train and 2,000 test rows from the public CC BY 4.0 distribution. Clinical conditions and differential weights come from the simulator. The adapter preserves evidence attributes and explicit negatives without treating omitted symptoms as absent. |
| MedCaseReasoning, revision 469a536 | Downloaded the 897-row test split. Used only the pre-differential prompt and separate diagnosis columns for a screening audit. Flagged 127 prompts with a literal diagnosis or late-care marker. The remaining 770 are a review queue. Case reports can overrepresent unusual disease. Alias leakage, workup leakage and article-specific source rights require review before benchmark or training use. |
| MIMIC-IV-Ext CDS 1.0.2 | PhysioNet requires credentialing, CITI training and a signed data-use agreement. A local CSV adapter accepts an authorized extract with explicitly chosen HPI, diagnosis, subject and stay columns. It groups by pseudonymized subject and has only been checked at the CLI level. |
| Sri Lanka febrile-patient cohort | CC BY 4.0 study includes laboratory testing for leptospirosis. The public file manifest was readable, but file download returned HTTP 403. No cohort rows were used. |
| Kenya febrile sick visits | Candidate independent source. Provisional clinician impressions and verified test outcomes require separate treatment, and repeated visits require patient-level grouping. |
| MedRisk-Bench | Kept out of training, indexing, and disease ranking. |

Malaria and Dengue have exact names in general search. Typhoid, Chikungunya, Scrub typhus and Leptospirosis have exact names in the full index but not the general scope. These are name audits. Similar topic names elsewhere can require a synonym crosswalk. Gretel supplies the available tropical example labels and does not establish clinical verification.

Across the downloaded DDXPlus and bundled Gretel splits the adapter read 27,065 rows and retained 24,030 unique evidence groups. It found 180 exact groups spanning source train and test. The training-side records were kept, so those groups were removed from test. A deterministic validation partition was then taken from source train. Final counts were 19,758 train, 2,252 validation and 2,020 test. The experiment excludes held-out test and validation groups from the patient index. This prevents exact evidence leakage across the inspected files. Near duplicates and shared simulator templates remain possible.

## Measured V1 and V2 baseline

The benchmark sampled up to two cases per source and condition after exact duplicate filtering. It evaluates exact normalized names. Different names for the same disease can count as misses. DDXPlus uses the same simulator distribution as some V2 references. The small sample cannot establish clinical generalization.

| Held-out source | Cases | V1 top-1 / top-3 | V2 served top-1 / top-3 | V2 pre-abstention top-1 / top-3 / top-5 | Dense and sparse candidate recall |
|---|---:|---:|---:|---:|---:|
| Gretel | 44 | 90.9% / 100.0% | 4.5% / 6.8% | 6.8% / 9.1% / 11.4% | 20.5% |
| DDXPlus | 93 | 0.0% / 1.1% | 15.1% / 37.6% | 22.6% / 62.4% / 86.0% | 100.0% |

V2 served a candidate list in 59.1% of cases in each sample. The general index contained exact names for 59.1% of the sampled Gretel diagnoses and all sampled DDXPlus diagnoses. Local mean V2 rank-5 trace latency was approximately 2.46 seconds on Gretel and 3.95 seconds on DDXPlus. The traces run a cross-encoder over the candidate union and do not represent production latency. The baseline JSON records macro F1, MRR, and NDCG alongside the hit rates.

### Febrile complaint debugging

The provided debugging text reproduced Legionnaires' disease, Lyme disease and HIV as the first three V2 matches. The evidence decision allowed retrieval, and the independent urgency model scored it Urgent. Malaria exists in both the general reference index and original classifier's label space. Its general passage ranked 64th in a full dense scan and missed both the 20-hit dense list and the 16-hit sparse list. The cross-encoder never received it. The general profile covers fever and headache but lacks chills, sweating and recurring fever. This is a candidate-recall and reference-quality failure for this query. The case supplies no confirmed diagnosis.

## V3 patient-case and prototype ablation

The separate research index holds 565 train-only cases. Prototype fitting used those same cases across 70 normalized labels. The runners used the identical 137 case IDs as the original baseline. All columns below evaluate rank five before the existing abstention step, except the final column which replays that gate and caps output at three.

| Held-out source | Patient-case top-1 / top-3 / top-5 | Prototype top-1 / top-3 / top-5 | Combined top-1 / top-3 / top-5 | Combined served top-1 / top-3 |
|---|---:|---:|---:|---:|
| Gretel | 84.1% / 97.7% / 100.0% | 70.5% / 93.2% / 95.5% | 54.5% / 95.5% / 97.7% | 31.8% / 59.1% |
| DDXPlus | 83.9% / 96.8% / 98.9% | 74.2% / 90.3% / 95.7% | 77.4% / 88.2% / 97.8% | 46.2% / 52.7% |

Patient-case retrieval found the exact reference label within ten candidates for all sampled cases from both sources. The combined rank did not improve on patient cases alone. Its extra query and prototype scoring time averaged approximately 28 to 31 ms locally, excluding the V2 profile reranking and embedding already accounted for by the baseline. One prototype fit reported fewer distinct vectors than requested clusters. No experimental ranking was promoted. These are within-dataset results and can benefit from shared phrasing or simulator structure despite exact deduplication.

Both optional gradient trainers prepared 512 valid train-only pairs. Separate eight-pair CPU runs completed one optimization epoch and exported research checkpoints. Those runs verify training and export only. They do not compare retrieval accuracy or replace the frozen models.

For the febrile debugging prompt, the independent patient-case index put malaria first in both retrieval channels. The top five reference labels were malaria, pneumonia, dengue, jaundice, and bronchial asthma. This recovers a missing candidate from the simulated research index. It does not validate a diagnosis or rule out the other conditions.

The offline selective classifier used the prototype top score and lead over the next class. It fit logistic regression on half of the held-out validation cases and chose a threshold using the other half. On the 137 test cases it accepted 123 (89.8% coverage) with 22.8% exact-label error among the accepted cases. Brier score for exact top-one correctness was 0.195. This closed-set experiment cannot measure false reassurance, open-set abstention or urgent-condition sensitivity.

Machine-readable aggregate outputs and the candidate traces are in [results](results/). No case narratives are in those reports.

## Reproduction

From the FastAPI folder, install the research dependencies in requirements-train.txt, then run:

~~~powershell
python -m v3_research.download
python -m v3_research.cases
python -m v3_research.audit
python -m v3_research.baseline
python -m v3_research.candidate_experiment
python -m v3_research.selective
python -m v3_research.finetune embeddings --prepare-only
python -m v3_research.finetune reranker --prepare-only
python -m unittest discover -s tests -v
~~~

The research datasets and SQLite files are held outside the API folder under the ignored .biomed-research/v3 directory. The default candidate experiment indexes up to eight training cases per source label in a separate collection fingerprinted by its sample and encoder checkpoint. It compares patient-case retrieval, a multi-prototype candidate generator and a rank-fused union with the existing profile rank. No serving change is enabled.

For optional gradient experiments, install PyTorch and Transformers, supply a reviewed local checkpoint through --checkpoint and a fresh research path through --out. The embedding experiment uses cosine triplet loss. The cross-encoder uses a pairwise loss. Both contrast diagnoses with differing source-supplied simulator weights and leave unlisted diagnoses unlabelled. The prototype and gradient experiments remain research-only. Deployable fine-tuned comparison, clinically supervised ranking, calibrated abstention, and trained clinical span extraction need separate evaluation before activation.

Source references are [DDXPlus](https://github.com/mila-iqia/ddxplus), [Gretel](https://huggingface.co/datasets/gretelai/symptom_to_diagnosis), [MedCaseReasoning](https://huggingface.co/datasets/zou-lab/MedCaseReasoning), [PhysioNet](https://physionet.org/content/mimic-iv-ext-cds/1.0.2/), the [Sri Lanka cohort](https://data.mendeley.com/datasets/zmxmp42g9p/4), and [Dryad Kenya sick visits](https://datadryad.org/dataset/doi:10.5061/dryad.w9ghx3fxc).
