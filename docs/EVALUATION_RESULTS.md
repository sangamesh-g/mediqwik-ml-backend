# Evaluation results

## Text diagnosis

| Model | Validation accuracy | Validation macro-F1 | Validation log loss |
|---|---:|---:|---:|
| Multinomial NB, counts | 92.50% | 0.9226 | 0.2709 |
| Multinomial NB, word TF-IDF | 95.42% | 0.9534 | 0.4906 |
| Logistic regression, word TF-IDF | 98.33% | 0.9833 | 0.6925 |
| Logistic regression, character TF-IDF | 97.92% | 0.9785 | 0.6210 |
| Calibrated linear SVM | 98.33% | 0.9833 | 0.2890 |
| Uniform soft vote | 98.33% | 0.9833 | 0.4948 |
| Weighted soft vote | 98.75% | 0.9874 | 0.5437 |

Weighted voting improved validation macro-F1 by 0.0041 over the uniform vote and 0.0648 over count-based NB. It had higher log loss than both NB count and calibrated SVM. No uncertainty interval or significance claim is made about the gain. The original historical test metrics could not be reproduced without the original split.

On 241 reserved records the selected model reached 97.93% accuracy, 97.91% macro-F1, 99.59% Top-3 accuracy, 0.5593 log loss and 0.3501 fixed-bin calibration error. Batch inference was 0.644 ms per sample on this workstation. The punctuation and spelling perturbation preserved accuracy and top-three accuracy while log loss rose to 0.6252 and calibration error to 0.3861.

The experimental ranking gate accepted 183 of 241 test cases (75.93% coverage). On accepted cases accuracy was 99.45%. This is selective accuracy within the same corpus and does not establish safe rejection of clinically out-of-scope text. [Complete metrics and confusion matrices](../results/text_experiment.json) · [Abstention](../results/abstention.json)

## NHAMCS ED triage

| Model | Accuracy | Immediate/emergent recall | Immediate/emergent precision | Average precision |
|---|---:|---:|---:|---:|
| Majority class | 82.99% | 0.0% | 0.0% | 0.170 |
| Balanced logistic | 69.16% | 61.29% | 30.06% | 0.330 |
| Balanced random forest | 76.14% | 51.61% | 35.96% | 0.369 |
| Balanced extra trees | 70.77% | 57.14% | 30.69% | 0.339 |

Test support included 434 immediate/emergent cases among 2,552 visits. Logistic regression recovered the most positives at the default threshold while the forest ranked positives better on average precision. These results do not support automatic routing. [ED results](../results/structured_ed.json)

## DDXPlus

The verified English v2 training download was 140,923,730 bytes. The fixed sampled protocol yielded 29,976 train, 4,993 validation and 4,991 test cases after removing sampled shared evidence profiles. Extra Trees won on validation macro-F1 and achieved 99.62% test accuracy, 97.53% macro-F1 and 100% Top-3. The logistic candidate reached its iteration limit. The experiment used complete synthetic coded evidence, so these scores do not describe real or free-text patients. [Structured results](../results/structured_ddx.json)

## Developer testing

Eight pytest cases passed locally. They covered API request validation and parent-path containment, emergency bypass, urgency, uncertain inputs, research access, artifact download verification, real saved-model inference, offline synthetic candidate safety and in-process task execution. The HTTP download tests use a mocked endpoint. Independent clinical validation is pending.


The final loopback integration run passed with Redis 5.0.14.1 and a separate Celery worker using Kombu 5.6.2. The worker returned all 222,383 indexed source rows, and emergency routing passed after Redis stopped. Across 50 in-process API requests using the live Redis instance, p50 was 25.37 ms and p95 was 33.50 ms. The API test harness used about 224 MiB RSS and the worker process tree about 76 MiB. These measurements reflect the local smoke workload. [Integration metrics](../results/local_integration.json)
