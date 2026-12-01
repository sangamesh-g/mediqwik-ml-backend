# Literature review

A count-based NB classifier is a comparable algorithmic baseline for short descriptions. Word features capture phrases; character features offer a complementary representation for spelling changes. Uniform and weighted soft voting combine class scores. Bagging and boosting use different training mechanisms and are most useful here as structured-data comparators. Stacking needs genuinely out-of-fold base predictions and adds another source of estimation error on small samples. The archived stacking model was inventoried and preserved. [Annotated bibliography](RESEARCH_PAPERS.md)

Symptom-checker audits motivate evaluation of top-rank diagnosis, urgent routing and abstention as separate outcomes. Robustness should include paraphrases, negation, symptom omissions and conflicting histories. The executed text perturbation covers only case, punctuation and a simulated spelling edit. Clinical utility additionally requires representative patients, appropriateness judgments and external validation. [Schmieding et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC9131144/) · [DECIDE-AI](https://www.bmj.com/content/377/bmj-2022-070904)

A drug indication, a patient characteristic and a DDI record answer different questions. A label can establish what a particular formulation is intended for. A curated interaction describes a documented hazard. A usable candidate requires reviewed linkage to indication, jurisdiction, formulation and patient context. [DDInter terms](https://ddinter2.scbdd.com/terms/) · [openFDA label overview](https://open.fda.gov/apis/drug/label/)

