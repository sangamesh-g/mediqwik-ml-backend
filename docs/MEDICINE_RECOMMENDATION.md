# Medicine recommendation

The API always disables patient-facing medication output. The offline review prototype accepts only explicitly reviewed candidate rows and checks each independently. Missing age, allergy list, medicine list, history or pregnancy status blocks consideration. Explicit empty lists differ from unknown values. Any observed interaction, unrecognized pair or duplicate medication ingredient causes conservative rejection. A different evidence-supported row can only pass its own checks.

The existing U.S. openFDA sample cannot establish a clinical pathway for the disease labels. DailyMed provides versioned Structured Product Labeling, and RxNorm can support U.S. ingredient mapping. Product formulation, approved indication, contraindications and population-specific restrictions require jurisdiction-specific review. For India, verify the exact product and approved label with CDSCO, and consult IPC resources as appropriate. [DailyMed services](https://dailymed.nlm.nih.gov/dailymed/app-support-web-services.cfm) · [openFDA](https://open.fda.gov/apis/drug/label/) · [RxNav](https://lhncbc.nlm.nih.gov/RxNav/APIs/) · [CDSCO](https://cdsco.gov.in/) · [IPC](https://ipc.gov.in/)

Before enabling output, obtain independent clinical and pharmacist approval covering indication and formulation, ingredient normalization, cross-reactivity, comorbidities, dosing exclusions, regimen interactions and failure behavior. The fixture schema uses one reviewer-coded exclusion per candidate and is a software proof of concept.


The offline evidence index contains five versioned label records and zero reviewed candidate rows. Its digest and original source digest are recorded in results/label_index.json.
