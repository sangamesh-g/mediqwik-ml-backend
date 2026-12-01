# Experiments

1. Inspect the archived models with scripts/verify_baseline.py. Treat the reported historical metrics as unverified until the original split and code are recovered.
2. Run a grouped comparison of NB count, NB TF-IDF, word LR, character LR, calibrated SVM, uniform voting and weighted voting. Preserve the final split indices and fitted artifact.
3. Evaluate simple typing noise using the same held-out samples. Measure calibration error and log loss alongside classification metrics.
4. Use NHAMCS as an offline feasibility study and DDXPlus as a separate synthetic structured benchmark. Compare a simple logistic model and tree ensembles where the input representation supports them.
5. Verify incomplete inputs, emergency precedence, curated-candidate filtering, DDI uncertainty and resource integrity through software tests. Clinical test vignettes require reference adjudication.

The historical scores and medicine-prediction base paper use different or unrecoverable protocols. Test scores across those settings cannot establish superiority.

