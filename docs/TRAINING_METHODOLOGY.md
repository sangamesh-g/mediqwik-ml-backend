# Training methodology

The text experiment uses normalized token-set Jaccard similarity of at least 0.75 to form connected groups before partitioning. A seeded stratified group split gives 719 train, 240 validation and 241 test cases over 1,042 groups. Each vocabulary and calibrated component fits on the designated training partition or an internal group fold. Validation macro-F1 selects the candidate with log loss as a tie-breaker. The reserved partition evaluates the selected model, its reloaded artifact and one spelling/noise stress test. This is a retrospective split of an already-used corpus. Independent external collection is still needed.

The ED experiment limits features to presentation-time demographics, arrival mode and initial vitals. It excludes waiting time, disposition, diagnosis, procedures and other downstream data. It models the observed triage codes using unweighted visits and a seeded stratified split. No survey-design, hospital grouping or temporal validation is claimed.

The DDXPlus experiment uses sampled publisher splits and sparse structured codes. It drops repeated age/sex/evidence keys across sampled partitions in training-to-test order. Omitting target differentials limits direct label leakage. It does not remove unobserved duplicates in the full collection or infer these codes from free-text requests.

