# DDI and safety

The SQLite index canonicalizes unordered pairs using Unicode normalization, case folding and whitespace normalization. It retains source file, DDInter IDs and the severity labels verbatim. Repeated source rows collapse on the composite key. Different severity labels on the same pair are returned together for human review.

The resulting index contains 222,383 source-attributed rows and 160,235 normalized pairs. No pair in this snapshot had distinct source severity labels. A test fixture confirms conflicting labels remain visible. An absent record returns unknown. Exact normalization is not an RxNorm reconciliation for brand aliases, salts or combination products. [DDInter 2.0 terms](https://ddinter2.scbdd.com/terms/)

