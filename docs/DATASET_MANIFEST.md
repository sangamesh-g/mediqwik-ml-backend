# Dataset manifest

The original private CSV stays in data with its hashes, provenance notes and private links. Appendix files under results contain local observations and official acquisition URLs. Do not publish the original manifest, raw data, or indexed artifacts without reviewing the applicable terms.

- [Local dataset audit](../results/dataset_audit.json)
- [DDInter acquisition](../results/acquisition_ddinter.json). Publisher size labels are approximate and no publisher checksum was exposed. The script verifies the schema and records exact sizes and local SHA-256. [Download listing](https://ddinter2.scbdd.com/download/) · [CC BY-NC-SA 4.0 terms](https://ddinter2.scbdd.com/terms/)
- [Zenodo acquisition](../results/acquisition_zenodo.json). Publisher MD5 and workbook archive contents were verified. [Official release](https://zenodo.org/records/6054093)
- [DDXPlus acquisition](../results/acquisition_ddxplus.json). The script requests English v2 metadata and uses the published byte count and MD5. [Official release](https://doi.org/10.6084/m9.figshare.22687585.v2)

Re-run with python scripts/download_datasets.py followed by ddinter, zenodo or ddxplus. Public dataset downloads go under data/raw. Restricted derivatives stay excluded from ingest and distribution.

