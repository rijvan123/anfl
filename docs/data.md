# Data sources and licences

ANFL — Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com). Code for the manuscript submitted to the International Journal of Machine Learning and Cybernetics.

| ID | Dataset | Source and version | Licence | Use |
|---|---|---|---|---|
| D1 | EMBER2024 | https://huggingface.co/datasets/joyce8/EMBER2024, revision 3d23efef7c0f0b702c5024400cfff4c3744a3832 | Apache-2.0 | Cross-variant detection over 64 weeks, packer tags, challenge set, capa capabilities |
| D2 | WinMET v3 | https://doi.org/10.5281/zenodo.12647555 (version 3) | GPL-3.0-or-later | Behavioural evidence correlation and localization ground truth |
| D3 | Quo Vadis | https://huggingface.co/datasets/dtrizna/quovadis-ember (a1e41df1676638677b7264ffd0ce9e74e1ba15d1), https://huggingface.co/datasets/dtrizna/quovadis-speakeasy (fc2e98fac0b4d43a5557ccab70c877af6cce9f4d) | Apache-2.0 | Detection with benign files, static and emulated API views |
| D5 | MemMal-D2024 | https://github.com/mpasco/MemMal-D2024, commit c0504581b8e5c551cebd9049a46c69032cab7374 | Apache-2.0 | Memory-view benchmark (never joined by sample) |
| — | MITRE ATT&CK Enterprise v20.1 | https://github.com/mitre-attack/attack-stix-data | ATT&CK terms of use | Technique IDs and revoked-by crosswalk |

The Avast-CTU Public CAPEv2 dataset (listed as D4 in the plan) could not be downloaded without an interactive confirmation page and was not used; the cross-source protocol uses a WinMET time split instead.

No raw dataset, report or binary is redistributed. `data/index/` holds only sample hashes, labels, split and cluster assignments and ground-truth links derived from the sources above; files derived from WinMET (`data/index/D2_index.parquet`, `data/index/Ga_ground_truth_D1xD2.parquet`, `data/index/D2_D1_overlap_sha256.txt`, `data/meta/winmet_all_sha256.txt`) are distributed under GPL-3.0-or-later, as required by the WinMET licence (see `data/LICENSES.md`). The full provenance of every file (URL, version, licence, bytes, SHA-256, host checksum match, access date) is in `data/provenance/Data_Provenance_Log.csv`.
