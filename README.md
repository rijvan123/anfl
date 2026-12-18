# ANFL — An Adaptive Neuro-Forensic Learning Framework

**An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats**

Code, configuration, evidence-graph schema, split and variant-cluster index, result files and figure scripts for the manuscript of the same title submitted to the *International Journal of Machine Learning and Cybernetics* (Springer).

**Author:** Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India · rijvan.beg@gmail.com · GitHub and Zenodo: rijvan123

**Release:** v1.0.0 · MIT licence · Archive DOI: [10.5281/zenodo.25388374](https://doi.org/10.5281/zenodo.25388374)

## What ANFL does

ANFL detects malware across its variants, correlates behavioural evidence from static, dynamic and memory views into evidence chains, and localizes the evidence of obfuscated threats. It combines drift-gated, rollback-protected label-free adaptation of a family-prototype memory; a graph network that learns how strongly evidence items corroborate each other and ranks chains linked to MITRE ATT&CK v20.1 techniques; and conformal evidence sets recorded in a hash-chained, verifiable ledger.

## Repository layout

| Folder | Content |
|---|---|
| `src/anfl/` | Python package: encoders and reliability-weighted fusion (`models.py`), baselines R0–R2 (`baselines.py`), evidence-graph builder (`graph.py`), variant clusters (`clusters.py`), reliability indicators (`reliability.py`), ledger (`ledger.py`), metrics (`metrics.py`), protocols (`protocols.py`), dataset readers (`data/`), paths (`paths.py`) |
| `acquisition/` | Download, hash and parse D1 EMBER2024, D2 WinMET, D3 Quo Vadis and D5 MemMal-D2024; build splits, variant clusters and ground truth; dry run |
| `experiments/` | Experiments of Sects 4–5 of the paper (detection, correlation, localization, conformal coverage, ledger, sensitivity, case study) and the statistics |
| `comparison/` | Reproduced comparators and Table 6 (state-of-the-art comparison) |
| `figures/` | Scripts for the diagrams (Figs 1–3, S1) and result figures (Figs 4–6, S2) |
| `schema/` | Evidence-graph schema (JSON) |
| `data/index/` | Splits, variant clusters and correlation ground truth (sample hashes and labels only) |
| `data/meta/` | ATT&CK v20.1 technique list and revoked-by crosswalk, CAPEv2 signature-to-technique map, WinMET hash list |
| `data/provenance/` | Data provenance log (URL, version, licence, checksum of every file used) |
| `results/` | Per-seed result records (JSONL), scores, model checkpoints, tables and run logs behind every number in the paper |
| `tools/` | `check_metadata.py` and `update_doi.py` |
| `tests/` | Unit tests on hand-written fixtures and synthetic arrays |
| `docs/` | Reproduction guide and data notes |

## Install

```bash
python -m venv .venv && . .venv/bin/activate        # Python 3.13, CPU only
pip install -r requirements.txt
pip install -e .
pytest -q                                            # unit tests, no dataset needed
python tools/check_metadata.py
```

## Reproduce

See [docs/reproduce.md](docs/reproduce.md). In short: `acquisition/` downloads and parses the public datasets into `$ANFL_DATA`, `experiments/run_all.sh` runs every experiment with five seeds into `$ANFL_WORK`, and `figures/` and `comparison/table6.py` rebuild the figures and tables. Every number in the paper is in `results/` with its seed and a label (`measured` or `simulated`).

## Data

No raw dataset and no binary is redistributed. The datasets are public and are fetched from their original hosts (see [docs/data.md](docs/data.md) and `data/provenance/Data_Provenance_Log.csv`). No malware was executed, emulated, packed or downloaded: only published features and execution reports are used. Obfuscation, tampering and missing views are simulated on features and traces and labelled `simulated`.

## Citation

If you use this code, please cite the archive and the article (see `CITATION.cff` and `CITATION.bib`):

> Beg R (2026) ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats, version 1.0.0. Zenodo. https://doi.org/10.5281/zenodo.25388374

## Licence

Code: MIT, Copyright (c) 2026 Rijvan Beg (see `LICENSE`). Files derived from third-party data keep the licence of their source (see `data/LICENSES.md`).
