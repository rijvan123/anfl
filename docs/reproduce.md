# Reproducing the results

ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats. Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com). Manuscript submitted to the International Journal of Machine Learning and Cybernetics. Code release v1.0.0: https://github.com/rijvan123/anfl, archived at https://doi.org/10.5281/zenodo.25388374.

All runs used Python 3.13 on CPU with the versions in `requirements.txt`. Script docstrings name the build stage they belong to: S4 is data acquisition and ground truth (`acquisition/`), S5 is the experiments (`experiments/`) and S6 is the comparison (`comparison/`).

## 0. Environment

```bash
pip install -r requirements.txt && pip install -e .
export ANFL_DATA=$PWD/data_store     # raw and parsed datasets (about 40 GB during parsing, 2 GB after)
export ANFL_WORK=$PWD/work           # caches, results, figures
```

`data/index/` (splits, variant clusters, ground truth) and `data/meta/` (ATT&CK v20.1 crosswalk, CAPEv2 signature map) are shipped, so step 1 is needed only to rebuild the features themselves.

## 1. Data acquisition and parsing (`acquisition/`)

| Dataset | Command (arguments in each script's docstring) |
|---|---|
| D1 EMBER2024 | `python acquisition/dl_hf.py joyce8/EMBER2024 3d23efef7c0f0b702c5024400cfff4c3744a3832 $ANFL_DATA/raw/D1 $ANFL_WORK/logs/d1_files.jsonl '*.zip'`, then `parse_ember.py`, `pack_d1.py` |
| D2 WinMET v3 | `bash acquisition/run_winmet_all.sh` (download, MD5 check, stream-parse, delete each volume) |
| D3 Quo Vadis | `python acquisition/dl_snapshot.py dtrizna/quovadis-ember a1e41df1676638677b7264ffd0ce9e74e1ba15d1 ...` and `dtrizna/quovadis-speakeasy fc2e98fac0b4d43a5557ccab70c877af6cce9f4d`, then `parse_quovadis.py` |
| D5 MemMal-D2024 | `git clone https://github.com/mpasco/MemMal-D2024 $ANFL_DATA/raw/D5_MemMal-D2024 && git -C $ANFL_DATA/raw/D5_MemMal-D2024 checkout c0504581b8e5c551cebd9049a46c69032cab7374` |
| ATT&CK v20.1 | `attack_crosswalk_full.py enterprise-attack-20.1.json data/meta/attack_crosswalk_full_v20.1.csv` (STIX bundle from mitre-attack/attack-stix-data) |

Then `finalize_graphs.py`, `extract_overlap_capa.py` and `s4_build.py` build the evidence graphs, splits, variant clusters and ground truth; `dry_run_all.py` and `dry_run_d5.py` run a 5% check; `update_provenance.py` and `acq_ledger.py` write the provenance log and the hash-chained acquisition ledger. Every downloaded file is checked against the host's checksum (Hugging Face LFS SHA-256, Zenodo MD5).

## 2. Experiments (`experiments/`)

```bash
bash experiments/run_all.sh          # seeds 0-4; SEEDS="0" for a single-seed check
```

Each record in `$ANFL_WORK/results/*.jsonl` carries the experiment, dataset, protocol, method, seed and a `label` field (`measured` or `simulated`). The records used in the paper are in `results/experiments/`.

## 3. Comparison, tables and figures

Result figures are written to `$ANFL_WORK/figures`; file names keep the numbering of the experiment run, mapped to the paper below. `experiments/analysis.py` rebuilds Tables 3–5 from `$ANFL_WORK/results` (Table 2 also needs the data caches).

```bash
python comparison/frozen_mlp_ref.py 0 1 2 3 4
python comparison/repro_nebula.py 0 1 2 3 4
python comparison/table6.py
python figures/draw_diagrams.py out/          # diagrams: paper Fig. 1, Fig. 3 and Fig. S1 (files Fig1_, Fig3_, Fig4_)
python figures/draw_diagrams_final.py out/    # paper Fig. 2 with the final reference numbers
python figures/results_figure_detection.py    # paper Fig. 4 (file Fig5_cross_variant_detection)
python figures/results_figures.py             # paper Figs 5 and 6 (files Fig6_correlation_linking, Fig7_localization_coverage_ledger)
python figures/results_figure_sensitivity.py  # paper Fig. S2 (file Fig8_sensitivity)
```

## 4. Checks

```bash
pytest -q
python tools/check_metadata.py
```
