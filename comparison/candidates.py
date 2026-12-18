"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Comparison candidate list (>= 12 methods, 2021-2026) with verification status. Every method is one of the cited references.
Reported numbers are copied verbatim from the abstract (OpenAlex/Crossref record, retrieved 15 Dec 2026) or, where marked,
from the paper text as shown by a web search snippet; nothing is estimated."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))  # shared helpers
import csv
C = [
 # ref, method, year, venue, category, data/task, reported (verbatim), source, use in Table 6
 (4,"Nebula","2024","IEEE TIFS","variant/behaviour (dynamic reports)","Speakeasy (Quo Vadis) + 2 other sandbox datasets; detection and type classification","Abstract: outperforms SOTA at low FPR on average, peak 12% improvement. Text: whitespace-tokenised Nebula 0.570 TPR at FPR 1e-3 on Speakeasy test set vs Neurlux 0.425 (paper tables also list other TPR values at 1e-3, e.g. Quo.Vadis 0.9035, not reconciled in snippets)","abstract via OpenAlex; TPR via search snippet of arXiv 2310.10664 and author thesis","reproduced (Nebula-style, D3) + reported row (headline only)"),
 (6,"MeMalDet","2024","Comput Secur","drift-robust (memory, temporal split)","MemMal-D2024, temporal split, unseen obfuscated malware detection","up to 98.82% accuracy and 98.72% F1-score","abstract via OpenAlex","reported row (not reproducible here: MemMal used only for attribution in this study)"),
 (9,"DMalNet","2022","Comput Secur","behaviour graph (API call graph + GNN)","own dataset >20k benign, >18k malicious, 8 types","98.43% detection accuracy; 91.42% type-classification accuracy","third-party abstract aggregator (Bohrium); publisher abstract not retrievable","discussed only (number source is secondary)"),
 (10,"Multi-perspective API fusion (Wu et al.)","2025","Comput Secur","behaviour fusion (API sequences)","malware classification","no number retrieved","metadata via OpenAlex; abstract not available","discussed only (no verified number)"),
 (13,"MFDPN","2026","J Inf Secur Appl","variant (few-shot prototypes)","few-shot family classification","no number retrieved","metadata via OpenAlex","discussed only (no verified number)"),
 (14,"TRANSCENDENT","2022","IEEE S&P","drift (conformal rejection)","Android, 5-year dataset","outperforms state-of-the-art approaches (no single number in abstract)","abstract via OpenAlex","discussed only (no single comparable number)"),
 (15,"CADE","2021","USENIX Security","drift (contrastive AE detection + explanation)","Android (Drebin), IDS2018","no number retrieved (proceedings host not reachable)","code repository README; abstract text via search","reproduced (CADE-style drift selection + retrain, D1 stream, from S5)"),
 (16,"MADCAT","2025","ICML 2025 TTA workshop (arXiv)","drift (test-time training)","APIGraph Android 2012-2018","consistently outperforms baseline methods (no number in abstract)","abstract via OpenAlex","discussed only; closest reproduced analogue is Tent [17]"),
 (17,"Tent","2021","ICLR","drift (test-time entropy minimisation)","generic","n/a (generic TTA, not malware)","S1 record","reproduced (D1 stream, from S5)"),
 (18,"Regression-aware CL (Ghiani et al.)","2026","IEEE TIFS","drift (continual learning)","ELSA, Tesseract, AZ-Class (Android)","up to 3-6% of malware experience security regression; method halves regression","abstract via OpenAlex","discussed only (different metric; no shared data)"),
 (19,"IG drift explanation (Guldemir et al.)","2026","Cybersecurity","explainable drift (IG + CAPA/ATT&CK)","EMBER features, Windows families","detector flags covariate drift in approximately 30% of post-training samples; IG outperforms SHAP and LIME on DCR","abstract via OpenAlex","reported row (context; different metric)"),
 (20,"BenchMFC","2024","Comput Secur","drift benchmark (family classification)","benchmark dataset","no number retrieved","metadata via OpenAlex","discussed only"),
 (21,"Patel et al.","2026","Knowl-Based Syst","drift (temporal, resource-aware)","temporal evaluation","no number retrieved","metadata via OpenAlex","discussed only"),
 (22,"Boundary-aware open-set (Sun et al.)","2027","Inf Fusion","variant (open-set)","time-consistent open-set recognition","no number retrieved","metadata via OpenAlex","discussed only"),
 (23,"Abusnaina et al.","2025","Computing","drift study","ML malware detection under drift","no number retrieved","metadata via OpenAlex","discussed only"),
 (24,"DeepStreamEnsemble","2025","Int J Mach Learn Cybern","drift (DNN streaming adaptation)","images with emerging sub-classes (not malware)","outperforms other leading methods by between 5% and 20% on accuracy","abstract via OpenAlex","discussed only (not malware data)"),
 (26,"Malware2ATT&CK","2024","Comput Secur","correlation (malware -> ATT&CK techniques)","two test sets, technique mapping","average F1 score of 83.6% in the technique mapping task","ScienceDirect abstract via search snippet","reported row"),
 (29,"DawnGNN","2024","Comput Secur","behaviour graph (API graph + docs, GAT)","three public datasets","no number retrieved","metadata via OpenAlex","discussed only"),
 (30,"DEEPCAPA","2024","ACSAC","correlation/explainable (ATT&CK capabilities from API sequences)","29 ATT&CK techniques","precision of 95.80% and a recall of 93.76% across 29 different techniques","abstract via OpenAlex","reported row"),
 (32,"XMal","2023","Comput Secur","explainable (memory, SHAP)","memory-dump features (dataset not named in snippet)","detection accuracy of over 99%; 0.413 us per instance","publisher abstract via search snippet","discussed only (dataset not confirmed)"),
 (33,"MsDroid","2023","IEEE TDSC","explainable + variant-robust (snippet GNN)",">81K Android apps; zero-day, evolution, obfuscation","5.37% to 49.52% advantage in F1-score over 5 baselines","abstract via OpenAlex","reported row"),
 (36,"GNNExplainer","2019","NeurIPS","explainable (graph)","generic","n/a (generic explainer; pre-2021, kept as reproduced baseline only)","S1 record","reproduced (D2 localisation, from S5)"),
 (40,"Fuzzy-conformal GNN (Dang)","2026","Int J Mach Learn Cybern","conformal GNN (anomaly detection)","cybersecurity anomaly detection","no number retrieved","metadata via OpenAlex","discussed only"),
]
with open("tables/S6_candidates_verification.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["ref","method","year","venue","category","data_task","reported_result_verbatim","number_source","use_in_table6","verified_on"])
    for c in C: w.writerow(list(c) + ["2026-12-15"])
print(len(C), "candidates;", sum(1 for c in C if 2021 <= int(c[2]) <= 2026), "in 2021-2026")
