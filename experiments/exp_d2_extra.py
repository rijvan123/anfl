"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S5 / D2 equal-data check: the LightGBM evidence-bag baseline refitted on the same 6,000 training graphs as the graph network."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
import sys, os, collections, numpy as np
from s5_lib import Log, M
from d2_lib import G
from anfl import baselines as B
L = Log("d2"); D = G(with_strs=False); meta = D.meta; sp = meta.split.to_numpy(); fam = meta.family.fillna("").to_numpy()
K = sorted(f for f, n in collections.Counter(fam[sp == "train"]).items() if n >= 40 and f); fi = {f: i for i, f in enumerate(K)}
y = np.array([fi.get(f, -1) for f in fam]); TR_ALL = np.where(sp == "train")[0]
TR = np.sort(np.random.default_rng(0).choice(TR_ALL, 6000, replace=False)); TE = np.where(sp == "test")[0]   # identical subset to exp_d2.py
Xs = np.log1p(np.abs(np.stack([D.X[D.no[i]:D.no[i + 1]].astype(np.float32).sum(0) for i in range(D.n())])))
trf = TR[y[TR] >= 0]; te = TE[y[TE] >= 0]
for s in map(int, sys.argv[1:]):
    g = B.fit_lgbm(Xs[trf], y[trf], seed=s, n_estimators=150, num_leaves=31)
    L(exp="D2-attribution", dataset="D2", method="R0_lightgbm_evidence_bag_same6000", seed=s, macro_f1=M.macro_f1(y[te], g.predict(Xs[te])), n=len(te), classes=len(K), n_train=len(trf))
    print("seed", s, flush=True)
