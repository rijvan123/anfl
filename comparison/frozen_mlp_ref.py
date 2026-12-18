"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S6 reference row: the frozen MLP backbone that the CADE-style and Tent comparators start from (same seed, same
training call as in exp_stream_d1.py), evaluated on the same 12 D1 stream windows without any adaptation. Lets
Table 6 separate the adaptation gain of CADE/Tent from the backbone gap to ANFL."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))  # shared helpers
from anfl.paths import WORK  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import sys, os, time, numpy as np
os.environ.setdefault("NT", "1")
os.makedirs(WORK, exist_ok=True); os.chdir(WORK)
import exp_stream_d1 as S
from s5_lib import Log, seed_all, M
from anfl import baselines as B
L = Log("s6_repro")
done = {r[3] for r in L.done() if r[2] == "R1_frozen_MLP" and r[0] == "P-stream"}
for s in map(int, sys.argv[1:]):
    if s in done: continue
    seed_all(s); t0 = time.time(); m = B.train_torch(B.MLP(S.XALL.shape[1], 2), S.XALL[S.tr], S.y[S.tr], epochs=6, seed=s)
    per = [M.macro_f1(S.y[w], B.predict_proba(m, S.XALL[w]).argmax(1)) for w in S.weeks]
    L(exp="P-stream", dataset="D1", method="R1_frozen_MLP", seed=s, per_window=per, mean_macro_f1=float(np.mean(per)), last4_macro_f1=float(np.mean(per[-4:])), labels_used=0, adapt_seconds=time.time() - t0)
    print("frozen MLP seed", s, float(np.mean(per)), flush=True)
