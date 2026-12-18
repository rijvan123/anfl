"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S6 reproduction: Nebula-style self-attention model (Trizna et al., TIFS 2024) on Quo Vadis Speakeasy API sequences,
same D3 split, threshold rule and metrics as S5 (P-temporal, P-base-rate, type attribution). Deviations from the paper:
API-name tokens (train vocabulary <= 2,048) instead of BPE over filtered JSON reports; length 256; d = 64, 4 heads, 2 layers."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))  # shared helpers
from anfl.paths import WORK  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import sys, os, time, numpy as np, torch
os.makedirs(WORK, exist_ok=True); os.chdir(WORK)
import exp_d3 as E
from s5_lib import Log, seed_all, thr_at_fpr, det_metrics, M
from anfl import baselines as B, protocols as P
L = Log("s6_repro")
done = {r[3] for r in L.done() if r[2] == "Nebula-style (reproduced)" and r[0] == "P-temporal"}
for s in map(int, sys.argv[1:]):
    if s in done: continue
    t0 = time.time(); seed_all(s)
    m = B.train_torch(B.SeqModel(len(E.info["vocab"]) + 2, 2), E.TOK[E.tr], E.y[E.tr], epochs=6, seed=s); sc = B.predict_proba(m, E.TOK)[:, 1]
    thr = thr_at_fpr(E.y[E.va], sc[E.va], 0.01)
    L(exp="P-temporal", dataset="D3", method="Nebula-style (reproduced)", seed=s, **det_metrics(E.y[E.te], sc[E.te], thr))
    tpr = float((sc[E.te][E.y[E.te] == 1] >= thr).mean()); fpr = float((sc[E.te][E.y[E.te] == 0] >= thr).mean())
    for pi in (0.01, 0.05, 0.10):
        L(exp="P-base-rate", dataset="D3", method="Nebula-style (reproduced)", seed=s, pi=pi, prec=M.base_rate_precision(tpr, fpr, pi))
    seed_all(s); mm = E.tr[E.yf[E.tr] >= 0]; mf = B.train_torch(B.SeqModel(len(E.info["vocab"]) + 2, E.NF), E.TOK[mm], E.yf[mm], epochs=6, seed=s)
    te = E.te[E.yf[E.te] >= 0]; pf = B.predict_proba(mf, E.TOK[te]).argmax(1)
    L(exp="P-temporal-attribution", dataset="D3", method="Nebula-style (reproduced)", seed=s, macro_f1=M.macro_f1(E.yf[te], pf), n=len(te))
    L(exp="timing", dataset="D3", method="Nebula-style (reproduced)", seed=s, seconds=time.time() - t0); print("seed", s, flush=True)
