"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S5 / D5 MemMal-D2024 memory-view benchmark (separate, never joined by sample; attribution only, never detection).
Cross-variant family attribution under (a) per-family chronological split (S4 rule) and (b) a global year split
(train <= 2018, test 2019-2021); reliability-gate effect under simulated Volatility plugin failure (P-missing).
Usage: python -I exp_d5.py SEED [SEED ...]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
from anfl.paths import DATA  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import sys, os, time, numpy as np, pandas as pd, torch
from s5_lib import Log, seed_all, train_anfl, anfl_forward, M
from anfl import baselines as B
from anfl.data import memmal
torch.set_num_threads(int(os.environ.get("NT", "2")))
RAW = DATA + "/raw/D5_MemMal-D2024/"
df, feats, info = memmal.load(RAW + "All Malware Samples-Combined2006-2021.csv", RAW + "All Benign Samples-combined.csv")
df = df[df.y_det == 1].reset_index(drop=True)                     # attribution only
split_a = memmal.temporal_family_split(df.assign(y_det=1), seed=0).to_numpy()
yr = pd.to_numeric(df.year, errors="coerce").to_numpy(); split_b = np.where(yr <= 2018, "train", "test")
fams = sorted(df.family.dropna().unique()); fi = {f: i for i, f in enumerate(fams)}; yf = df.family.map(fi).fillna(-1).astype(int).to_numpy()
X = np.log1p(np.abs(df[feats].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(np.float32))) * np.sign(df[feats].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(np.float32))
groups = {"V5a_process_handles": [f for f in feats if f.split(".")[0] in ("pslist", "dlllist", "handles")],
          "V5b_injection_hiding": [f for f in feats if f.split(".")[0] in ("ldrmodules", "malfind", "psxview")],
          "V5c_kernel_services": [f for f in feats if f.split(".")[0] in ("modules", "svcscan", "callbacks")]}
cols = {g: [feats.index(f) for f in fs] for g, fs in groups.items()}
L = Log("d5")

def views(Xs):
    V = [Xs[:, c] for c in cols.values()]
    I = [np.stack([(v == 0).mean(1), np.abs(v).mean(1)], 1).astype(np.float32) for v in V]   # reliability indicators: zero share, magnitude
    return V, I

def run(seed):
    t0 = time.time()
    for sname, spl in (("per-family-chronological", split_a), ("global-year-2019-2021", split_b)):
        tr = np.where((spl == "train") & (yf >= 0))[0]; te = np.where((spl == "test") & (yf >= 0))[0]; n_te_all = len(te); te = te[np.isin(yf[te], np.unique(yf[tr]))]
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; Xs = ((X - mu) / sd).clip(-10, 10).astype(np.float32)
        V, I = views(Xs); A = np.ones((len(X), 3), np.float32); clus = yf * 100 + np.nan_to_num(yr - 2000).astype(int)
        seed_all(seed); g = B.fit_lgbm(Xs[tr], yf[tr], seed=seed, n_estimators=150, num_leaves=31); pr = {"R0_lightgbm": g.predict_proba(Xs)}
        seed_all(seed); m = B.train_torch(B.MLP(Xs.shape[1], len(fams)), Xs[tr], yf[tr], epochs=15, seed=seed); pr["R0_mlp"] = B.predict_proba(m, Xs)
        nets = {}
        for name, kw in (("ANFL", {}), ("ANFL-no-reliability", {"no_rel": True}), ("ANFL-no-variant-contrast", {"lam_var": 0})):
            nets[name] = train_anfl(V, I, A, np.ones(len(X), int), yf, clus, tr, len(fams), seed, epochs=15, nce_pair=(0, 1), **kw)
            pr[name] = anfl_forward(nets[name], V, I, A)[2]
        present = sorted(set(yf[te]) & set(yf[tr]))
        for k, p in pr.items():
            L(exp="D5-attribution", dataset="D5", method=k, seed=seed, split=sname, macro_f1=M.macro_f1(yf[te], p[te].argmax(1)),
              acc=float((yf[te] == p[te].argmax(1)).mean()), n_train=len(tr), n_test=len(te), n_test_dropped_unseen_family=n_te_all - len(te), families_test=len(present))
        # P-missing (simulated): one Volatility plugin group fails (zeroed) for a share of test dumps
        for rate in (0.1, 0.3, 0.5):
            rng = np.random.default_rng(seed + 7); Am = A.copy()
            hit = rng.random(len(X)) < rate; Am[hit, rng.integers(0, 3, hit.sum())] = 0
            Vm = [v * Am[:, j:j + 1] for j, v in enumerate(V)]; Im = views(np.concatenate(Vm, 1))[1] if False else [np.stack([(v == 0).mean(1), np.abs(v).mean(1)], 1).astype(np.float32) for v in Vm]
            for name in ("ANFL", "ANFL-no-reliability"):
                p = anfl_forward(nets[name], Vm, Im, Am)[2]
                L(exp="D5-missing", dataset="D5", method=name, seed=seed, split=sname, rate=rate, label="simulated", macro_f1=M.macro_f1(yf[te], p[te].argmax(1)))
            Xm = np.zeros_like(Xs)
            for j, c in enumerate(cols.values()): Xm[:, c] = Vm[j]
            L(exp="D5-missing", dataset="D5", method="R0_lightgbm", seed=seed, split=sname, rate=rate, label="simulated", macro_f1=M.macro_f1(yf[te], g.predict(Xm[te])))
    L(exp="timing", dataset="D5", method="all", seed=seed, seconds=time.time() - t0)

if __name__ == "__main__":
    L(exp="info", dataset="D5", method="data", seed=-1, **{k: (v if not isinstance(v, dict) else {str(a): b for a, b in v.items()}) for k, v in info.items()},
      n_families=len(fams), groups={g: len(c) for g, c in cols.items()}, split_a_counts=pd.Series(split_a).value_counts().to_dict(), split_b_counts=pd.Series(split_b).value_counts().to_dict())
    done = L.done()
    for s in map(int, sys.argv[1:]):
        if ("timing", "D5", "all", s) in done: continue
        run(s); print("seed", s, "done", flush=True)
