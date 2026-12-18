"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S5 / D3 Quo Vadis: detection (P-temporal, P-base-rate, P-missing simulated) and type attribution with static (EMBER v2)
and emulated API (Speakeasy) views; R0 baselines, ANFL and ablations. Usage: python -I exp_d3.py SEED [SEED ...]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
from anfl.paths import WORK  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import sys, os, json, time
import numpy as np, pandas as pd, torch, hashlib
from s5_lib import Log, seed_all, thr_at_fpr, det_metrics, train_anfl, anfl_forward, M
from anfl import baselines as B, protocols as P
torch.set_num_threads(int(os.environ.get("NT", "2")))
C = WORK + "/cache"; RES = WORK + "/results"
D = np.load(os.path.join(C, "D3.npz")); meta = pd.read_parquet(os.path.join(C, "D3_meta.parquet")); info = json.load(open(os.path.join(C, "D3_info.json")))
V1, V4, TOK, I1, I4, y, yc = D["V1"], D["V4"], D["TOK"], D["R1"], D["R4"], D["y"], D["ycls"]
mu, sd = V1[meta.split.to_numpy() == "train"].mean(0), V1[meta.split.to_numpy() == "train"].std(0) + 1e-6
V1 = ((V1 - mu) / sd).clip(-10, 10).astype(np.float32)
A = np.stack([np.ones(len(y)), (V4.sum(1) > 0)], 1).astype(np.float32)
key = np.array([int(hashlib.blake2b(s.encode(), key=b"anfl-s5", digest_size=4).hexdigest(), 16) % 10 for s in meta.sha256])
sp = meta.split.to_numpy(); tr = np.where((sp == "train") & (key != 0))[0]; va = np.where((sp == "train") & (key == 0))[0]; te = np.where(sp == "test")[0]
mal = [c for c in info["classes"] if c != "benign"]; ci = {c: i for i, c in enumerate(mal)}
yf = np.array([ci.get(info["classes"][k], -1) for k in yc]); NF = len(mal)
XALL = np.concatenate([V1, V4], 1); L = Log("d3")

def evaluate(method, seed, s, fam=None):
    thr = thr_at_fpr(y[va], s[va], 0.01)
    L(exp="P-temporal", dataset="D3", method=method, seed=seed, **det_metrics(y[te], s[te], thr))
    tpr = float((s[te][y[te] == 1] >= thr).mean()); fpr = float((s[te][y[te] == 0] >= thr).mean())
    for pi in (0.01, 0.05, 0.10):
        k = P.base_rate_subsample(te, y[te], pi, seed)
        L(exp="P-base-rate", dataset="D3", method=method, seed=seed, pi=pi, auroc=M.auroc(y[k], s[k]), prec=M.base_rate_precision(tpr, fpr, pi))
    if fam is not None:
        mm = te[yf[te] >= 0]
        L(exp="P-temporal-attribution", dataset="D3", method=method, seed=seed, macro_f1=M.macro_f1(yf[mm], fam[mm].argmax(1)), n=len(mm))

def run(seed):
    t0 = time.time(); seed_all(seed); sc, fams = {}, {}
    g = B.fit_lgbm(XALL[tr], y[tr], seed=seed); sc["R0_lightgbm"] = g.predict_proba(XALL)[:, 1]
    mm = tr[yf[tr] >= 0]; gf = B.fit_lgbm(XALL[mm], yf[mm], seed=seed, n_estimators=100, num_leaves=31); fams["R0_lightgbm"] = gf.predict_proba(XALL)
    sv = {}
    for k, V in (("V1_static", V1), ("V4_api", V4)):
        seed_all(seed); m = B.train_torch(B.MLP(V.shape[1], 2), V[tr], y[tr], epochs=10, seed=seed); sv[k] = B.predict_proba(m, V)[:, 1]
    seed_all(seed); sq = B.train_torch(B.SeqModel(len(info["vocab"]) + 2, 2), TOK[tr], y[tr], epochs=4, seed=seed); sv["V4_api_sequence"] = B.predict_proba(sq, TOK)[:, 1]
    best = max(sv, key=lambda k: M.auroc(y[va], sv[k][va])); sc["R0_best_single_view"] = sv[best]
    L(exp="info", dataset="D3", method="R0_best_single_view", seed=seed, best_view=best, val_auroc={k: M.auroc(y[va], v[va]) for k, v in sv.items()})
    seed_all(seed); ef = B.train_torch(B.MLP(XALL.shape[1], 2), XALL[tr], y[tr], epochs=10, seed=seed); sc["R0_early_fusion"] = B.predict_proba(ef, XALL)[:, 1]
    sc["R0_late_fusion"] = np.where(A[:, 1] > 0, (sv["V1_static"] + sv["V4_api"]) / 2, sv["V1_static"])
    kw = dict(nce_pair=(0, 1), epochs=10)
    att = train_anfl([V1, V4], [I1, I4], A, y, yf, yc, tr, NF, seed, lam_nce=0, lam_var=0, no_rel=True, epochs=10)
    _, sc["R0_attention_fusion"], fams["R0_attention_fusion"], _ = anfl_forward(att, [V1, V4], [I1, I4], A)
    net = train_anfl([V1, V4], [I1, I4], A, y, yf, yc, tr, NF, seed, **kw)
    _, sc["ANFL"], fams["ANFL"], beta = anfl_forward(net, [V1, V4], [I1, I4], A); torch.save(net.state_dict(), os.path.join(RES, f"d3_anfl_seed{seed}.pt"))
    nv = train_anfl([V1, V4], [I1, I4], A, y, yf, yc, tr, NF, seed, lam_var=0, **kw); _, sc["ANFL-no-variant-contrast"], fams["ANFL-no-variant-contrast"], _ = anfl_forward(nv, [V1, V4], [I1, I4], A)
    nr = train_anfl([V1, V4], [I1, I4], A, y, yf, yc, tr, NF, seed, no_rel=True, **kw); _, sc["ANFL-no-reliability"], fams["ANFL-no-reliability"], _ = anfl_forward(nr, [V1, V4], [I1, I4], A)
    for k, s in sc.items(): evaluate(k, seed, s, fams.get(k))
    L(exp="info", dataset="D3", method="ANFL", seed=seed, mean_beta=beta[te].mean(0).tolist())
    for rate in (0.1, 0.3, 0.5):
        rng = np.random.default_rng(seed + 100); Am = A.copy(); Am[rng.random(len(y)) < rate, 1] = 0   # simulated emulation failure (API view lost)
        for name, mdl in (("ANFL", net), ("ANFL-no-reliability", nr), ("R0_attention_fusion", att)):
            s = anfl_forward(mdl, [V1, V4 * Am[:, 1:]], [I1, I4], Am)[1]
            L(exp="P-missing", dataset="D3", method=name, seed=seed, rate=rate, label="simulated", auroc=M.auroc(y[te], s[te]))
        L(exp="P-missing", dataset="D3", method="R0_early_fusion", seed=seed, rate=rate, label="simulated",
          auroc=M.auroc(y[te], B.predict_proba(ef, np.concatenate([V1, V4 * Am[:, 1:]], 1)[te])[:, 1]))
        L(exp="P-missing", dataset="D3", method="R0_lightgbm", seed=seed, rate=rate, label="simulated",
          auroc=M.auroc(y[te], g.predict_proba(np.concatenate([V1, V4 * Am[:, 1:]], 1)[te])[:, 1]))
    np.savez_compressed(os.path.join(RES, f"scores_d3_seed{seed}.npz"), y=y, split=sp, **{k: v.astype(np.float32) for k, v in sc.items()})
    L(exp="timing", dataset="D3", method="all", seed=seed, seconds=time.time() - t0)

if __name__ == "__main__":
    done = L.done()
    for s in map(int, sys.argv[1:]):
        if ("timing", "D3", "all", s) in done: continue
        lk = os.path.join(RES, f".running_d3_seed{s}")
        if os.path.exists(lk): continue
        open(lk, "w").close(); run(s); print("seed", s, "done", flush=True)
