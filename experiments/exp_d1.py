"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S5 / D1 EMBER2024: detection and attribution under P-temporal, P-base-rate, P-challenge, P-obfuscated, P-missing
(simulated) and P-variant, for R0 baselines, ANFL and N1/N3 ablations. Usage: python -I exp_d1.py SEED [SEED ...]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
from anfl.paths import WORK  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import sys, os, json, time
import numpy as np, pandas as pd, torch
from s5_lib import Log, seed_all, thr_at_fpr, det_metrics, train_anfl, anfl_forward, M
from anfl import baselines as B, protocols as P
torch.set_num_threads(int(os.environ.get("NT", "2")))
C = WORK + "/cache"; RES = WORK + "/results"
D = np.load(os.path.join(C, "D1.npz")); meta = pd.read_parquet(os.path.join(C, "D1_meta.parquet")); info = json.load(open(os.path.join(C, "D1_info.json")))
V1, V2, V3, Rr, y, yf = D["V1"], D["V2"], D["V3"], D["R"], D["y"], D["yf"]
rc = info["rel_cols"]; ix = lambda cs: [rc.index(c) for c in cs]
I1 = Rr; I2 = Rr[:, ix(["rel_file_entropy", "rel_max_section_entropy", "rel_share_high_entropy", "rel_overlay_ratio"])]
I3 = Rr[:, ix(["rel_capa_empty", "rel_max_section_entropy", "rel_share_high_entropy", "rel_n_imports"])]
A = np.stack([np.ones(len(y)), np.ones(len(y)), (V3.sum(1) > 0)], 1).astype(np.float32)
sp = meta.split.to_numpy(); tr, va, te, ch = (np.where(sp == s)[0] for s in ("train", "val", "test", "challenge"))
clus = pd.factorize(meta.cluster.fillna("none"))[0]
XALL = np.concatenate([V1, V2, V3], 1)
NF = len(info["families"]); L = Log("d1")

def evaluate(method, seed, s, fam_prob=None, avail_note=None):
    thr = thr_at_fpr(y[va], s[va], 0.01)
    L(exp="P-temporal", dataset="D1", method=method, seed=seed, **det_metrics(y[te], s[te], thr))
    for pi in (0.01, 0.05, 0.10):
        k = P.base_rate_subsample(te, y[te], pi, seed)
        L(exp="P-base-rate", dataset="D1", method=method, seed=seed, pi=pi, auroc=M.auroc(y[k], s[k]), **{"prec": M.base_rate_precision(float((s[te][y[te] == 1] >= thr).mean()), float((s[te][y[te] == 0] >= thr).mean()), pi)})
    L(exp="P-challenge", dataset="D1", method=method, seed=seed, recall_at_val_fpr1=float((s[ch] >= thr).mean()),
      auroc_vs_test_benign=M.auroc(np.r_[np.ones(len(ch)), np.zeros((y[te] == 0).sum())], np.r_[s[ch], s[te][y[te] == 0]]))
    for name, col in (("tag", "obf_tag"), ("entropy", "obf_entropy")):
        o = meta[col].to_numpy()[te] == 1; m = y[te] == 1
        L(exp="P-obfuscated", dataset="D1", method=method, seed=seed, definition=name, recall_obf=float((s[te][o & m] >= thr).mean()),
          recall_rest=float((s[te][~o & m] >= thr).mean()), n_obf=int((o & m).sum()))
    if fam_prob is not None:
        mm = te[(y[te] == 1) & (yf[te] >= 0)]
        L(exp="P-temporal-attribution", dataset="D1", method=method, seed=seed, macro_f1=M.macro_f1(yf[mm], fam_prob[mm].argmax(1)), n=len(mm))
    return thr

def run_seed(seed):
    t0 = time.time(); seed_all(seed); scores = {}
    # ------------------------------------------------ R0
    gbm = B.fit_lgbm(XALL[tr], y[tr], seed=seed); scores["R0_lightgbm"] = gbm.predict_proba(XALL)[:, 1]
    mm = tr[(y[tr] == 1) & (yf[tr] >= 0)]
    gf = B.fit_lgbm(XALL[mm], yf[mm], seed=seed, n_estimators=100, num_leaves=31); fam_gbm = np.zeros((len(y), NF)); fam_gbm[:, :] = gf.predict_proba(XALL)
    xg = B.fit_xgb(XALL[tr], y[tr], seed=seed); scores["R0_xgboost"] = xg.predict_proba(XALL)[:, 1]
    sv = {}
    for k, V in (("V1", V1), ("V2", V2), ("V3", V3)):
        seed_all(seed); m = B.train_torch(B.MLP(V.shape[1], 2), V[tr], y[tr], epochs=8, seed=seed); sv[k] = B.predict_proba(m, V)[:, 1]
    best = max(sv, key=lambda k: M.auroc(y[va], sv[k][va])); scores["R0_best_single_view"] = sv[best]
    L(exp="info", dataset="D1", method="R0_best_single_view", seed=seed, best_view=best, val_auroc={k: M.auroc(y[va], v[va]) for k, v in sv.items()})
    seed_all(seed); ef = B.train_torch(B.MLP(XALL.shape[1], 2), XALL[tr], y[tr], epochs=8, seed=seed); scores["R0_early_fusion"] = B.predict_proba(ef, XALL)[:, 1]
    scores["R0_late_fusion"] = (sv["V1"] + sv["V2"] + np.where(A[:, 2] > 0, sv["V3"], (sv["V1"] + sv["V2"]) / 2)) / 3
    att = train_anfl([V1, V2, V3], [I1, I2, I3], A, y, yf, clus, tr, NF, seed, lam_nce=0, lam_var=0, no_rel=True)
    _, scores["R0_attention_fusion"], fam_att, _ = anfl_forward(att, [V1, V2, V3], [I1, I2, I3], A)
    # ------------------------------------------------ ANFL and ablations (N1: variant contrast; N3: reliability)
    net = train_anfl([V1, V2, V3], [I1, I2, I3], A, y, yf, clus, tr, NF, seed)
    Z, scores["ANFL"], fam_anfl, beta = anfl_forward(net, [V1, V2, V3], [I1, I2, I3], A)
    torch.save(net.state_dict(), os.path.join(RES, f"d1_anfl_seed{seed}.pt"))
    nv = train_anfl([V1, V2, V3], [I1, I2, I3], A, y, yf, clus, tr, NF, seed, lam_var=0)
    _, scores["ANFL-no-variant-contrast"], fam_nv, _ = anfl_forward(nv, [V1, V2, V3], [I1, I2, I3], A)
    nr = train_anfl([V1, V2, V3], [I1, I2, I3], A, y, yf, clus, tr, NF, seed, no_rel=True)
    _, scores["ANFL-no-reliability"], fam_nr, _ = anfl_forward(nr, [V1, V2, V3], [I1, I2, I3], A)
    fams = {"R0_lightgbm": fam_gbm, "R0_attention_fusion": fam_att, "ANFL": fam_anfl, "ANFL-no-variant-contrast": fam_nv, "ANFL-no-reliability": fam_nr}
    for k, s in scores.items():
        evaluate(k, seed, s, fams.get(k))
    L(exp="info", dataset="D1", method="ANFL", seed=seed, mean_beta=beta[te].mean(0).tolist(), mean_beta_obf=beta[te][meta.obf_tag.to_numpy()[te] == 1].mean(0).tolist())
    # ------------------------------------------------ P-missing (simulated): drop views at random, equally for benign and malicious
    for rate in (0.1, 0.3, 0.5):
        Am = P.mask_views(A.astype(bool), rate, seed).astype(np.float32)
        for name, mdl in (("ANFL", net), ("ANFL-no-reliability", nr), ("R0_attention_fusion", att)):
            s = anfl_forward(mdl, [V1 * Am[:, :1], V2 * Am[:, 1:2], V3 * Am[:, 2:]], [I1, I2, I3], Am)[1]
            L(exp="P-missing", dataset="D1", method=name, seed=seed, rate=rate, label="simulated", auroc=M.auroc(y[te], s[te]))
        Xm = np.concatenate([V1 * Am[:, :1], V2 * Am[:, 1:2], V3 * Am[:, 2:]], 1)
        L(exp="P-missing", dataset="D1", method="R0_early_fusion", seed=seed, rate=rate, label="simulated", auroc=M.auroc(y[te], B.predict_proba(ef, Xm[te])[:, 1]))
        L(exp="P-missing", dataset="D1", method="R0_lightgbm", seed=seed, rate=rate, label="simulated", auroc=M.auroc(y[te], gbm.predict_proba(Xm[te])[:, 1]))
    np.savez_compressed(os.path.join(RES, f"scores_d1_seed{seed}.npz"), y=y, split=sp, **{k: v.astype(np.float32) for k, v in scores.items()})
    L(exp="timing", dataset="D1", method="all", seed=seed, seconds=time.time() - t0)

def run_variant(seed):
    """P-variant: attribution on seen vs unseen variant clusters (Eq. 16), clusters frozen during data acquisition (import J0.9)."""
    seed_all(seed); vs = meta.vsplit.fillna("none").to_numpy(); fam = meta.family.to_numpy()
    elig = sorted(set(fam[np.isin(vs, ["train", "val", "test"])])); fi = {f: i for i, f in enumerate(elig)}
    yv = np.array([fi.get(f, -1) for f in fam]); rng = np.random.default_rng(seed)
    base = np.where(np.isin(vs, ["train"]) & (yv >= 0))[0]; hold = rng.random(len(base)) < 0.2
    trv, seen = base[~hold], base[hold]; unseen = np.where((vs == "test") & (yv >= 0))[0]
    oth = np.where((vs == "other") & (yv >= 0))[0]; trv = np.r_[trv, oth]
    res = {}
    g = B.fit_lgbm(XALL[trv], yv[trv], seed=seed, n_estimators=150, num_leaves=31); res["R0_lightgbm"] = g.predict_proba(XALL)
    seed_all(seed); m = B.train_torch(B.MLP(XALL.shape[1], len(elig)), XALL[trv], yv[trv], epochs=15, seed=seed); res["R0_early_fusion"] = B.predict_proba(m, XALL)
    for name, kw in (("ANFL", {}), ("ANFL-no-variant-contrast", {"lam_var": 0}), ("ANFL-no-reliability", {"no_rel": True})):
        n = train_anfl([V1, V2, V3], [I1, I2, I3], A, np.ones_like(y), yv, clus, trv, len(elig), seed, epochs=15, **kw)
        res[name] = anfl_forward(n, [V1, V2, V3], [I1, I2, I3], A)[2]
    for k, pr in res.items():
        f_seen = M.macro_f1(yv[seen], pr[seen].argmax(1)); f_un = M.macro_f1(yv[unseen], pr[unseen].argmax(1))
        L(exp="P-variant", dataset="D1", method=k, seed=seed, f1_seen=f_seen, f1_unseen=f_un, gap=M.gen_gap(f_seen, f_un),
          families=len(elig), n_seen=len(seen), n_unseen=len(unseen), clusters_unseen=int(meta.cluster[unseen].nunique()))

if __name__ == "__main__":
    for s in map(int, sys.argv[1:]):
        dn = L.done()
        if ("P-variant", "D1", "ANFL-no-reliability", s) in dn: continue
        if os.path.exists(os.path.join(RES, f".running_d1_seed{s}")): continue
        open(os.path.join(RES, f".running_d1_seed{s}"), "w").close()
        if ("timing", "D1", "all", s) not in dn: run_seed(s)
        run_variant(s); print("seed", s, "done", flush=True)
