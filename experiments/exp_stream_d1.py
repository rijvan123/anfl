"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S5 / D1 P-stream: prequential evaluation on the 12 EMBER2024 test weeks in time order.
Frozen vs adaptive ANFL (drift trigger, Eq. 8 update, Eq. 9 rollback) vs R1 comparators; plus simulated poisoned streams
(A2 poisoner, feature-space interpolation of malicious toward benign training files) with and without rollback (P2).
Usage: python -I exp_stream_d1.py SEED [...]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
from anfl.paths import WORK  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import sys, os, json, time
import numpy as np, pandas as pd, torch
from s5_lib import Log, seed_all, det_metrics, anfl_forward, M, thr_at_fpr
from anfl import baselines as B, protocols as P
from anfl.models import ANFLNet, PrototypeMemory, drift_test, median_bandwidth
from anfl.ledger import Ledger
torch.set_num_threads(int(os.environ.get("NT", "2")))
C = WORK + "/cache"; RES = WORK + "/results"
D = np.load(os.path.join(C, "D1.npz")); meta = pd.read_parquet(os.path.join(C, "D1_meta.parquet")); info = json.load(open(os.path.join(C, "D1_info.json")))
V1, V2, V3, Rr, y, yf = D["V1"], D["V2"], D["V3"], D["R"], D["y"], D["yf"]
rc = info["rel_cols"]; ix = lambda cs: [rc.index(c) for c in cs]
I1 = Rr; I2 = Rr[:, ix(["rel_file_entropy", "rel_max_section_entropy", "rel_share_high_entropy", "rel_overlay_ratio"])]
I3 = Rr[:, ix(["rel_capa_empty", "rel_max_section_entropy", "rel_share_high_entropy", "rel_n_imports"])]
A = np.stack([np.ones(len(y)), np.ones(len(y)), (V3.sum(1) > 0)], 1).astype(np.float32)
sp = meta.split.to_numpy(); tr, va, te = (np.where(sp == s)[0] for s in ("train", "val", "test"))
NF = len(info["families"]); XALL = np.concatenate([V1, V2, V3], 1)
weeks = [w for w in P.stream_windows(meta, "split", "week_id", "test")]
L = Log("d1_stream")
cls_of = lambda yy, ff: np.where(yy == 0, 0, np.where(ff >= 0, ff + 1, NF + 1))   # benign, families, other malicious

def load_net(seed):
    net = ANFLNet([V1.shape[1], V2.shape[1], V3.shape[1]], [I1.shape[1], I2.shape[1], I3.shape[1]], NF, d=64)
    net.load_state_dict(torch.load(os.path.join(RES, f"d1_anfl_seed{seed}.pt"))); net.eval(); return net

def calibrate(pm, Zva, rng, q=99):
    clean = []
    for _ in range(40):
        W = Zva[rng.choice(len(Zva), 256, replace=False)]; mu2, _ = pm.propose(W)
        clean.append((pm.entropy(pm.proba(Zva, mu2)) - pm.entropy(pm.proba(Zva)), float(np.linalg.norm(mu2 - pm.mu, axis=1).max())))
    pm.eps_H, pm.eps_mu = float(np.percentile([c[0] for c in clean], q)), float(np.percentile([c[1] for c in clean], q))

def fit_T(pm, Zv, cv):
    """Temperature of Eq. (7) fitted by minimum negative log-likelihood on the training-period validation set."""
    med = float(np.median(((Zv - Zv.mean(0)) ** 2).sum(1))); best = None
    for f in (1 / 256, 1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1):
        pm.T = med * f; nll = -np.log(pm.proba(Zv)[np.arange(len(cv)), cv] + 1e-12).mean()
        if best is None or nll < best[0]: best = (nll, pm.T)
    return best[1]

def run_proto_stream(Z, seed, windows, rollback=True, adapt=True, eta=0.1, alpha=0.01, tag="", eval_sets=None, ledger=None, nref=256):
    rng = np.random.default_rng(seed); c = cls_of(y, yf)
    pm = PrototypeMemory(Z[tr], c[tr], NF + 2, T=1.0, eta=eta, pi0=0.8, m0=0.2)
    pm.T = fit_T(pm, Z[va], c[va])
    Zva = Z[va]; calibrate(pm, Zva, rng); bw = median_bandwidth(Z[tr], rng=rng)
    dthr = thr_at_fpr(y[va], 1 - pm.proba(Zva)[:, 0], 0.01)   # decision threshold fixed once on training-period validation data (1% FPR)
    Rref = Zva[rng.choice(len(Zva), nref, replace=False)]; per = []; al = up = rb = n_acc = 0; t0 = time.time()
    for k, (Zw, yw) in enumerate(windows):
        p = pm.proba(Zw); s = 1 - p[:, 0]
        per.append(M.macro_f1(yw, (s >= dthr).astype(int)))
        if not adapt: continue
        sub = Zw[rng.choice(len(Zw), min(nref, len(Zw)), replace=False)]
        alarm, stat, thr = drift_test(Rref, sub, bw, n_perm=100, alpha=alpha, rng=rng)
        if alarm:
            al += 1; mu2, acc = pm.propose(Zw); n_acc += sum(acc.values()); bad, dH, sh = pm.rollback_needed(mu2, Zva)
            if bad and rollback: rb += 1
            else: pm.mu = mu2; pm.version += 1; up += 1; Rref = sub
            if ledger is not None:
                ledger.append("adaptation", {"window": k, "mmd2": stat, "thr": thr, "rolled_back": bool(bad and rollback), "dH": dH, "shift": sh}, model_version=f"{tag}-v{pm.version}")
    out = {"per_window": per, "alarms": al, "updates": up, "rollbacks": rb, "accepted_samples": int(n_acc), "T": float(pm.T), "adapt_seconds": time.time() - t0}
    if eval_sets is not None:
        Zc, yc = eval_sets; s = 1 - pm.proba(Zc)[:, 0]; out["final_clean_macro_f1"] = M.macro_f1(yc, (s >= dthr).astype(int)); out["final_clean_auroc"] = M.auroc(yc, s)
    return out

def run_seed(seed):
    seed_all(seed); net = load_net(seed)
    Z = anfl_forward(net, [V1, V2, V3], [I1, I2, I3], A)[0]
    win = [(Z[w], y[w]) for w in weeks]
    led = Ledger(os.path.join(RES, f"ledger_stream_d1_seed{seed}.jsonl")) if seed == 0 else None
    for name, kw in (("ANFL-frozen", {"adapt": False}), ("ANFL-adaptive", {}), ("ANFL-adaptive-no-rollback", {"rollback": False})):
        o = run_proto_stream(Z, seed, win, tag=name, ledger=led if name == "ANFL-adaptive" else None, **kw)
        L(exp="P-stream", dataset="D1", method=name, seed=seed, mean_macro_f1=float(np.mean(o["per_window"])),
          last4_macro_f1=float(np.mean(o["per_window"][-4:])), labels_used=0, **o)
    # R1: periodic retraining with labels every 4 weeks (LightGBM on all static features)
    t0 = time.time(); per = []; Xtr, ytr = XALL[tr], y[tr]; g = B.fit_lgbm(Xtr, ytr, seed=seed, n_estimators=200); lab = 0
    for k, w in enumerate(weeks):
        per.append(M.macro_f1(y[w], g.predict(XALL[w])))
        if (k + 1) % 4 == 0 and k < len(weeks) - 1:
            done = np.concatenate(weeks[k - 3:k + 1]); Xtr, ytr = np.r_[Xtr, XALL[done]], np.r_[ytr, y[done]]; lab += len(done)
            g = B.fit_lgbm(Xtr, ytr, seed=seed, n_estimators=200)
    L(exp="P-stream", dataset="D1", method="R1_periodic_retrain", seed=seed, per_window=per, mean_macro_f1=float(np.mean(per)), last4_macro_f1=float(np.mean(per[-4:])), labels_used=lab, adapt_seconds=time.time() - t0)
    # R1: frozen LightGBM
    g0 = B.fit_lgbm(XALL[tr], y[tr], seed=seed, n_estimators=200); per = [M.macro_f1(y[w], g0.predict(XALL[w])) for w in weeks]
    L(exp="P-stream", dataset="D1", method="R1_frozen_lightgbm", seed=seed, per_window=per, mean_macro_f1=float(np.mean(per)), last4_macro_f1=float(np.mean(per[-4:])), labels_used=0)
    # R1: CADE-style drift detection + retraining on labelled drifting samples (MLP on all static features)
    seed_all(seed); t0 = time.time(); mlp = B.train_torch(B.MLP(XALL.shape[1], 2), XALL[tr], y[tr], epochs=6, seed=seed)
    cade = B.CADE(XALL.shape[1], seed=seed).fit(XALL[tr], y[tr], epochs=4); per = []; lab = 0
    for w in weeks:
        per.append(M.macro_f1(y[w], B.predict_proba(mlp, XALL[w]).argmax(1)))
        dr = w[cade.is_drifting(XALL[w])]
        if len(dr) >= 20:
            lab += len(dr); B.train_torch(mlp, np.r_[XALL[dr], XALL[np.random.default_rng(seed).choice(tr, 4 * len(dr))]], np.r_[y[dr], y[np.random.default_rng(seed).choice(tr, 4 * len(dr))]], epochs=1, seed=seed)
    L(exp="P-stream", dataset="D1", method="R1_CADE_retrain", seed=seed, per_window=per, mean_macro_f1=float(np.mean(per)), last4_macro_f1=float(np.mean(per[-4:])), labels_used=lab, adapt_seconds=time.time() - t0)
    # R1: continual learning with replay (labels of each week arrive after prediction)
    seed_all(seed); t0 = time.time(); rep = B.ReplayContinual(B.train_torch(B.MLP(XALL.shape[1], 2), XALL[tr], y[tr], epochs=6, seed=seed), seed=seed); per = []; lab = 0
    for w in weeks:
        per.append(M.macro_f1(y[w], B.predict_proba(rep.m, XALL[w]).argmax(1))); rep.update(XALL[w], y[w], epochs=1); lab += len(w)
    L(exp="P-stream", dataset="D1", method="R1_replay_continual", seed=seed, per_window=per, mean_macro_f1=float(np.mean(per)), last4_macro_f1=float(np.mean(per[-4:])), labels_used=lab, adapt_seconds=time.time() - t0)
    # R1: Tent (unlabelled entropy minimisation, no safeguard)
    seed_all(seed); t0 = time.time(); tm = B.train_torch(B.MLP(XALL.shape[1], 2), XALL[tr], y[tr], epochs=6, seed=seed); per = []
    for w in weeks:
        per.append(M.macro_f1(y[w], B.predict_proba(tm, XALL[w]).argmax(1))); B.tent_adapt(tm, XALL[w])
    L(exp="P-stream", dataset="D1", method="R1_tent", seed=seed, per_window=per, mean_macro_f1=float(np.mean(per)), last4_macro_f1=float(np.mean(per[-4:])), labels_used=0, adapt_seconds=time.time() - t0)
    # P2: simulated poisoned streams (A2): in weeks 3-8, 40% of each window are malicious files interpolated toward benign
    rng = np.random.default_rng(seed); ben = tr[y[tr] == 0]
    for wgt in (0.5, 0.7, 0.9):
        pw = []
        for k, w in enumerate(weeks):
            if 2 <= k <= 7:
                mal = rng.choice(w[y[w] == 1], int(0.4 * len(w))); bb = rng.choice(ben, len(mal))
                mix = lambda V: (1 - wgt) * V[mal] + wgt * V[bb]
                Zp = anfl_forward(net, [mix(V1), mix(V2), mix(V3)], [I1[mal], I2[mal], I3[mal]], A[mal])[0]
                pw.append((np.r_[Z[w], Zp], np.r_[y[w], np.ones(len(mal), int)]))
            else:
                pw.append((Z[w], y[w]))
        for name, kw in (("ANFL-frozen", {"adapt": False}), ("ANFL-adaptive", {}), ("ANFL-adaptive-no-rollback", {"rollback": False})):
            o = run_proto_stream(Z, seed, pw, eval_sets=(Z[te], y[te]), **kw)
            L(exp="P-poison", dataset="D1", method=name, seed=seed, label="simulated", poison_weight=wgt, poison_share=0.4,
              final_clean_macro_f1=o["final_clean_macro_f1"], final_clean_auroc=o["final_clean_auroc"], alarms=o["alarms"], updates=o["updates"], rollbacks=o["rollbacks"],
              per_window=o["per_window"])

if __name__ == "__main__":
    done = {r[3] for r in L.done() if r[0] == "P-poison"}
    for s in map(int, sys.argv[1:]):
        if s in done: continue
        run_seed(s); print("stream seed", s, "done", flush=True)
