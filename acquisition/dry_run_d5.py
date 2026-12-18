"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S4 dry run on a 5% sample-level subset of D5 MemMal-D2024 (real data; memory view V5 only).
Exercises loading/cleaning, per-family temporal split, leakage check, reliability indicators, R0 (LightGBM),
ANFL encoder + gate + prototypes, MMD drift test, label-free update with rollback, and the ledger.
Numbers produced here are pipeline checks, not results."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, pandas as pd, torch, lightgbm as lgb
from anfl.data import memmal
from anfl.reliability import MemoryIndicators
from anfl.models import ANFLNet, loss_cls, loss_variant_contrast, PrototypeMemory, drift_test, median_bandwidth, n_params
from anfl.ledger import Ledger, sha256_file
from anfl.metrics import macro_f1

csv_dir, out_dir, frac = sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
seed = 0; rng = np.random.default_rng(seed); torch.manual_seed(seed)
os.makedirs(out_dir, exist_ok=True); L = Ledger(os.path.join(out_dir, "ledger_dryrun_d5.jsonl"))
mf, bf = os.path.join(csv_dir, "All Malware Samples-Combined2006-2021.csv"), os.path.join(csv_dir, "All Benign Samples-combined.csv")
for f in (mf, bf): L.append("input", {"file": os.path.basename(f), "sha256": sha256_file(f)})
t0 = time.time()
df, feats, log = memmal.load(mf, bf)
df["split"] = memmal.temporal_family_split(df, seed=seed)
# 5% subset at sample level (whole samples kept)
mal_ids = np.array(df.loc[df.y_det == 1, "sample"].unique(), dtype=object); ben_ids = np.array(df.loc[df.y_det == 0, "sample"].unique(), dtype=object)
keep = set(rng.choice(mal_ids, max(1, int(frac * len(mal_ids))), replace=False)) | set(rng.choice(ben_ids, int(frac * len(ben_ids)), replace=False))
d = df[df["sample"].isin(keep)].reset_index(drop=True)
# leakage check: no sample in two splits
leak = int(d.groupby("sample")["split"].nunique().gt(1).sum())
fams = sorted(d.loc[d.y_det == 1, "family"].unique()); cmap = {f: i + 1 for i, f in enumerate(fams)}; cmap["Benign"] = 0
d["y"] = d["family"].map(cmap).astype(int)
X = np.log1p(np.clip(d[feats].to_numpy(np.float64), 0, None)).astype(np.float32)
tr, va, te = (d.split == "train").to_numpy(), (d.split == "val").to_numpy(), (d.split == "test").to_numpy()
mu_, sd_ = X[tr].mean(0), X[tr].std(0) + 1e-6; Xs = (X - mu_) / sd_                 # scaler fitted on train only
ind = MemoryIndicators().fit(X[tr], feats); I = ind.transform(X)
y = d["y"].to_numpy(); C = len(cmap)
L.append("split", {"rows": len(d), "train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "leaking_samples": leak, "classes": C})
# R0 LightGBM
gbm = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1).fit(Xs[tr], y[tr])
f1_gbm = macro_f1(y[te], gbm.predict(Xs[te]))
# ANFL (single memory view)
net = ANFLNet([Xs.shape[1]], [I.shape[1]], C, d=64); opt = torch.optim.Adam(net.parameters(), 1e-3)
Xt, It, yt = torch.tensor(Xs), torch.tensor(I), torch.tensor(y)
clus = torch.tensor(pd.factorize(d["year"].fillna(-1).astype(int).astype(str) + d["family"])[0])   # proxy clusters: family-year
av = torch.ones(len(d), 1); idx = np.where(tr)[0]
for ep in range(15):
    rng.shuffle(idx)
    for b in range(0, len(idx), 256):
        j = torch.tensor(idx[b:b + 256]); z, rho, beta, H = net([Xt[j]], [It[j]], av[j])
        yfam = yt[j].clone(); yfam[yfam == 0] = -1
        l = loss_cls(net.det(z), (yt[j] > 0).long(), net.cls(z), yt[j]) + 0.1 * loss_variant_contrast(z, yfam, clus[j])
        opt.zero_grad(); l.backward(); opt.step()
net.eval()
with torch.no_grad(): Z = net([Xt], [It], av)[0].numpy()
f1_head = macro_f1(y[te], net.cls(torch.tensor(Z[te])).argmax(1).numpy())
L.append("model", {"params": n_params(net), "epochs": 15}, model_version="v0")
# prototype memory, drift trigger and rollback on the time-ordered test stream
pm = PrototypeMemory(Z[tr], y[tr], C, T=float(np.median(((Z[tr] - Z[tr].mean(0)) ** 2).sum(1))), eta=0.1, pi0=0.6, m0=0.1)
Vpx = Z[va]; bw = median_bandwidth(Z[tr])
# rollback bounds: 99th percentile over clean validation windows (from the training period)
clean = []
for _ in range(30):
    W = Z[va][rng.choice(va.sum(), min(64, va.sum()), replace=False)]; mu2, _ = pm.propose(W)
    clean.append((pm.entropy(pm.proba(Vpx, mu2)) - pm.entropy(pm.proba(Vpx)), float(np.linalg.norm(mu2 - pm.mu, axis=1).max())))
pm.eps_H, pm.eps_mu = float(np.percentile([c[0] for c in clean], 99)), float(np.percentile([c[1] for c in clean], 99))
f1_frozen = macro_f1(y[te], pm.proba(Z[te]).argmax(1))
order = np.argsort(d.loc[te, "year"].fillna(9999).to_numpy() * 100 + d.loc[te, "month"].fillna(99).to_numpy(), kind="stable")
Zte = Z[te][order]; R = Z[va][:64]; alarms = rollbacks = updates = 0
for w0 in range(0, len(Zte) - 32, 64):
    W = Zte[w0:w0 + 64]
    alarm, stat, thr = drift_test(R, W, bw, n_perm=100, alpha=0.01, rng=rng)
    if alarm:
        alarms += 1; mu2, acc = pm.propose(W); rb, dH, sh = pm.rollback_needed(mu2, Vpx)
        if rb: rollbacks += 1
        else:
            pm.mu = mu2; pm.version += 1; updates += 1; R = W
        L.append("adaptation", {"window": w0, "mmd2": stat, "thr": thr, "rollback": bool(rb), "dH": dH, "shift": sh}, model_version=f"v{pm.version}")
f1_adapt = macro_f1(y[te], pm.proba(Z[te]).argmax(1))
entries = Ledger.load(L.path); intact = Ledger.verify(entries) == -1
bad = json.loads(json.dumps(entries)); bad[1]["event"]["payload"]["rows"] = -1; tamper_detected = Ledger.verify(bad) == 1
res = {"status": "DRY RUN (pipeline check, 5% subset, 1 seed) - not a result", "load_log": log, "subset_rows": len(d),
       "classes": C, "leaking_samples": leak, "params_anfl": n_params(net), "dry_macroF1": {"R0_lightgbm": f1_gbm,
       "anfl_head": f1_head, "anfl_prototypes_frozen": f1_frozen, "anfl_prototypes_adapted": f1_adapt},
       "stream": {"windows_alarm": alarms, "updates": updates, "rollbacks": rollbacks, "eps_H": pm.eps_H, "eps_mu": pm.eps_mu},
       "ledger": {"events": len(entries), "intact": intact, "tamper_detected": tamper_detected}, "seconds": round(time.time() - t0, 1)}
json.dump(res, open(os.path.join(out_dir, "dry_run_d5_summary.json"), "w"), indent=2, default=float); print(json.dumps(res, indent=2, default=float))
