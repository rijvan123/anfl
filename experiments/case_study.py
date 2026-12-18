"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S5 / case study (paper Sect. 5): one packed WinMET sample and its variants: reliability scores, adaptation, top evidence
chain, localised regions and the ledger entry. Uses the seed-0 D2 model. Features and recorded traces only."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
from anfl.paths import WORK  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import sys, os, json, collections, numpy as np, pandas as pd, torch, torch.nn.functional as F
import exp_d2 as E
from d2_lib import D2Net, window_cat_share, CATS
from anfl.models import PrototypeMemory, drift_test, median_bandwidth
from anfl.ledger import Ledger, sha256_file
RES = WORK + "/results"; D = E.D; meta = E.meta
pth = os.path.join(RES, "d2_ANFL_seed0.pt"); net = D2Net(D.X.shape[1], len(E.K)); net.load_state_dict(torch.load(pth)); net.eval()
q_rows = [json.loads(l) for l in open(os.path.join(RES, "d2.jsonl"))]
qhat = [r for r in q_rows if r["exp"] == "D2-conformal" and r["method"] == "ANFL-conformal" and r["seed"] == 0 and r["alpha"] == 0.1
        and r["setting"] == "under-drift" and r["criterion"] == "any-region" and r["subset"] == "all"][0]["q_hat"]
# choose: test split, signature-tagged packer (obf_sig), family among the trained classes, >=1 marked window, >=3 cluster mates
cl = meta.cluster.fillna("")
mates = cl.map(cl[cl != ""].value_counts()).fillna(0)
cand = meta[(meta.split == "test") & (meta.obf_sig == 1) & (E.yfam >= 0) & (E.n_win_marks > 0) & (mates >= 4) & (cl != "")]
i = int(cand.sort_values("sha256").index[0]); m = meta.loc[i]
X, I, T, e, gt = D.graph(i); win = np.where(T == 1)[0]
Xb, Ib, Tb, gb, eb, _ = D.batch([i])
with torch.no_grad(): h, logit, alpha, rho = net(Xb, Ib, Tb, gb, eb, 1)
pred = E.K[int(logit.argmax())]
rng = np.random.default_rng(0); c, p0, win2, rel = E.explain(net, i, rng)
en = rel["ANFL"] / max(rel["ANFL"].max(), 1e-12); gtw = sorted({v for _, v in gt if T[v] == 1})
st = D.strs[i]; sn = {x[1]: x[2] for x in st if x[0] == "s"}; tn = {x[1]: x[2] for x in st if x[0] == "a"}
sig = np.where(T == 4)[0]; techs = collections.defaultdict(list)
for r, u, v in e:
    if r == 6: techs[u].append(v)
uu = torch.as_tensor(np.repeat(sig, len(win))); vv = torch.as_tensor(np.tile(win, len(sig)))
with torch.no_grad(): S = net.gnn.score(h, torch.as_tensor(T), torch.stack([uu, vv])).numpy().reshape(len(sig), len(win))
share = window_cat_share(X[win]); gts = {(a, b) for a, b in gt}
chains = sorted([(float(S[r, k]), int(win[k]), int(s_), int(t)) for r, s_ in enumerate(sig) for t in techs.get(s_, []) for k in range(len(win))], reverse=True)[:3]
top_regions = np.argsort(-en)[:5]
# variants (same S4 variant cluster)
vids = meta.index[(cl == m.cluster)].to_numpy()
with torch.no_grad():
    vp = [E.K[int(net(*D.batch([j])[:4], D.batch([j])[4], 1)[1].argmax())] for j in vids]
# adaptation: family prototypes over pooled graph embeddings, test period in time order (Eqs. 7-9), label-free
def pooled(ids):
    out = []
    with torch.no_grad():
        for b in range(0, len(ids), 128):
            X_, I_, T_, g_, e_, _ = D.batch(ids[b:b + 128]); h_, _, a_, _ = net(X_, I_, T_, g_, e_, len(ids[b:b + 128]))
            out.append(torch.zeros(len(ids[b:b + 128]), h_.shape[1]).index_add(0, g_, a_.unsqueeze(1) * h_).numpy())
    return np.concatenate(out)
trk = E.TR[E.yfam[E.TR] >= 0]; Ztr = pooled(trk); vak = E.VA[E.yfam[E.VA] >= 0]; Zva = pooled(vak)
tek = E.TE[E.yfam[E.TE] >= 0]; tek = tek[np.argsort(meta.date.to_numpy()[tek], kind="stable")]; Zte = pooled(tek)
pm = PrototypeMemory(Ztr, E.yfam[trk], len(E.K), T=float(np.median(((Ztr - Ztr.mean(0)) ** 2).sum(1))), eta=0.1)
cal = []
for _ in range(40):
    W = Zva[rng.choice(len(Zva), 256, replace=False)]; mu2, _ = pm.propose(W)
    cal.append((pm.entropy(pm.proba(Zva, mu2)) - pm.entropy(pm.proba(Zva)), float(np.linalg.norm(mu2 - pm.mu, axis=1).max())))
pm.eps_H, pm.eps_mu = float(np.percentile([a for a, _ in cal], 99)), float(np.percentile([b for _, b in cal], 99))
bw = median_bandwidth(Ztr, rng=rng); Rref = Zva[rng.choice(len(Zva), 256, replace=False)]
zi = Zte[list(tek).index(i)][None]; before = E.K[int(pm.proba(zi).argmax())]
led = Ledger(os.path.join(RES, "ledger_case_study.jsonl")); events = []
for k in range(0, len(Zte), 500):
    W = Zte[k:k + 500]; sub = W[rng.choice(len(W), min(256, len(W)), replace=False)]
    al, stat, thr = drift_test(Rref, sub, bw, n_perm=100, alpha=0.01, rng=rng)
    if al:
        mu2, acc = pm.propose(W); bad, dH, sh = pm.rollback_needed(mu2, Zva)
        if not bad: pm.mu = mu2; pm.version += 1; Rref = sub
        events.append({"window": k // 500, "mmd2": float(stat), "rolled_back": bool(bad)})
        led.append("adaptation", {"window": k // 500, "mmd2": float(stat), "thr": float(thr), "rolled_back": bool(bad), "dH": float(dH), "shift": float(sh)}, model_version=f"d2-proto-v{pm.version}")
after = E.K[int(pm.proba(zi).argmax())]
entry_head = led.append("explanation", {"sample_sha256": m.sha256, "model_sha256": sha256_file(pth), "predicted_family": pred,
    "top_regions": [int(win[j]) for j in top_regions], "q_hat": qhat, "conformal_set_size": int((en >= qhat).sum()),
    "top_chain": [chains[0][1], chains[0][2], chains[0][3]] if chains else None}, model_version=f"d2-seed0-proto-v{pm.version}")
out = {"label": "measured", "sample_sha256": m.sha256, "family_avclass": m.family, "cape_family": m.cape_family, "packer_evidence": {"obf_sig": int(m.obf_sig), "obf_entropy": int(m.obf_entropy), "max_section_entropy": m.max_section_entropy, "peid": m.peid},
       "cluster": m.cluster, "n_variants_in_cluster": int(len(vids)), "variant_predictions": dict(collections.Counter(vp)),
       "variant_splits": dict(collections.Counter(meta.split[vids])), "predicted_family": pred, "p_pred": p0,
       "n_windows": int(len(win)), "n_marked_windows": len(gtw), "rho_windows": {"mean": float(rho.numpy()[win].mean()), "min": float(rho.numpy()[win].min()), "max": float(rho.numpy()[win].max())},
       "view_reliability_indicators_mean": I[win].mean(0).tolist(),
       "top_chains": [{"score": s_, "window": int(w), "window_top_category": CATS[int(share[list(win).index(w)].argmax())], "signature": sn[s], "technique": tn.get(t), "corroborated_by_G-b": (s, w) in gts} for s_, w, s, t in chains],
       "top5_regions": [{"window": int(win[j]), "relevance_norm": float(en[j]), "rho": float(rho.numpy()[win[j]]), "marked": bool(j in set(np.searchsorted(win, gtw))),
                         "categories": {CATS[q]: round(float(share[j, q]), 2) for q in np.argsort(-share[j])[:3]}} for j in top_regions],
       "conformal_alpha0.1_any_region": {"q_hat": qhat, "set_size": int((en >= qhat).sum()), "covers_a_marked_window": bool(any(en[np.searchsorted(win, gtw)] >= qhat))},
       "adaptation": {"windows_of_500": int(np.ceil(len(Zte) / 500)), "alarms": len(events), "updates": int(sum(not x["rolled_back"] for x in events)), "rollbacks": int(sum(x["rolled_back"] for x in events)),
                      "family_before": before, "family_after": after, "events": events},
       "ledger_entry_head": entry_head, "ledger_verify": Ledger.verify(Ledger.load(os.path.join(RES, "ledger_case_study.jsonl")))}
json.dump(out, open(os.path.join(RES, "case_study.json"), "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str)[:4000])

# ---- deletion / insertion curves (Fig. 7c), seed-0 model, the fixed 60-graph heavy subset of the test localisation set
loc = pd.read_parquet(os.path.join(RES, "d2_loc_seed0.parquet")); hv = loc[(loc.split == "test") & loc.heavy].i.to_numpy()
fr = np.linspace(0, 1, 11); curves = collections.defaultdict(lambda: {"deletion": [], "insertion": []})
for gi in hv:
    c_, p_, w_, rel_ = E.explain(net, int(gi), np.random.default_rng(0), heavy=True); n = int(D.no[gi + 1] - D.no[gi])
    for name, r_ in rel_.items():
        od = np.argsort(-r_); dm, im = [], []
        for f in fr:
            k = int(round(f * len(w_))); a_ = np.ones(n); a_[w_[od[:k]]] = 0; dm.append(a_); b_ = np.ones(n); b_[w_] = 0; b_[w_[od[:k]]] = 1; im.append(b_)
        with torch.no_grad():
            Xm, Im, Tm, gm, em = E.window_mask_batch(int(gi), dm + im); p = F.softmax(net(Xm, Im, Tm, gm, em, 22)[1], 1)[:, c_].numpy()
        curves[name]["deletion"].append(p[:11].tolist()); curves[name]["insertion"].append(p[11:].tolist())
json.dump({k: {"deletion": np.mean(v["deletion"], 0).tolist(), "insertion": np.mean(v["insertion"], 0).tolist(), "n_graphs": len(v["deletion"]), "label": "measured"} for k, v in curves.items()},
          open(os.path.join(RES, "d2_faithfulness_curves_seed0.json"), "w"), indent=1)
print("curves done", len(hv))
