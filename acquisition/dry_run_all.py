"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S4 dry run on 5% subsets of D1 EMBER2024, D2 WinMET and D3 Quo Vadis (real data, 1 seed).
Exercises every protocol and every model tier (R0, R1, R2, ANFL) end to end. Numbers are PIPELINE CHECKS, not results,
and must not be quoted. Simulated protocols (P-missing, P-tamper) are labelled 'simulated'.
Usage: python -I dry_run_s4.py PARSED_ROOT INDEX_DIR OUT_DIR PKG_DIR CROSSWALK_FULL [frac=0.05]"""
import sys, os, json, gzip, glob, time, hashlib, collections
PARSED, IDX, OUT, PKG, CWF = sys.argv[1:6]
FRAC = float(sys.argv[6]) if len(sys.argv) > 6 else 0.05
sys.path.insert(0, PKG)
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from anfl import baselines as B, protocols as P, metrics as M
from anfl.models import (ANFLNet, loss_cls, loss_variant_contrast, loss_infonce, PrototypeMemory, drift_test,
                         median_bandwidth, HeteroGNN, top_k_chains, integrated_gradients, conformal_threshold, n_params)
from anfl.ledger import Ledger, sha256_file
SEED = 0; rng = np.random.default_rng(SEED); torch.manual_seed(SEED); torch.set_num_threads(2)
os.makedirs(OUT, exist_ok=True)
LP = os.path.join(OUT, "ledger_dryrun_s4.jsonl")
if os.path.exists(LP): os.remove(LP)
L = Ledger(LP); RES = {"status": "DRY RUN (pipeline check, %.0f%% subsets, 1 seed): NOT RESULTS, do not quote" % (100 * FRAC)}
T0 = time.time()
def keep(sha, frac=FRAC):
    return int.from_bytes(hashlib.blake2b(sha.encode(), key=b"anfl-dry", digest_size=8).digest(), "big") / 2 ** 64 < frac
def tr_scale(X, tr):
    X = np.sign(X) * np.log1p(np.abs(X)); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    return ((X - mu) / sd).astype(np.float32)
def safe(f, *a):
    try: return f(*a)
    except Exception as e: return "n/a (%s)" % type(e).__name__
def done(name, obj):
    RES[name] = obj; RES["seconds"] = round(time.time() - T0, 1)
    json.dump(RES, open(os.path.join(OUT, "dry_run_s4_summary.json"), "w"), indent=1, default=float)
    print(name, json.dumps(obj, default=float)[:1500], flush=True)

# ======================================================================= D1 EMBER2024
def d1():
    idx = pd.read_parquet(os.path.join(IDX, "D1_index.parquet"))
    d = idx[idx.sha256.map(keep)].copy().reset_index(drop=True)
    L.append("input", {"dataset": "D1", "index_sha256": sha256_file(os.path.join(IDX, "D1_index.parquet")), "rows": len(d)})
    # load vectors for the subset (thrember v3, 2568 dims) and capa bags
    from thrember.features import PEFeatureExtractor
    from anfl.data.ember import block_slices, V1_BLOCKS, V2_BLOCKS
    sl = block_slices(PEFeatureExtractor())
    X = np.zeros((len(d), 2568), np.float32); caps = [None] * len(d)
    pos = {s: i for i, s in enumerate(d.sha256)}
    for mem, g in d.groupby("member"):
        A = np.load(os.path.join(PARSED, "D1", f"X_{mem}.npy"), mmap_mode="r"); X[g.index] = A[g.row.to_numpy()]
        want = set(g.sha256)
        for l in gzip.open(os.path.join(PARSED, "D1", f"extra_{mem}.jsonl.gz"), "rt"):
            r = json.loads(l)
            if r["sha256"] in want: caps[pos[r["sha256"]]] = r["caps"] + ["ttp:" + t for t in r["ttps_active"]]
    v1 = np.concatenate([np.arange(*sl[b]) for b in V1_BLOCKS]); v2 = np.concatenate([np.arange(*sl[b]) for b in V2_BLOCKS])
    tr = (d.split == "train").to_numpy(); va = (d.split == "val").to_numpy(); te = (d.split == "test").to_numpy(); ch = (d.split == "challenge").to_numpy()
    vocab = {c: i for i, (c, _) in enumerate(collections.Counter(c for c, t in zip(caps, tr) if t for c in (c or [])).most_common(512))}
    X3 = np.zeros((len(d), len(vocab)), np.float32)
    for i, cs in enumerate(caps):
        for c in cs or []:
            if c in vocab: X3[i, vocab[c]] = 1
    Xs = tr_scale(X, tr); y = d.label.to_numpy().astype(int)
    leak = P.leakage_check(d, "sha256", "split")
    L.append("split", {"dataset": "D1", "train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "challenge": int(ch.sum()), "leak": leak})
    out = {"rows": len(d), "train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum()), "challenge": int(ch.sum()),
           "leaking_sha256": leak, "capa_vocab": len(vocab)}
    # ---- R0
    gbm = B.fit_lgbm(Xs[tr][:, np.r_[v1, v2]], y[tr], n_estimators=200)
    s_gbm = gbm.predict_proba(Xs[:, np.r_[v1, v2]])[:, 1]
    xg = B.fit_xgb(Xs[tr][:, np.r_[v1, v2]], y[tr], n_estimators=200); s_xgb = xg.predict_proba(Xs[:, np.r_[v1, v2]])[:, 1]
    mlp = B.train_torch(B.MLP(len(v1), 2), Xs[tr][:, v1], y[tr], epochs=5); s_mlp = B.predict_proba(mlp, Xs[:, v1])[:, 1]
    r0 = {"lgbm_auroc_test": M.auroc(y[te], s_gbm[te]), "xgb_auroc_test": M.auroc(y[te], s_xgb[te]),
          "mlp_v1_auroc_test": M.auroc(y[te], s_mlp[te]), "lgbm_tpr_at_1pct_fpr": safe(M.tpr_at_fpr, y[te], s_gbm[te], 0.01)}
    # ---- ANFL (3 views, reliability gates, variant contrast)
    rel = d[[c for c in d.columns if c.startswith("rel_")]].fillna(0).to_numpy(np.float32)
    rel = (rel - rel[tr].mean(0)) / (rel[tr].std(0) + 1e-6)
    i1 = [c for c in d.columns if c.startswith("rel_")]
    I1 = rel; I2 = rel[:, [i1.index("rel_file_entropy"), i1.index("rel_max_section_entropy"), i1.index("rel_share_high_entropy")]]
    I3 = rel[:, [i1.index("rel_capa_empty"), i1.index("rel_max_section_entropy")]]
    avail = np.stack([np.ones(len(d)), np.ones(len(d)), (X3.sum(1) > 0).astype(float)], 1).astype(np.float32)
    fam = d.family.where(d.label == 1, "")
    topf = [f for f, n in fam[tr & (fam != "")].value_counts().items() if n >= 20][:30]
    fmap = {f: i for i, f in enumerate(topf)}; yf = fam.map(lambda f: fmap.get(f, -1)).to_numpy()
    clus = torch.tensor(pd.factorize(d.cluster.fillna("none"))[0])
    net = ANFLNet([len(v1), len(v2), X3.shape[1]], [I1.shape[1], I2.shape[1], I3.shape[1]], max(len(topf), 1), d=64)
    opt = torch.optim.AdamW(net.parameters(), 1e-3)
    V = [torch.tensor(Xs[:, v1]), torch.tensor(Xs[:, v2]), torch.tensor(X3)]; I = [torch.tensor(I1), torch.tensor(I2), torch.tensor(I3)]
    A = torch.tensor(avail); yt = torch.tensor(y); yft = torch.tensor(yf); ids = np.where(tr)[0]
    for ep in range(4):
        rng.shuffle(ids)
        for b in range(0, len(ids), 256):
            j = torch.tensor(ids[b:b + 256]); z, rho, beta, H = net([v[j] for v in V], [i[j] for i in I], A[j])
            l = loss_cls(net.det(z), yt[j], net.cls(z), yft[j]) + 0.1 * loss_variant_contrast(z, yft[j], clus[j]) \
                + 0.05 * loss_infonce(H[:, 0], H[:, 2])
            opt.zero_grad(); l.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        Z, rho, beta, _ = net(V, I, A); s_anfl = F.softmax(net.det(Z), 1)[:, 1].numpy(); Z = Z.numpy()
    L.append("model", {"dataset": "D1", "anfl_params": n_params(net)}, model_version="d1-v0")
    anfl = {"params": n_params(net), "auroc_test": M.auroc(y[te], s_anfl[te]), "ece_test": M.ece(np.stack([1 - s_anfl[te], s_anfl[te]], 1), y[te]),
            "mean_beta_views": beta.mean(0).numpy().round(3).tolist()}
    # ---- P-base-rate, P-challenge, P-obfuscated, P-variant
    br = {}
    for pi in P.BASE_RATES:
        k = P.base_rate_subsample(np.where(te)[0], y[te], pi, SEED)
        br[str(pi)] = {"n": len(k), "anfl_auroc": M.auroc(y[k], s_anfl[k]), "lgbm_auroc": M.auroc(y[k], s_gbm[k])}
    chi = P.challenge_protocol(d)
    pch = {"n": len(chi), "anfl_auroc": M.auroc(y[chi], s_anfl[chi]), "lgbm_auroc": M.auroc(y[chi], s_gbm[chi])}
    ob = te & (d.obf_tag == 1).to_numpy()
    mo, mr = ob & (y == 1), te & ~ob & (y == 1)
    pob = {"n_obf_test": int(ob.sum()), "n_obf_malicious": int(mo.sum()), "anfl_tpr_obf_at_0.5": float((s_anfl[mo] > 0.5).mean()) if mo.any() else "n/a",
           "anfl_tpr_rest_at_0.5": float((s_anfl[mr] > 0.5).mean()), "note": "packer-tagged files are almost all malicious, so AUROC is undefined on the subset"}
    vt = (d.vsplit == "test").to_numpy()
    pv = {"variant_test_samples": int(vt.sum()), "variant_test_clusters": int(d.loc[vt, "cluster"].nunique()),
          "anfl_det_recall_unseen_clusters": float((s_anfl[vt] > 0.5).mean()) if vt.any() else "n/a"}
    # ---- P-missing (simulated): drop views at 30%
    am = P.mask_views(avail.astype(bool), 0.3, SEED).astype(np.float32)
    with torch.no_grad():
        Zm = net(V, I, torch.tensor(am))[0]; s_m = F.softmax(net.det(Zm), 1)[:, 1].numpy()
    pm_ = {"simulated": True, "rate": 0.3, "anfl_auroc_test": M.auroc(y[te], s_m[te])}
    # ---- P-stream: prototype memory (detection prototypes: benign / malicious), drift test, adapt / rollback
    pm = PrototypeMemory(Z[tr], y[tr], 2, T=float(np.median(((Z[tr] - Z[tr].mean(0)) ** 2).sum(1))), eta=0.1, pi0=0.6, m0=0.1)
    Vpx = Z[va]; bw = median_bandwidth(Z[tr], rng=rng); clean = []
    for _ in range(20):
        W = Z[va][rng.choice(va.sum(), min(64, va.sum()), replace=False)]; mu2, _ = pm.propose(W)
        clean.append((pm.entropy(pm.proba(Vpx, mu2)) - pm.entropy(pm.proba(Vpx)), float(np.linalg.norm(mu2 - pm.mu, axis=1).max())))
    pm.eps_H, pm.eps_mu = float(np.percentile([c[0] for c in clean], 99)), float(np.percentile([c[1] for c in clean], 99))
    R = Z[va][:128]; al = up = rb_ = 0; f_frozen = M.macro_f1(y[te], pm.proba(Z[te]).argmax(1))
    for w in P.stream_windows(d, "split", "week_id", "test"):
        W = Z[w]
        alarm, stat, thr = drift_test(R, W[:128], bw, n_perm=50, alpha=0.01, rng=rng)
        if alarm:
            al += 1; mu2, acc = pm.propose(W); rb, dH, sh = pm.rollback_needed(mu2, Vpx)
            if rb: rb_ += 1
            else: pm.mu = mu2; pm.version += 1; up += 1; R = W[:128]
            L.append("adaptation", {"dataset": "D1", "mmd2": stat, "thr": thr, "rollback": bool(rb)}, model_version=f"d1-v{pm.version}")
    stream = {"windows": len(P.stream_windows(d, "split", "week_id", "test")), "alarms": al, "updates": up, "rollbacks": rb_,
              "macroF1_frozen": f_frozen, "macroF1_adapted": M.macro_f1(y[te], pm.proba(Z[te]).argmax(1))}
    # ---- R1 comparators (one window each, exercised end to end)
    wins = P.stream_windows(d, "split", "week_id", "test")
    tent = B.tent_adapt(B.train_torch(B.MLP(len(v1), 2), Xs[tr][:, v1], y[tr], epochs=3), Xs[wins[0]][:, v1])
    cade = B.CADE(len(v1)).fit(Xs[tr][:, v1], y[tr], epochs=3)
    rep = B.ReplayContinual(B.train_torch(B.MLP(len(v1), 2), Xs[tr][:, v1], y[tr], epochs=3)); rep.update(Xs[wins[0]][:, v1], y[wins[0]], epochs=1)
    per = B.PeriodicRetrain(lambda X_, y_: B.fit_lgbm(X_, y_, n_estimators=50), period=1)
    per.step(None, Xs[np.r_[np.where(tr)[0], wins[0]]][:, v1], y[np.r_[np.where(tr)[0], wins[0]]])
    r1 = {"tent_auroc_test": M.auroc(y[te], B.predict_proba(tent, Xs[te][:, v1])[:, 1]),
          "cade_drift_share_test": float(cade.is_drifting(Xs[te][:, v1]).mean()), "cade_drift_share_val": float(cade.is_drifting(Xs[va][:, v1]).mean()),
          "replay_auroc_test": M.auroc(y[te], B.predict_proba(rep.m, Xs[te][:, v1])[:, 1]), "periodic_retrain": "exercised"}
    # ---- localization (IG on V2 regions) + conformal threshold
    igs = []
    for i in np.where(te)[0][:16]:
        def f(xb, i=i):
            n = xb.shape[0]; rep = lambda t: t[i:i + 1].expand(n, -1)
            return F.softmax(net.det(net([rep(V[0]), xb, rep(V[2])], [rep(I[0]), rep(I[1]), rep(I[2])], rep(A))[0]), 1)[:, 1]
        igs.append(integrated_gradients(f, V[1][i], torch.zeros_like(V[1][i]), steps=16))
    ig = torch.stack(igs)
    qhat = conformal_threshold(np.abs(ig.detach().numpy()).max(1), 0.1)
    loc = {"ig_shape": list(ig.shape), "conformal_qhat_alpha0.1": float(qhat), "note": "relevance over V2 regions; ground truth = packer tags (P-obfuscated)"}
    # ---- R2 explainer: SHAP on LightGBM
    sh = B.shap_tree(gbm, Xs[te][:, np.r_[v1, v2]], 50)
    done("D1_EMBER2024", {**out, "R0": r0, "ANFL": anfl, "P_base_rate": br, "P_challenge": pch, "P_obfuscated": pob,
                          "P_variant": pv, "P_missing": pm_, "P_stream": stream, "R1": r1, "localization": loc,
                          "R2_shap_shape": list(np.asarray(sh).shape)})

# ======================================================================= D2 WinMET (graphs, sequences)
def d2():
    idx = pd.read_parquet(os.path.join(IDX, "D2_index.parquet"))
    d = idx[idx.sha256.map(keep)].copy().reset_index(drop=True); want = set(d.sha256)
    cw = pd.read_csv(CWF).dropna(subset=["v20.1_id"]); cw = dict(zip(cw.old_id, cw["v20.1_id"]))
    graphs, seqs = {}, {}
    for f in sorted(glob.glob(os.path.join(PARSED, "D2", "winmet_v*_graphs.jsonl.gz"))):
        for l in gzip.open(f, "rt"):
            if l[12:76] in want or json.loads(l)["sha256"] in want:
                g = json.loads(l); graphs[g["sha256"]] = g
    for f in sorted(glob.glob(os.path.join(PARSED, "D2", "winmet_v*_extra.jsonl.gz"))):
        for l in gzip.open(f, "rt"):
            r = json.loads(l)
            if r["sha256"] in want: seqs[r["sha256"]] = r["api_seq"]
    L.append("input", {"dataset": "D2", "rows": len(d), "graphs": len(graphs)})
    tr = d.split == "train"; te = d.split == "test"
    # node features: type one-hot + hashed name/category buckets (32) + log counts
    TYPES = ["capability", "process", "api_window", "network_event", "file_registry_event", "signature", "attack_technique"]
    catv = collections.Counter(k for s in d.sha256[tr] if s in graphs for n in graphs[s]["nodes"] if n[0] == "api_window" for k in n[1]["cats"])
    catv = {c: i for i, (c, _) in enumerate(catv.most_common(32))}
    def feats(g):
        X = np.zeros((len(g["nodes"]), 7 + 32 + 64 + 2), np.float32)
        for i, (t, a) in enumerate(g["nodes"]):
            X[i, TYPES.index(t)] = 1
            if t == "api_window":
                tot = sum(a["cats"].values()) or 1
                for c, n in a["cats"].items():
                    if c in catv: X[i, 7 + catv[c]] = n / tot
            nm = a.get("name") or a.get("id") or ""
            X[i, 39 + int(hashlib.md5(str(nm).encode()).hexdigest(), 16) % 64] = 1
            X[i, 103] = np.log1p(a.get("n_calls", a.get("count", 0)) or 0); X[i, 104] = float(a.get("severity") or 0) / 5
        return X
    def tens(g):
        E = {int(r): torch.tensor(np.array(e, dtype=np.int64).T.reshape(2, -1)) for r, e in g["edges"].items()}
        return torch.tensor(feats(g)), E, torch.tensor([TYPES.index(t) for t, _ in g["nodes"]])
    gnn = HeteroGNN(105, 9, 7, d=32, layers=2); opt = torch.optim.Adam(gnn.parameters(), 1e-3)
    trg = [graphs[s] for s in d.sha256[tr] if s in graphs and graphs[s]["gt_marks"]][:300]
    teg = [graphs[s] for s in d.sha256[te] if s in graphs and graphs[s]["gt_marks"]][:100]
    def pairs(g):
        """positives = G-b marks (signature -> window/process), negatives = same signature to unmarked windows/processes."""
        pos = [tuple(p) for p in g["gt_marks"]]; ps = set(pos)
        tg = [i for i, (t, _) in enumerate(g["nodes"]) if t in ("api_window", "process")]
        neg = [(s, w) for s, _ in pos for w in rng.choice(tg, min(3, len(tg)), replace=False) if (s, int(w)) not in ps]
        return pos, [(s, int(w)) for s, w in neg]
    for ep in range(3):
        for g in trg:
            X, E, ty = tens(g); E = B.drop_cross_view(E) if False else E
            pos, neg = pairs(g)
            if not neg: continue
            h = gnn(X, E); pr = torch.tensor(pos + neg).T
            lab = torch.tensor([1.0] * len(pos) + [0.0] * len(neg))
            loss = F.binary_cross_entropy(gnn.score(h, ty, pr), lab)
            opt.zero_grad(); loss.backward(); opt.step()
    # held-out link ranking (P-correlation / P-localization on held-out graphs) + PMI baseline
    ap_g, ap_r, chains_n = [], [], []
    from sklearn.metrics import average_precision_score
    for g in teg:
        X, E, ty = tens(g); pos, neg = pairs(g)
        if not neg: continue
        with torch.no_grad():
            h = gnn(X, E); s = gnn.score(h, ty, torch.tensor(pos + neg).T).numpy()
        lab = [1] * len(pos) + [0] * len(neg); ap_g.append(average_precision_score(lab, s)); ap_r.append(np.mean(lab))
        es = {}
        for r, e in E.items():
            if e.numel():
                sc = gnn.score(h, ty, e).detach().numpy()
                for (u, w), v in zip(e.T.tolist(), sc): es[(u, w)] = float(v)
        chains_n.append(len(top_k_chains(len(g["nodes"]), es, [t == "attack_technique" for t, _ in g["nodes"]], k=5, max_len=3)))
    # R2 PMI: signature name ↔ API category co-occurrence across training graphs
    docs_a, docs_b = [], []
    for g in trg:
        docs_a.append({a["name"] for t, a in g["nodes"] if t == "signature"}); docs_b.append({c for t, a in g["nodes"] if t == "api_window" for c in a["cats"]})
    pmi = B.pmi_scores(*B.cooccurrence_tables(docs_a, docs_b))
    # R2 GNNExplainer on one graph; GNN without cross-view edges
    X, E, ty = tens(teg[0]) if teg else tens(trg[0])
    mask = B.gnnexplainer_edge_mask(gnn, X, E, lambda h: h.sum(), epochs=10)
    # R0 sequence model (Nebula-style) on API sequences for family attribution
    fam = d.family.where(d.family != "", None); topf = [f for f, n in fam[tr].value_counts().items() if n >= 10][:20]
    fm = {f: i for i, f in enumerate(topf)}; ok = fam.isin(topf).to_numpy()
    vocab = B.build_vocab([seqs.get(s, []) for s in d.sha256[tr & ok]])
    tok = B.encode_seqs([seqs.get(s, []) for s in d.sha256], vocab, 256); yy = fam.map(lambda f: fm.get(f, -1)).to_numpy()
    sm = B.train_torch(B.SeqModel(len(vocab) + 2, max(len(topf), 2), d=32, max_len=256), tok[(tr & ok).to_numpy()], yy[(tr & ok).to_numpy()], epochs=3)
    p = B.predict_proba(sm, tok[(te & ok).to_numpy()]).argmax(1)
    att = sm.token_attention(torch.tensor(tok[:4]))
    done("D2_WinMET", {"rows": len(d), "graphs": len(graphs), "train_graphs_with_marks": len(trg), "test_graphs_with_marks": len(teg),
                       "gnn_params": n_params(gnn), "Gb_link_AP_heldout": float(np.mean(ap_g)) if ap_g else "n/a",
                       "Gb_link_AP_random": float(np.mean(ap_r)) if ap_r else "n/a", "mean_chains_per_graph": float(np.mean(chains_n)) if chains_n else 0,
                       "R2_pmi_pairs": len(pmi), "R2_gnnexplainer_relations": len(mask),
                       "R0_seq_families": len(topf), "R0_seq_macroF1_test": safe(M.macro_f1, yy[(te & ok).to_numpy()], p),
                       "R2_attention_shape": list(att.shape),
                       "P_temporal_fallback_for_D4": "WinMET time split 60/20/20 by collection date",
                       "leaking_sha256": P.leakage_check(d, "sha256", "split")})

# ======================================================================= D3 Quo Vadis
def d3():
    j = pd.read_parquet(os.path.join(IDX, "D3_index.parquet"))
    d = j[j.sha256.map(keep) & (j.has_static == 1)].copy().reset_index(drop=True)
    Xs_ = {s: np.load(os.path.join(PARSED, "D3", f"qv_static_X_{s}.npy"), mmap_mode="r") for s in ("train", "test")}
    X = np.stack([Xs_[sp][int(r)] for sp, r in zip(d.split_static, d.static_row)])
    seqs = {}; want = set(d.sha256)
    for l in gzip.open(os.path.join(PARSED, "D3", "qv_speakeasy_extra.jsonl.gz"), "rt"):
        r = json.loads(l)
        if r["sha256"] in want: seqs[r["sha256"]] = r["api_seq"]
    tr = (d.split == "train").to_numpy(); te = (d.split == "test").to_numpy(); y = d.label.to_numpy()
    Xs = tr_scale(X.astype(np.float32), tr)
    gbm = B.fit_lgbm(Xs[tr], y[tr], n_estimators=200); s = gbm.predict_proba(Xs)[:, 1]
    vocab = B.build_vocab([seqs.get(x, []) for x in d.sha256[tr]]); tok = B.encode_seqs([seqs.get(x, []) for x in d.sha256], vocab, 256)
    sm = B.train_torch(B.SeqModel(len(vocab) + 2, 2, d=32, max_len=256), tok[tr], y[tr], epochs=3); s2 = B.predict_proba(sm, tok)[:, 1]
    br = {str(pi): M.auroc(y[k], s[k]) for pi in P.BASE_RATES for k in [P.base_rate_subsample(np.where(te)[0], y[te], pi, SEED)]}
    L.append("input", {"dataset": "D3", "rows": len(d)})
    done("D3_QuoVadis", {"rows": len(d), "train": int(tr.sum()), "test_Apr2022": int(te.sum()),
                         "with_speakeasy": int(d.has_spk.sum()), "lgbm_static_auroc_temporal": M.auroc(y[te], s[te]),
                         "seq_speakeasy_auroc_temporal": M.auroc(y[te], s2[te]), "lgbm_auroc_base_rates": br,
                         "leaking_sha256": P.leakage_check(d, "sha256", "split")})

if __name__ == "__main__":
    for name, fn in [("D1", d1), ("D2", d2), ("D3", d3)]:
        if os.path.exists(os.path.join(IDX, f"{name}_index.parquet")):
            try: fn()
            except Exception as e:
                import traceback; traceback.print_exc(); done(name + "_error", repr(e)[:500])
    entries = Ledger.load(LP) if os.path.exists(LP) else []; intact = Ledger.verify(entries) == -1
    if not entries: done("ledger_P_tamper", "no ledger events"); sys.exit(0)
    bad, pos = P.tamper_ledger(entries, 1, SEED); first = Ledger.verify(bad)
    done("ledger_P_tamper", {"events": len(entries), "intact": intact, "simulated_tamper_at": pos, "first_broken_detected": first,
                             "detected": first == pos[0]})
