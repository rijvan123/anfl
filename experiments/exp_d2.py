"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S5 / D2 WinMET: attribution, correlation and chains (P3), variant linking (P4), localisation, conformal coverage and
faithfulness (P5, P6), with N2/N3 ablations. Detection accuracy is NOT measured on WinMET (design rule).
Usage: python -I exp_d2.py SEED [SEED ...]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
from anfl.paths import WORK  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import sys, os, json, time, collections
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy import sparse
from s5_lib import Log, M
from d2_lib import G, D2Net, train_d2, window_cat_share, rule_mask, CROSS_VIEW_RELS, CATS
from anfl import baselines as B
from anfl.models import integrated_gradients, conformal_threshold
torch.set_num_threads(int(os.environ.get("NT", "2")))
QUICK = os.environ.get("QUICK") == "1"
RES = WORK + "/results" + ("_quick" if QUICK else ""); os.makedirs(RES, exist_ok=True)
import s5_lib; s5_lib.R = RES; L = Log("d2")
D = G(with_strs=True); meta = D.meta; NG = D.n()
sp = meta.split.to_numpy(); fam = meta.family.fillna("").to_numpy()
cnt = collections.Counter(fam[sp == "train"]); K = sorted(f for f, n in cnt.items() if n >= 40 and f)
fi = {f: i for i, f in enumerate(K)}; yfam = np.array([fi.get(f, -1) for f in fam])
rng0 = np.random.default_rng(0)
TR_ALL = np.where(sp == "train")[0]; TR = np.sort(rng0.choice(TR_ALL, 6000 if not QUICK else 200, replace=False))   # fixed training subset (compute)
TE = np.where(sp == "test")[0]; VA = np.where(sp == "val")[0]
n_win_marks = np.array([int(((D.T[D.no[i]:D.no[i + 1]][g[:, 1]] == 1).sum()) if len(g) else 0) for i, g in ((i, D.GT[D.go[i]:D.go[i + 1]]) for i in range(NG))])
LOG = open(os.path.join(RES, "d2_progress.log"), "a")
def say(*a): print(time.strftime("%H:%M:%S"), *a, file=LOG, flush=True)

# --------------------------------------------------------------------------- PMI co-occurrence baseline (train graphs, no marks used)
def win_tokens(st):
    return [x for x in st if x[0] == "w"]
TOKV, SIGV = {}, {}
def tok_id(t): return TOKV.setdefault(t, len(TOKV))
def sig_id(s): return SIGV.setdefault(s, len(SIGV))
docs_a, docs_b = [], []
for i in TR_ALL:
    st = D.strs[i]; A = {sig_id(x[2]) for x in st if x[0] == "s"}
    Bt = set()
    for x in st:
        if x[0] == "w": Bt.update(tok_id(a) for a in x[2]); Bt.update(tok_id("cat:" + c) for c in x[3])
    docs_a.append(A); docs_b.append(Bt)
pc, ac, bc, nd = B.cooccurrence_tables(docs_a, docs_b); pmi = B.pmi_scores(pc, ac, bc, nd)
PMI = np.zeros((len(SIGV), len(TOKV)), np.float32)
for (a, b), v in pmi.items(): PMI[a, b] = v
del docs_a, docs_b, pc

def pmi_scores_graph(i, sig_nodes, win_nodes):
    st = D.strs[i]; wt = {x[1]: x for x in st if x[0] == "w"}; sn = {x[1]: x[2] for x in st if x[0] == "s"}
    rows, cols = [], []
    for k, w in enumerate(win_nodes):
        x = wt[w]; ts = {TOKV[t] for t in x[2] if t in TOKV} | {TOKV["cat:" + c] for c in x[3] if "cat:" + c in TOKV}
        rows += [k] * len(ts); cols += list(ts)
    Wm = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(win_nodes), len(TOKV)))
    nt = np.asarray(Wm.sum(1)).ravel().clip(1)
    S = np.zeros((len(sig_nodes), len(win_nodes)), np.float32)
    for r, s in enumerate(sig_nodes):
        if sn[s] in SIGV: S[r] = (Wm @ PMI[SIGV[sn[s]]]) / nt
    return S

def rule_scores_graph(i, sig_nodes, win_nodes, X):
    st = D.strs[i]; sn = {x[1]: x[2] for x in st if x[0] == "s"}
    share = window_cat_share(X[win_nodes]); Mk = np.stack([rule_mask(sn[s]) for s in sig_nodes])
    return Mk @ share.T

# --------------------------------------------------------------------------- correlation + chains on test graphs
@torch.no_grad()
def correlation(seed, nets, sample_ids):
    rng = np.random.default_rng(seed); per = collections.defaultdict(list); pooled = collections.defaultdict(lambda: ([], []))
    chains = collections.defaultdict(lambda: collections.defaultdict(list)); emb = {}
    for b in range(0, len(sample_ids), 64):
        bi = sample_ids[b:b + 64]
        outs = {}
        for name, (net, drop) in nets.items():
            X, I, T, gid, edges, GT = D.batch(bi, drop); outs[name] = net(X, I, T, gid, edges, len(bi))
        Tn = T.numpy(); gidn = gid.numpy(); base = np.r_[0, np.cumsum(np.bincount(gidn, minlength=len(bi)))]
        Xn = X.numpy()
        for k, i in enumerate(bi):
            a, z = base[k], base[k + 1]; Tg = Tn[a:z]; win = np.where(Tg == 1)[0]; sig = np.where(Tg == 4)[0]
            gt = D.GT[D.go[i]:D.go[i + 1]]; gts = {(u, v) for u, v in gt if Tg[v] == 1}
            if len(win) == 0 or len(sig) == 0: continue
            e = D.E[D.eo[i]:D.eo[i + 1]]; techs = collections.defaultdict(list)
            for r, u, v in e:
                if r == 6: techs[u].append(v)
            S = {}
            for name in nets:
                h = outs[name][0][a:z]; net = nets[name][0]
                uu = torch.as_tensor(np.repeat(sig, len(win))); vv = torch.as_tensor(np.tile(win, len(sig)))
                if name == "ANFL-no-corroboration-training":
                    s = F.cosine_similarity(h[uu], h[vv]).numpy()
                else:
                    s = net.gnn.score(h, torch.as_tensor(Tg), torch.stack([uu, vv])).numpy()
                S[name] = s.reshape(len(sig), len(win))
            S["R_cooccurrence_PMI"] = pmi_scores_graph(i, sig, win)
            S["R_rule_based"] = rule_scores_graph(i, sig, win, Xn[a:z])
            S["R_random"] = rng.random((len(sig), len(win))).astype(np.float32)
            Y = np.array([[(s_, w_) in gts for w_ in win] for s_ in sig])
            msig = Y.any(1)
            for name, Sm in S.items():
                if msig.any():
                    yy = Y[msig].ravel(); ss = Sm[msig].ravel()
                    if 0 < yy.sum() < len(yy):
                        per[name].append(M.auroc(yy, ss))
                        j = rng.choice(len(yy), min(len(yy), 200), replace=False); pooled[name][0].append(yy[j]); pooled[name][1].append(ss[j])
                # chains (window -> signature -> technique), Eq. (12) with observed signature->technique edges (score 1)
                ch = [(Sm[r, c] + 1e-9 * rng.random(), Y[r, c]) for r, s_ in enumerate(sig) if techs.get(s_) for c in range(len(win)) for _ in techs[s_]]
                if ch and any(c[1] for c in ch):
                    order = sorted(ch, key=lambda t: -t[0])
                    rnd = [ch[j] for j in rng.permutation(len(ch))]
                    for kk in (1, 5, 10):
                        chains[name][kk].append(np.mean([c[1] for c in order[:kk]]))
                        if name == "ANFL": chains["ANFL-no-chain-ranking"][kk].append(np.mean([c[1] for c in rnd[:kk]]))
            # chain tokens for variant linking (top-10 ANFL chains / links)
            Sa = S["ANFL"]; top = np.argsort(-Sa.ravel())[:10]
            st = D.strs[i]; sn = {x[1]: x[2] for x in st if x[0] == "s"}; tn = {x[1]: x[2] for x in st if x[0] == "a"}
            share = window_cat_share(Xn[a:z][win])
            toks = collections.Counter()
            for t in top:
                r, c = divmod(int(t), len(win)); s_ = sig[r]; toks[sn[s_] + "|" + CATS[int(share[c].argmax())]] += 1
                for tt in techs.get(s_, []): toks[sn[s_] + "|" + tn.get(tt, "?")] += 1
            emb[i] = toks
    return per, pooled, chains, emb

# --------------------------------------------------------------------------- localisation
def window_mask_batch(i, masks):
    """Batch of copies of graph i; masks: (n_copies, n_nodes) multipliers on node features (simulated removal)."""
    X, I, T, gid, edges, _ = D.batch([i] * len(masks))
    X = X * torch.as_tensor(np.concatenate(masks), dtype=torch.float32).unsqueeze(1)
    return X, I, T, gid, edges

def explain(net, i, rng, heavy=False):
    X, I, T, e, gt = D.graph(i); win = np.where(T == 1)[0]; n = len(T)
    Xt = torch.as_tensor(X); It = torch.as_tensor(I); Tt = torch.as_tensor(T)
    Xb, Ib, Tb, gidb, edges, _ = D.batch([i])
    with torch.no_grad():
        h, logit, alpha, rho = net(Xb, Ib, Tb, gidb, edges, 1)
    c = int(logit.argmax()); p0 = float(F.softmax(logit, 1)[0, c])
    # IG on window-node features (Eq. 13), 16 steps, all-zero baseline for windows
    steps = 16; al = torch.linspace(0, 1, steps)
    Xs, Is, Ts, gids, edges_s, _ = D.batch([i] * steps)
    wm = (Ts == 1).float().unsqueeze(1); scale = al[gids].unsqueeze(1)
    Xin = (Xs * (1 - wm) + Xs * wm * scale).requires_grad_(True)
    _, lg, _, _ = net(Xin, Is, Ts, gids, edges_s, steps)
    g, = torch.autograd.grad(lg[:, c].sum(), Xin)
    g = g.view(steps, n, -1).mean(0); ig = (Xt * g).sum(1).detach().numpy()
    rel = {"ANFL": rho.numpy()[win] * np.abs(ig[win]), "ANFL-no-reliability-weighting": np.abs(ig[win]),
           "R2_attention": alpha.numpy()[win], "R_random": rng.random(len(win))}
    if heavy:
        # GNNExplainer-style edge mask (Ying et al., 2019); window importance = max mask over incident edges
        def tf(hh):
            a = net.att(hh).squeeze(1); w = torch.exp(a - a.max()) * rho; al_ = w / w.sum()
            return F.log_softmax(net.cls((al_.unsqueeze(1) * hh).sum(0, keepdim=True)), 1)[0, c]
        ed = {r: v for r, v in edges.items()}
        mk = B.gnnexplainer_edge_mask(net.gnn, Xb, ed, tf, epochs=50)
        imp = np.zeros(n)
        for r, m in mk.items():
            ee = ed[r].numpy()
            for (u, v), s in zip(ee.T, m):
                imp[u] = max(imp[u], s); imp[v] = max(imp[v], s)
        rel["R2_GNNExplainer"] = imp[win]
        # Kernel SHAP over window regions (Lundberg and Lee, 2017), 128 coalitions
        Mw = len(win); ns = 128; Z = np.zeros((ns, Mw))
        sizes = np.arange(1, Mw); pk = (Mw - 1) / (sizes * (Mw - sizes)); pk = pk / pk.sum() if Mw > 1 else None
        for r in range(ns):
            if Mw > 1:
                s = rng.choice(sizes, p=pk); Z[r, rng.choice(Mw, s, replace=False)] = 1
            else:
                Z[r, 0] = r % 2
        Z[0] = 0; Z[1] = 1
        masks = []
        for r in range(ns):
            m = np.ones(n); m[win] = Z[r]; masks.append(m)
        out = []
        with torch.no_grad():
            for b in range(0, ns, 32):
                Xm, Im, Tm, gm, em = window_mask_batch(i, masks[b:b + 32]); out.append(F.softmax(net(Xm, Im, Tm, gm, em, len(masks[b:b + 32]))[1], 1)[:, c].numpy())
        fz = np.concatenate(out); wts = np.ones(ns); wts[:2] = 1e4
        A_ = np.c_[np.ones(ns), Z]; W_ = np.sqrt(wts)[:, None]
        coef = np.linalg.lstsq(A_ * W_, fz * W_[:, 0], rcond=None)[0]
        rel["R2_KernelSHAP"] = np.abs(coef[1:])
    return c, p0, win, rel

def faithfulness(net, i, c, win, order_rel):
    n = int(D.no[i + 1] - D.no[i]); fr = np.linspace(0, 1, 11); od = np.argsort(-order_rel)
    dm, im = [], []
    for f in fr:
        k = int(round(f * len(win))); m = np.ones(n); m[win[od[:k]]] = 0; dm.append(m)
        m2 = np.ones(n); m2[win] = 0; m2[win[od[:k]]] = 1; im.append(m2)
    with torch.no_grad():
        Xm, Im, Tm, gm, em = window_mask_batch(i, dm + im); p = F.softmax(net(Xm, Im, Tm, gm, em, 22)[1], 1)[:, c].numpy()
    return M.deletion_auc(p[:11]), M.deletion_auc(p[11:])

def run(seed):
    t0 = time.time(); done = L.done()
    if ("timing", "D2", "all", seed) in done: return
    nets = {}
    for name, kw in (("ANFL", {}), ("ANFL-no-cross-view-edges", {"drop_rels": CROSS_VIEW_RELS}), ("ANFL-no-corroboration-training", {"lam_link": 0.0})):
        pth = os.path.join(RES, f"d2_{name}_seed{seed}.pt")
        if os.path.exists(pth):
            net = D2Net(D.X.shape[1], len(K)); net.load_state_dict(torch.load(pth)); net.eval()
        else:
            say("train", name, seed); net = train_d2(D, TR, yfam, len(K), seed, epochs=1 if QUICK else 3, log=say, **kw); torch.save(net.state_dict(), pth)
        nets[name] = (net, kw.get("drop_rels", ()))
    say("trained", time.time() - t0)
    # ---------------- attribution (family) on later-period test graphs
    te_f = TE[yfam[TE] >= 0]
    with torch.no_grad():
        for name, (net, drop) in nets.items():
            pr = []
            for b in range(0, len(te_f), 128):
                X, I, T, gid, edges, _ = D.batch(te_f[b:b + 128], drop); pr.append(net(X, I, T, gid, edges, len(te_f[b:b + 128]))[1].argmax(1).numpy())
            L(exp="D2-attribution", dataset="D2", method=name, seed=seed, macro_f1=M.macro_f1(yfam[te_f], np.concatenate(pr)), n=len(te_f), classes=len(K))
    Xsum = np.stack([D.X[D.no[i]:D.no[i + 1]].astype(np.float32).sum(0) for i in range(NG)])
    trf = TR_ALL[yfam[TR_ALL] >= 0]
    gbm = B.fit_lgbm(np.log1p(np.abs(Xsum[trf])), yfam[trf], seed=seed, n_estimators=150, num_leaves=31)
    L(exp="D2-attribution", dataset="D2", method="R0_lightgbm_evidence_bag", seed=seed, macro_f1=M.macro_f1(yfam[te_f], gbm.predict(np.log1p(np.abs(Xsum[te_f])))), n=len(te_f), classes=len(K))
    say("attribution done")
    # ---------------- correlation and chains (G-b) on test graphs with >=1 window mark
    ids = TE[n_win_marks[TE] > 0]
    if QUICK: ids = ids[::40]
    per, pooled, chains, chtok = correlation(seed, nets, ids)
    for name in per:
        yy = np.concatenate(pooled[name][0]); ss = np.concatenate(pooled[name][1])
        L(exp="D2-correlation", dataset="D2", method=name, seed=seed, link_auroc_pergraph_mean=float(np.mean(per[name])),
          link_auroc_pooled=M.auroc(yy, ss), n_graphs=len(per[name]), ground_truth="G-b signature marks")
        np.save(os.path.join(RES, f"d2_linkauroc_{name}_seed{seed}.npy"), np.array(per[name]))
    for name in chains:
        L(exp="D2-chains", dataset="D2", method=name, seed=seed, **{f"chain_prec_at_{k}": float(np.mean(v)) for k, v in chains[name].items()},
          n_graphs=len(chains[name][1]))
        np.save(os.path.join(RES, f"d2_chainp5_{name}_seed{seed}.npy"), np.array(chains[name][5]))
    say("correlation done")
    # ---------------- variant linking (P4) on test graphs of families with >=10 test samples
    tf = collections.Counter(fam[ids]); vf = [f for f, n in tf.items() if n >= 10 and f]
    vids = np.array([i for i in ids if fam[i] in vf]); vids = np.sort(np.random.default_rng(0).choice(vids, min(3000, len(vids)), replace=False))
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.feature_extraction.text import TfidfTransformer
    from sklearn.preprocessing import normalize, StandardScaler
    from sklearn.cluster import KMeans
    Xc = TfidfTransformer().fit_transform(DictVectorizer().fit_transform([chtok.get(i, {}) for i in vids]))
    net = nets["ANFL"][0]; embs = []
    with torch.no_grad():
        for b in range(0, len(vids), 128):
            X, I, T, gid, edges, _ = D.batch(vids[b:b + 128]); h, _, al, _ = net(X, I, T, gid, edges, len(vids[b:b + 128]))
            embs.append(torch.zeros(len(vids[b:b + 128]), h.shape[1]).index_add(0, gid, al.unsqueeze(1) * h).numpy())
    st_cols = ["size", "n_imports", "n_import_dlls", "n_sections", "max_section_entropy", "share_high_entropy", "n_resources", "has_overlay", "checksum_mismatch", "n_signers", "has_pdb"]
    S_ = meta.loc[vids, st_cols].astype(float); S_["size"] = np.log1p(S_["size"]); S_ = np.c_[S_.fillna(0).to_numpy(), S_.isna().to_numpy()]
    reps = {"ANFL-chain-linking": normalize(Xc), "ANFL-graph-embedding": normalize(np.concatenate(embs)),
            "R_static-feature-clustering": StandardScaler().fit_transform(S_),
            "R_evidence-count-clustering": StandardScaler().fit_transform(np.log1p(np.abs(Xsum[vids])))}
    yv = pd.factorize(fam[vids])[0]; q = np.random.default_rng(seed).choice(len(vids), min(800, len(vids)), replace=False)
    for name, R_ in reps.items():
        Rd = R_.toarray() if sparse.issparse(R_) else R_
        lab = KMeans(len(vf), n_init=4, random_state=seed).fit_predict(Rd)
        Rn = normalize(Rd); sim = Rn[q] @ Rn.T; aps = []
        for r, qi in enumerate(q):
            s = sim[r].copy(); s[qi] = -np.inf; o = np.argsort(-s)[:-1]; rel_ = (yv[o] == yv[qi]).astype(float)
            if rel_.sum(): aps.append(float((np.cumsum(rel_) / np.arange(1, len(rel_) + 1) * rel_).sum() / rel_.sum()))
        L(exp="D2-variant-linking", dataset="D2", method=name, seed=seed, ari=M.ari(yv, lab), map=float(np.mean(aps)), n=len(vids), families=len(vf))
    say("variant linking done")
    # ---------------- localisation, conformal coverage, faithfulness (subset, fixed selection)
    r0 = np.random.default_rng(1); NL = 20 if QUICK else 200
    obf = meta.obf_entropy.to_numpy() == 1; obs = meta.obf_sig.to_numpy() == 1
    te_l = np.r_[r0.choice(ids[obf[ids]], NL, replace=False), r0.choice(ids[~obf[ids]], NL, replace=False)]
    sig_extra = np.setdiff1d(ids[obs[ids]], te_l)[:100]; te_l = np.r_[te_l, sig_extra]
    va_l = r0.choice(VA[n_win_marks[VA] > 0], 2 * NL, replace=False)
    heavy = set(r0.choice(te_l[:2 * NL], (NL // 3) if QUICK else 60, replace=False).tolist())
    rng = np.random.default_rng(seed); net = nets["ANFL"][0]
    rows = []
    for split, idset in (("val", va_l), ("test", te_l)):
        for i in idset:
            c, p0, win, rel = explain(net, i, rng, heavy=(split == "test" and i in heavy))
            gt = D.GT[D.go[i]:D.go[i + 1]]; T = D.T[D.no[i]:D.no[i + 1]]
            gtw = sorted({v for _, v in gt if T[v] == 1}); pos = np.searchsorted(win, gtw)
            row = {"i": int(i), "split": split, "obf_entropy": bool(obf[i]), "obf_sig": bool(obs[i]), "heavy": i in heavy, "n_win": len(win), "n_gt": len(gtw)}
            for name, r in rel.items():
                for k in (5, 10):
                    p, rc = M.prec_rec_at_k(r, pos, min(k, len(win))); row[f"{name}|p@{k}"] = p; row[f"{name}|r@{k}"] = rc
                if split == "test":
                    d, ins = faithfulness(net, i, c, win, r); row[f"{name}|del"] = d; row[f"{name}|ins"] = ins
            en = rel["ANFL"] / max(rel["ANFL"].max(), 1e-12); row["s_min"] = float(en[pos].min()); row["s_max"] = float(en[pos].max())
            row["en"] = en.tolist(); row["pos"] = pos.tolist()
            rows.append(row)
    df = pd.DataFrame(rows); df.drop(columns=["en", "pos"]).to_parquet(os.path.join(RES, f"d2_loc_seed{seed}.parquet"))
    tst = df[df.split == "test"]
    methods = [k.split("|")[0] for k in df.columns if k.endswith("|p@5")]
    for name in methods:
        for sub, m in (("all", np.ones(len(tst), bool)), ("obf_entropy", tst.obf_entropy.to_numpy()), ("non_obf_entropy", ~tst.obf_entropy.to_numpy()),
                       ("obf_sig", tst.obf_sig.to_numpy()), ("heavy_subset", tst.heavy.to_numpy())):
            t_ = tst[m]; t_ = t_[t_[f"{name}|p@5"].notna()]
            if len(t_) == 0: continue
            L(exp="D2-localisation", dataset="D2", method=name, seed=seed, subset=sub, n=len(t_), p_at_5=float(t_[f"{name}|p@5"].mean()),
              r_at_5=float(t_[f"{name}|r@5"].mean()), p_at_10=float(t_[f"{name}|p@10"].mean()), r_at_10=float(t_[f"{name}|r@10"].mean()),
              deletion_auc=float(t_[f"{name}|del"].mean()), insertion_auc=float(t_[f"{name}|ins"].mean()))
    # conformal (Eq. 14, Prop. 1): in-period = random halves of val; under drift = val -> later test split
    va = df[df.split == "val"].reset_index(drop=True); half = np.random.default_rng(seed).permutation(len(va)); ca, vt = va.iloc[half[:NL]], va.iloc[half[NL:]]
    for alpha in (0.05, 0.1, 0.2):
        for setting, cal, tst_ in (("in-period", ca, vt), ("under-drift", va, tst)):
            for crit in ("all-regions", "any-region"):
                col = "s_min" if crit == "all-regions" else "s_max"; q = conformal_threshold(cal[col].to_numpy(), alpha)
                for sub, m in (("all", np.ones(len(tst_), bool)), ("obf_entropy", tst_.obf_entropy.to_numpy()), ("non_obf_entropy", ~tst_.obf_entropy.to_numpy())):
                    t_ = tst_[m]; cov = float((t_[col] >= q).mean())
                    size = float(np.mean([np.mean(np.array(e) >= q) for e in t_.en]))
                    L(exp="D2-conformal", dataset="D2", method="ANFL-conformal", seed=seed, alpha=alpha, setting=setting, criterion=crit, subset=sub,
                      coverage=cov, mean_set_fraction=size, n_cal=len(cal), n_test=len(t_), q_hat=q)
            if setting:  # fixed top-10 set without conformal calibration (N3 ablation)
                pass
    for setting, tst_ in (("in-period", vt), ("under-drift", tst)):
        cov = float(np.mean([set(p) <= set(np.argsort(-np.array(e))[:10]) for e, p in zip(tst_.en, tst_.pos)]))
        cov_any = float(np.mean([bool(set(p) & set(np.argsort(-np.array(e))[:10])) for e, p in zip(tst_.en, tst_.pos)]))
        L(exp="D2-conformal", dataset="D2", method="ANFL-no-conformal-top10", seed=seed, setting=setting, coverage_all_regions=cov, coverage_any_region=cov_any,
          mean_set_fraction=float(np.mean([min(10, len(e)) / len(e) for e in tst_.en])), n_test=len(tst_))
    say("localisation done")
    L(exp="timing", dataset="D2", method="all", seed=seed, seconds=time.time() - t0)

if __name__ == "__main__":
    for s in map(int, sys.argv[1:]):
        run(s); say("seed", s, "done")
