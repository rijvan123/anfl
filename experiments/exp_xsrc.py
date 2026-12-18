"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S5 / P-cross-source: an API encoder trained on one sandbox's traces (CAPEv2 / WinMET) is probed linearly on the other
(Speakeasy / Quo Vadis) and vice versa, over a shared normalised API vocabulary. Attribution only on WinMET.
Usage: python -I exp_xsrc.py SEED [SEED ...]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
from anfl.paths import WORK, INDEX, DATA  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import sys, os, gzip, json, ast, collections, numpy as np, pandas as pd, torch, torch.nn as nn
from s5_lib import Log, seed_all, M
from anfl import baselines as B, protocols as P
from sklearn.linear_model import LogisticRegression
torch.set_num_threads(int(os.environ.get("NT", "1")))
L = Log("xsrc"); PD = DATA + "/parsed"
cache = WORK + "/cache/xsrc.npz"
if not os.path.exists(cache):
    idx = pd.read_parquet(INDEX + "/D2_index.parquet").set_index("sha256")
    wc, wsha = [], []
    for v in range(1, 6):
        for l in gzip.open(f"{PD}/D2/winmet_v{v}_extra.jsonl.gz", "rt"):
            r = json.loads(l)
            if r["sha256"] not in idx.index: continue
            c = collections.Counter()
            for a, n in (r["api_counts"] if isinstance(r["api_counts"], dict) else ast.literal_eval(r["api_counts"])).items(): c[P.norm_api(a)] += n
            wc.append(c); wsha.append(r["sha256"])
    m3 = pd.read_parquet(WORK + "/cache/D3_meta.parquet"); want = set(m3.sha256); qc = {}
    for l in gzip.open(f"{PD}/D3/qv_speakeasy_extra.jsonl.gz", "rt"):
        r = json.loads(l)
        if r["sha256"] in want and r["sha256"] not in qc:
            c = collections.Counter()
            for a, n in (r["api_counts"] if isinstance(r["api_counts"], dict) else ast.literal_eval(r["api_counts"])).items(): c[P.norm_api(a)] += n
            qc[r["sha256"]] = c
    qlist = [qc[h] for h in m3.sha256]
    wtr = idx.loc[wsha, "split"].to_numpy() == "train"; qtr = m3.split.to_numpy() == "train"
    dfw = collections.Counter(a for c, t in zip(wc, wtr) if t for a in c); dfq = collections.Counter(a for c, t in zip(qlist, qtr) if t for a in c)
    shared = sorted(set(dfw) & set(dfq), key=lambda a: -(dfw[a] / wtr.sum() + dfq[a] / qtr.sum()))[:1024]
    si = {a: i for i, a in enumerate(shared)}
    def bag(cs):
        X = np.zeros((len(cs), len(shared)), np.float32)
        for i, c in enumerate(cs):
            for a, n in c.items():
                if a in si: X[i, si[a]] = np.log1p(n)
        return X
    jac = len(set(dfw) & set(dfq)) / len(set(dfw) | set(dfq))
    np.savez(cache, XW=bag(wc), XQ=bag(qlist), wsha=np.array(wsha), shared=np.array(shared), jac=jac, cov_w=np.mean([sum(n for a, n in c.items() if a in si) / max(sum(c.values()), 1) for c in wc]),
             cov_q=np.mean([sum(n for a, n in c.items() if a in si) / max(sum(c.values()), 1) for c in qlist]))
Z = np.load(cache, allow_pickle=True)
idx = pd.read_parquet(INDEX + "/D2_index.parquet").set_index("sha256").loc[Z["wsha"]]
m3 = pd.read_parquet(WORK + "/cache/D3_meta.parquet")
fam = idx.family.fillna("").to_numpy(); spw = idx.split.to_numpy()
K = sorted(f for f, n in collections.Counter(fam[spw == "train"]).items() if n >= 40 and f); fi = {f: i for i, f in enumerate(K)}
yw = np.array([fi.get(f, -1) for f in fam]); cls3 = sorted(m3.cls.unique()); yq = m3.cls.map({c: i for i, c in enumerate(cls3)}).to_numpy()
spq = m3.split.to_numpy()
def std(X, tr): mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; return ((X - mu) / sd).astype(np.float32)
XW = std(Z["XW"], spw == "train"); XQ = std(Z["XQ"], spq == "train")
W = {"tr": np.where((spw == "train") & (yw >= 0))[0], "te": np.where((spw == "test") & (yw >= 0))[0], "y": yw, "X": XW, "n": len(K)}
Q = {"tr": np.where(spq == "train")[0], "te": np.where(spq == "test")[0], "y": yq, "X": XQ, "n": len(cls3)}

class Enc(nn.Module):
    def __init__(self, d, n): super().__init__(); self.f = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU()); self.o = nn.Linear(64, n)
    def forward(self, x): return self.o(self.f(x))

def probe(Ztr, ytr, Zte, yte, seed):
    lr = LogisticRegression(max_iter=300, C=1.0, random_state=seed).fit(Ztr, ytr); return M.macro_f1(yte, lr.predict(Zte))

def run(seed):
    for src_name, S, tgt_name, T in (("CAPEv2-WinMET", W, "Speakeasy-QuoVadis", Q), ("Speakeasy-QuoVadis", Q, "CAPEv2-WinMET", W)):
        seed_all(seed); e = B.train_torch(Enc(XW.shape[1], S["n"]), S["X"][S["tr"]], S["y"][S["tr"]], epochs=10, seed=seed)
        seed_all(seed); r = Enc(XW.shape[1], S["n"]); e.eval(); r.eval()
        seed_all(seed); ein = B.train_torch(Enc(XW.shape[1], T["n"]), T["X"][T["tr"]], T["y"][T["tr"]], epochs=10, seed=seed); ein.eval()
        rng = np.random.default_rng(seed); tr = T["tr"] if len(T["tr"]) <= 8000 else np.sort(rng.choice(T["tr"], 8000, replace=False))
        with torch.no_grad():
            emb = lambda m, X: m.f(torch.as_tensor(X)).numpy()
            res = {"encoder-trained-on-source": probe(emb(e, T["X"][tr]), T["y"][tr], emb(e, T["X"][T["te"]]), T["y"][T["te"]], seed),
                   "random-encoder": probe(emb(r, T["X"][tr]), T["y"][tr], emb(r, T["X"][T["te"]]), T["y"][T["te"]], seed),
                   "raw-shared-API-bag": probe(T["X"][tr], T["y"][tr], T["X"][T["te"]], T["y"][T["te"]], seed),
                   "in-domain-encoder (reference)": M.macro_f1(T["y"][T["te"]], ein(torch.as_tensor(T["X"][T["te"]])).argmax(1).numpy())}
        for k, v in res.items():
            L(exp="P-cross-source", dataset="D2xD3", method=k, seed=seed, source=src_name, target=tgt_name, probe_macro_f1=v,
              n_probe_train=len(tr), n_test=len(T["te"]), classes=T["n"], shared_vocab=int(len(Z["shared"])), api_jaccard=float(Z["jac"]))

if __name__ == "__main__":
    done = {r[3] for r in L.done() if r[0] == "P-cross-source"}
    for s in map(int, sys.argv[1:]):
        if s not in done: run(s); print("seed", s, "done", flush=True)
