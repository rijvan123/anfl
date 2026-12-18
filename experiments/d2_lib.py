"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

D2 WinMET graph data access and the ANFL graph network used for attribution, correlation (Eqs. 10-12) and
localisation (Eqs. 13-14). WinMET is used for attribution, correlation and localisation only, never detection accuracy."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
from anfl.paths import WORK, INDEX  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import sys, gzip, json, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from anfl.models import HeteroGNN
C = WORK + "/cache/d2"
CATS = ['system', 'process', 'misc', 'registry', 'filesystem', 'threading', 'synchronization', '__notification__', 'device',
        'com', 'network', 'crypto', 'hooking', 'windows', 'services', 'browser']
O_W = 6
CROSS_VIEW_RELS = (1, 2, 6)   # window->network, window->file/registry, signature->ATT&CK technique


class G:
    """All D2 graphs, concatenated, with per-graph offsets."""
    def __init__(self, with_strs=False):
        Xs, Is, Ts, Es, Gs, ms = [], [], [], [], [], []
        for v in range(1, 6):
            d = np.load(f"{C}/v{v}.npz"); Xs.append(d["X"]); Is.append(d["I"]); Ts.append(d["T"]); Es.append(d["E"]); Gs.append(d["G"])
            ms.append(pd.read_parquet(f"{C}/v{v}_meta.parquet"))
        self.X = np.concatenate(Xs); self.I = np.concatenate(Is); self.T = np.concatenate(Ts); self.E = np.concatenate(Es); self.GT = np.concatenate(Gs)
        m = pd.concat(ms, ignore_index=True)
        idx = pd.read_parquet(INDEX + "/D2_index.parquet")
        self.meta = m.merge(idx, on="sha256", how="left")
        self.no = np.r_[0, np.cumsum(m.n_nodes.to_numpy())]; self.eo = np.r_[0, np.cumsum(m.n_edges.to_numpy())]; self.go = np.r_[0, np.cumsum(m.n_gt.to_numpy())]
        self.strs = None
        if with_strs:
            self.strs = []
            for v in range(1, 6):
                with gzip.open(f"{C}/v{v}_strs.jsonl.gz", "rt") as f:
                    self.strs += [json.loads(l) for l in f]

    def n(self): return len(self.meta)

    def graph(self, i):
        a, b = self.no[i], self.no[i + 1]
        return (self.X[a:b].astype(np.float32), self.I[a:b].astype(np.float32), self.T[a:b].astype(np.int64),
                self.E[self.eo[i]:self.eo[i + 1]], self.GT[self.go[i]:self.go[i + 1]])

    def batch(self, ids, drop_rels=()):
        Xs, Is, Ts, gid, E, GTs, off = [], [], [], [], [], [], 0
        for k, i in enumerate(ids):
            X, I, T, e, g = self.graph(i)
            Xs.append(X); Is.append(I); Ts.append(T); gid.append(np.full(len(T), k))
            if len(e): E.append(e + np.array([0, off, off], np.int32))
            if len(g): GTs.append(np.c_[np.full(len(g), k), g + off])
            off += len(T)
        E = np.concatenate(E) if E else np.zeros((0, 3), np.int32)
        edges = {r: torch.as_tensor(E[E[:, 0] == r][:, 1:].T.astype(np.int64)) for r in range(9) if r not in drop_rels and (E[:, 0] == r).any()}
        return (torch.as_tensor(np.concatenate(Xs)), torch.as_tensor(np.concatenate(Is)), torch.as_tensor(np.concatenate(Ts)),
                torch.as_tensor(np.concatenate(gid)), edges, np.concatenate(GTs) if GTs else np.zeros((0, 3), np.int64))


class D2Net(nn.Module):
    """Heterogeneous evidence-graph network (Eqs. 10-11) with a reliability gate rho on API-window nodes (Eq. 2) and
    attention read-out for attribution. rho multiplies each window's contribution to the read-out."""
    def __init__(self, d_in, n_cls, d=64, layers=2, use_rel=True):
        super().__init__()
        self.gnn = HeteroGNN(d_in, 9, 6, d=d, layers=layers); self.gate = nn.Linear(5, 1); self.att = nn.Linear(d, 1)
        self.cls = nn.Linear(d, n_cls); self.use_rel = use_rel

    def rho(self, I, T):
        r = torch.sigmoid(self.gate(I)).squeeze(1)
        return torch.where(T == 1, r, torch.ones_like(r)) if self.use_rel else torch.ones_like(r)

    def forward(self, X, I, T, gid, edges, n_g, edge_weight=None):
        h = self.gnn(X, edges, edge_weight); rho = self.rho(I, T)
        a = self.att(h).squeeze(1)
        mx = torch.full((n_g,), -1e9).scatter_reduce(0, gid, a, "amax", include_self=True)
        w = torch.exp(a - mx[gid]) * rho
        den = torch.zeros(n_g).index_add(0, gid, w).clamp_min(1e-12)
        alpha = w / den[gid]
        pooled = torch.zeros(n_g, h.shape[1]).index_add(0, gid, alpha.unsqueeze(1) * h)
        return h, self.cls(pooled), alpha, rho


def link_pairs(T, gid, GT, rng, neg_per_pos=3):
    """Training pairs for corroboration (G-b): signature -> marked API window = 1; other windows of the same graph = 0."""
    T = T.numpy(); gid = gid.numpy()
    if len(GT) == 0: return None
    win = T == 1; pos = [(u, v) for _, u, v in GT if win[v]]
    if not pos: return None
    pos = np.array(pos); posset = set(map(tuple, pos))
    wins_by_g = {}
    for i in np.where(win)[0]: wins_by_g.setdefault(gid[i], []).append(i)
    neg = []
    for u, v in pos:
        cand = wins_by_g.get(gid[u], [])
        for c in rng.choice(cand, min(neg_per_pos, len(cand)), replace=False):
            if (u, c) not in posset: neg.append((u, c))
    P = np.r_[pos, np.array(neg).reshape(-1, 2)]; y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return torch.as_tensor(P.T.astype(np.int64)), torch.as_tensor(y, dtype=torch.float32)


def train_d2(D, tr_ids, yfam, n_cls, seed, epochs=3, bs=32, lam_link=1.0, drop_rels=(), use_rel=True, layers=2, lr=2e-3, log=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = D2Net(D.X.shape[1], n_cls, layers=layers, use_rel=use_rel); opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    ids = np.array(tr_ids)
    for ep in range(epochs):
        rng.shuffle(ids); net.train(); tot = 0
        for b in range(0, len(ids), bs):
            bi = ids[b:b + bs]; X, I, T, gid, edges, GT = D.batch(bi, drop_rels)
            h, logit, _, _ = net(X, I, T, gid, edges, len(bi))
            yb = torch.as_tensor(yfam[bi]); l = F.cross_entropy(logit, yb, ignore_index=-1) if (yb >= 0).any() else logit.sum() * 0
            if lam_link > 0:
                lp = link_pairs(T, gid, GT, rng)
                if lp is not None:
                    s = net.gnn.score(h, T, lp[0]).clamp(1e-6, 1 - 1e-6); l = l + lam_link * F.binary_cross_entropy(s, lp[1])
            opt.zero_grad(); l.backward(); opt.step(); tot += float(l)
        if log: log(f"epoch {ep} loss {tot / max(1, len(ids) // bs):.4f}")
    net.eval(); return net


def window_cat_share(X):
    c = np.expm1(X[:, O_W:O_W + 16].astype(np.float32)); return c / np.clip(c.sum(1, keepdims=True), 1, None)


RULES = [  # signature-name keyword -> API categories (rule-based mapping baseline, fixed before evaluation)
    (("network", "dns", "http", "tcp", "connect", "suricata", "download", "tor", "irc", "smtp", "p2p", "ip_", "url", "domain"), ("network",)),
    (("registry", "autorun", "reg_", "persistence"), ("registry",)),
    (("file", "drop", "delete", "copy", "write", "creates_exe", "ransom"), ("filesystem",)),
    (("inject", "process", "hollow", "spawn", "terminate", "child", "creates_suspended"), ("process", "threading")),
    (("crypt", "ransom", "encrypt", "hash"), ("crypto",)),
    (("antivm", "antidebug", "antisandbox", "anti_", "stealth", "sleep", "query", "queries", "check", "recon", "language",
      "computername", "computer_name", "system", "firmware", "bios", "disk"), ("system", "misc")),
    (("hook", "keylog"), ("hooking",)),
    (("service",), ("services",)),
    (("wmi", "com_"), ("com",)),
    (("device", "clipboard", "keylog"), ("device",)),
    (("window", "screenshot", "desktop"), ("windows",)),
    (("browser", "credential", "steal", "infostealer"), ("browser", "filesystem")),
    (("mutex", "sync"), ("synchronization",)),
]


def rule_mask(name):
    m = np.zeros(16, np.float32); n = name.lower()
    for keys, cats in RULES:
        if any(k in n for k in keys):
            for c in cats: m[CATS.index(c)] = 1
    return m
