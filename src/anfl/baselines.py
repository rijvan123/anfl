"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Model ladder baselines R0-R2, CPU-sized. Every baseline sees the same inputs and protocol as ANFL.
R0  classic and single view: LightGBM, XGBoost, single-view MLP, API-sequence transformer (Nebula-style).
R1  cross-variant / adaptation: frozen, periodic retraining with labels, CADE-style drift detection + retraining,
    continual learning with replay, Tent-style test-time entropy minimisation without safeguards.
R2  correlation / localization: co-occurrence and PMI link scoring, rule-based ATT&CK mapping, heterogeneous GNN
    without cross-view edges, SHAP, integrated gradients, attention, GNNExplainer-style edge masks."""
import math
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------------------------- R0
def fit_lgbm(X, y, seed=0, **kw):
    import lightgbm as lgb
    p = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.5, random_state=seed, verbose=-1, n_jobs=2); p.update(kw)
    return lgb.LGBMClassifier(**p).fit(X, y)


def fit_xgb(X, y, seed=0, **kw):
    import xgboost as xgb
    p = dict(n_estimators=400, learning_rate=0.1, max_depth=8, subsample=0.8, colsample_bytree=0.5,
             tree_method="hist", random_state=seed, n_jobs=2); p.update(kw)
    return xgb.XGBClassifier(**p).fit(X, y)


class MLP(nn.Module):
    def __init__(self, d_in, n_out, hidden=256, p=0.1, norm="layer"):
        super().__init__()
        N = nn.LayerNorm if norm == "layer" else nn.BatchNorm1d
        self.f = nn.Sequential(nn.Linear(d_in, hidden), N(hidden), nn.GELU(), nn.Dropout(p),
                               nn.Linear(hidden, hidden), N(hidden), nn.GELU(), nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.f(x)


class SeqModel(nn.Module):
    """Nebula-style API-token transformer (small): embedding + 2 encoder layers + masked mean pooling."""
    def __init__(self, vocab, n_out, d=64, heads=4, layers=2, max_len=512):
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=0); self.pos = nn.Embedding(max_len, d)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers); self.out = nn.Linear(d, n_out); self.attn_w = None

    def forward(self, tok):
        m = tok > 0
        pos = torch.arange(tok.shape[1], device=tok.device)[None]
        h = self.enc(self.emb(tok) + self.pos(pos), src_key_padding_mask=~m)
        w = m.float() / m.float().sum(1, keepdim=True).clamp(min=1)
        return self.out((h * w[..., None]).sum(1))

    def token_attention(self, tok):
        """Attention-based token relevance (R2 attention baseline): first layer's averaged attention received."""
        m = tok > 0; pos = torch.arange(tok.shape[1])[None]; x = self.emb(tok) + self.pos(pos)
        layer = self.enc.layers[0]
        _, a = layer.self_attn(x, x, x, key_padding_mask=~m, need_weights=True, average_attn_weights=True)
        return (a * m[:, :, None]).sum(1)


def build_vocab(seqs, min_count=2, max_size=4096):
    c = Counter(t for s in seqs for t in s)
    toks = [t for t, n in c.most_common(max_size - 2) if n >= min_count]
    return {t: i + 2 for i, t in enumerate(toks)}  # 0 pad, 1 unk


def encode_seqs(seqs, vocab, max_len=512):
    out = np.zeros((len(seqs), max_len), np.int64)
    for i, s in enumerate(seqs):
        ids = [vocab.get(t, 1) for t in s[:max_len]]
        out[i, :len(ids)] = ids
    return out


def train_torch(model, X, y, epochs=10, lr=1e-3, bs=256, seed=0, wd=1e-4):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    X = torch.as_tensor(X); y = torch.as_tensor(y)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for b in range(0, len(X), bs):
            j = perm[b:b + bs]
            loss = F.cross_entropy(model(X[j]), y[j])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict_proba(model, X, bs=2048):
    model.eval(); X = torch.as_tensor(X)
    return torch.cat([F.softmax(model(X[b:b + bs]), 1) for b in range(0, len(X), bs)]).numpy()

# ----------------------------------------------------------------------------------------------- R1
class PeriodicRetrain:
    """Retrain from scratch every `period` stream windows on all labels seen so far (label-cost upper bound)."""
    def __init__(self, fit_fn, period=4):
        self.fit_fn, self.period, self.k = fit_fn, period, 0

    def step(self, model, X_hist, y_hist):
        self.k += 1
        return self.fit_fn(X_hist, y_hist) if self.k % self.period == 0 else model


class CADE:
    """CADE-style drift detection (Yang et al., USENIX Security 2021): contrastive autoencoder; a sample drifts if
    its MAD-normalised distance to the nearest class centroid exceeds `thr` (default 3.5)."""
    def __init__(self, d_in, d_lat=32, margin=10.0, lam=0.1, thr=3.5, seed=0):
        torch.manual_seed(seed)
        self.enc = nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, d_lat))
        self.dec = nn.Sequential(nn.Linear(d_lat, 256), nn.ReLU(), nn.Linear(256, d_in))
        self.margin, self.lam, self.thr = margin, lam, thr

    def fit(self, X, y, epochs=10, bs=256, lr=1e-3):
        X = torch.as_tensor(X); y = torch.as_tensor(y)
        opt = torch.optim.Adam(list(self.enc.parameters()) + list(self.dec.parameters()), lr)
        for _ in range(epochs):
            perm = torch.randperm(len(X))
            for b in range(0, len(X), bs):
                j = perm[b:b + bs]; z = self.enc(X[j]); rec = F.mse_loss(self.dec(z), X[j])
                h = len(j) // 2
                if h == 0:
                    continue
                d = (z[:h] - z[h:2 * h]).norm(dim=1); same = (y[j][:h] == y[j][h:2 * h]).float()
                con = (same * d ** 2 + (1 - same) * F.relu(self.margin - d) ** 2).mean()
                loss = rec + self.lam * con
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            Z = self.enc(X).numpy()
        yy = y.numpy(); self.cls = np.unique(yy)
        self.cent = np.stack([Z[yy == c].mean(0) for c in self.cls])
        self.med, self.mad = [], []
        for i, c in enumerate(self.cls):
            dd = np.linalg.norm(Z[yy == c] - self.cent[i], axis=1)
            m = np.median(dd); self.med.append(m); self.mad.append(1.4826 * np.median(np.abs(dd - m)) + 1e-9)
        return self

    @torch.no_grad()
    def drift_score(self, X):
        Z = self.enc(torch.as_tensor(X)).numpy()
        d = np.linalg.norm(Z[:, None] - self.cent[None], axis=2)
        s = (d - np.array(self.med)[None]) / np.array(self.mad)[None]
        return s.min(1)

    def is_drifting(self, X):
        return self.drift_score(X) > self.thr


class ReplayContinual:
    """Continual learner with reservoir replay; fine-tunes on each labelled window plus the buffer."""
    def __init__(self, model, buf=5000, seed=0):
        self.m, self.buf, self.rng, self.seen = model, buf, np.random.default_rng(seed), 0
        self.BX, self.By = None, None

    def _reservoir(self, X, y):
        for x, t in zip(X, y):
            self.seen += 1
            if self.BX is None:
                self.BX, self.By = x[None].copy(), np.array([t])
            elif len(self.BX) < self.buf:
                self.BX = np.vstack([self.BX, x[None]]); self.By = np.append(self.By, t)
            else:
                k = self.rng.integers(0, self.seen)
                if k < self.buf:
                    self.BX[k], self.By[k] = x, t

    def update(self, X, y, epochs=2):
        if self.BX is not None:
            Xa, ya = np.vstack([X, self.BX]), np.concatenate([y, self.By])
        else:
            Xa, ya = X, y
        train_torch(self.m, Xa.astype(np.float32), ya.astype(np.int64), epochs=epochs)
        self._reservoir(X, y)
        return self.m


def tent_adapt(model, X, steps=1, lr=1e-4, bs=256):
    """Tent (Wang et al., ICLR 2021): minimise prediction entropy on an unlabelled window by updating only the
    normalisation affine parameters; no safeguard, no rollback (the R1 comparator for N1)."""
    params = [p for m in model.modules() if isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)) for p in m.parameters()]
    opt = torch.optim.Adam(params, lr)
    X = torch.as_tensor(X); model.train()
    for _ in range(steps):
        for b in range(0, len(X), bs):
            p = F.softmax(model(X[b:b + bs]), 1)
            loss = -(p * torch.log(p + 1e-12)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model

# ----------------------------------------------------------------------------------------------- R2
def pmi_scores(pair_counts, a_counts, b_counts, n_docs, ppmi=True):
    """Co-occurrence PMI between evidence items (e.g., capability ↔ signature) across training samples."""
    out = {}
    for (a, b), n_ab in pair_counts.items():
        v = math.log((n_ab * n_docs) / (a_counts[a] * b_counts[b]))
        out[(a, b)] = max(v, 0.0) if ppmi else v
    return out


def cooccurrence_tables(docs_a, docs_b):
    """docs_a/docs_b: per-sample sets of items from two views. Returns pair, marginal counts and n."""
    pc, ac, bc = Counter(), Counter(), Counter()
    for A, B in zip(docs_a, docs_b):
        ac.update(A); bc.update(B); pc.update((a, b) for a in A for b in B)
    return pc, ac, bc, len(docs_a)


def rule_based_links(cap_ttps, sig_ttps):
    """Rule-based ATT&CK mapping: link capability i and signature j iff their mapped technique sets intersect."""
    return {(i, j) for i, ti in cap_ttps.items() for j, tj in sig_ttps.items() if set(ti) & set(tj)}


def drop_cross_view(edges, cross_rel=8):
    """Heterogeneous GNN without cross-view edges: remove the capability↔window candidate relation."""
    return {r: e for r, e in edges.items() if int(r) != cross_rel}


def shap_tree(model, X, nsamples=200):
    import shap
    ex = shap.TreeExplainer(model)
    return ex.shap_values(X[:nsamples])


def gnnexplainer_edge_mask(gnn, X, edges, target_fn, epochs=100, lr=0.01, size_coef=0.005, ent_coef=1.0):
    """GNNExplainer-style soft edge mask (Ying et al., NeurIPS 2019) for one graph; returns per-edge importance."""
    masks = {r: torch.zeros(e.shape[-1], requires_grad=True) for r, e in edges.items() if e.numel()}
    opt = torch.optim.Adam(list(masks.values()), lr)
    for _ in range(epochs):
        w = {r: torch.sigmoid(m) for r, m in masks.items()}
        out = target_fn(gnn(X, edges, edge_weight=w))
        ent = sum((-(v * torch.log(v + 1e-12) + (1 - v) * torch.log(1 - v + 1e-12))).mean() for v in w.values())
        loss = -out + size_coef * sum(v.sum() for v in w.values()) + ent_coef * ent
        opt.zero_grad(); loss.backward(); opt.step()
    return {r: torch.sigmoid(m).detach().numpy() for r, m in masks.items()}
