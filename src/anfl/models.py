"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

ANFL model components (Eqs. 2-14). Plain PyTorch, CPU, float32, <= 5 M parameters."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class ViewEncoder(nn.Module):
    def __init__(self, d_in, d=128, hidden=256, p=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(p), nn.Linear(hidden, d), nn.LayerNorm(d))
    def forward(self, x):
        return self.net(x)

class ReliabilityGate(nn.Module):
    """Eq. (2): rho_v = sigmoid(w_v^T iota_v + b_v) * a_v."""
    def __init__(self, n_ind):
        super().__init__(); self.lin = nn.Linear(n_ind, 1)
    def forward(self, iota, avail):
        return torch.sigmoid(self.lin(iota)).squeeze(-1) * avail

class ANFLNet(nn.Module):
    """Encoders + reliability-weighted fusion (Eq. 3) + detection head + projection for contrast."""
    def __init__(self, view_dims, ind_dims, n_classes, d=128):
        super().__init__()
        self.enc = nn.ModuleList([ViewEncoder(k, d) for k in view_dims])
        self.gate = nn.ModuleList([ReliabilityGate(k) for k in ind_dims])
        self.q = nn.Parameter(torch.randn(d) / math.sqrt(d))
        self.det = nn.Linear(d, 2); self.cls = nn.Linear(d, n_classes); self.proj = nn.Linear(d, d); self.d = d
    def forward(self, views, inds, avail):
        H = torch.stack([e(x) for e, x in zip(self.enc, views)], 1)                       # B x V x d
        rho = torch.stack([g(i, a) for g, i, a in zip(self.gate, inds, avail.T)], 1)        # B x V
        logits = H @ self.q / math.sqrt(self.d) + torch.log(rho.clamp_min(1e-12))
        beta = torch.softmax(logits, 1)                                                     # Eq. (3)
        z = (beta.unsqueeze(-1) * H).sum(1)
        return z, rho, beta, H

def loss_cls(det_logits, y_det, fam_logits, y_fam, w_det=None):
    """Eq. (4): weighted CE for detection + CE for family on malicious samples (y_fam >= 0)."""
    l = F.cross_entropy(det_logits, y_det, weight=w_det)
    m = y_fam >= 0
    if m.any():
        l = l + F.cross_entropy(fam_logits[m], y_fam[m])
    return l

def loss_infonce(zs, zd, tau=0.1):
    """Eq. (5): cross-view InfoNCE between static and dynamic embeddings of the same samples."""
    zs, zd = F.normalize(zs, dim=-1), F.normalize(zd, dim=-1)
    logits = zs @ zd.T / tau
    return F.cross_entropy(logits, torch.arange(len(zs)))

def loss_variant_contrast(z, fam, clus, tau=0.1):
    """Eq. (6): positives = same family, different variant cluster; benign/unlabelled fam < 0 skipped as anchors."""
    z = F.normalize(z, dim=-1); sim = z @ z.T / tau
    n = len(z); eye = torch.eye(n, dtype=torch.bool)
    pos = (fam[:, None] == fam[None, :]) & (clus[:, None] != clus[None, :]) & (fam[:, None] >= 0) & ~eye
    logden = torch.logsumexp(sim.masked_fill(eye, -1e9), 1, keepdim=True)
    lp = sim - logden
    cnt = pos.sum(1)
    ok = cnt > 0
    if not ok.any():
        return z.sum() * 0
    return -((lp * pos).sum(1)[ok] / cnt[ok]).mean()

class PrototypeMemory:
    """Eqs. (7)-(9): family prototypes, confident label-free update, MMD drift trigger and rollback."""
    def __init__(self, Z, y, n_classes, T=1.0, eta=0.1, pi0=0.8, m0=0.2, eps_mu=None, eps_H=None):
        self.C = n_classes; self.T = T; self.eta = eta; self.pi0 = pi0; self.m0 = m0
        self.mu = np.stack([Z[y == c].mean(0) for c in range(n_classes)]).astype(np.float32)
        self.eps_mu, self.eps_H = eps_mu, eps_H; self.version = 0

    def proba(self, Z, mu=None):
        mu = self.mu if mu is None else mu
        d2 = ((Z[:, None, :] - mu[None, :, :]) ** 2).sum(-1)
        a = -d2 / self.T; a -= a.max(1, keepdims=True); p = np.exp(a)
        return p / p.sum(1, keepdims=True)

    def propose(self, W):
        p = self.proba(W); top2 = np.sort(p, 1)[:, -2:]
        c = p.argmax(1); conf = top2[:, 1] >= self.pi0; marg = (top2[:, 1] - top2[:, 0]) >= self.m0
        mu2 = self.mu.copy(); n_acc = {}
        for k in range(self.C):
            sel = (c == k) & conf & marg
            if sel.sum() > 0:
                mu2[k] = (1 - self.eta) * self.mu[k] + self.eta * W[sel].mean(0)                    # Eq. (8)
                n_acc[k] = int(sel.sum())
        return mu2, n_acc

    @staticmethod
    def entropy(p):
        return float(-(p * np.log(p + 1e-12)).sum(1).mean())

    def rollback_needed(self, mu2, Vpx):
        dH = self.entropy(self.proba(Vpx, mu2)) - self.entropy(self.proba(Vpx))
        shift = float(np.linalg.norm(mu2 - self.mu, axis=1).max())
        return (dH > self.eps_H) or (shift > self.eps_mu), dH, shift                               # Eq. (9) rule

def mmd2_unbiased(A, B, bw):
    def k(X, Y):
        d2 = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1); return np.exp(-d2 / (2 * bw ** 2))
    m, n = len(A), len(B); Kaa, Kbb, Kab = k(A, A), k(B, B), k(A, B)
    return (Kaa.sum() - np.trace(Kaa)) / (m * (m - 1)) + (Kbb.sum() - np.trace(Kbb)) / (n * (n - 1)) - 2 * Kab.mean()

def drift_test(R, W, bw, n_perm=200, alpha=0.01, rng=None):
    """Eq. (9) trigger: unbiased MMD^2 with a permutation threshold."""
    rng = rng or np.random.default_rng(0)
    obs = mmd2_unbiased(R, W, bw); P = np.vstack([R, W]); m = len(R); null = []
    for _ in range(n_perm):
        i = rng.permutation(len(P)); null.append(mmd2_unbiased(P[i[:m]], P[i[m:]], bw))
    thr = float(np.quantile(null, 1 - alpha))
    return obs > thr, float(obs), thr

def median_bandwidth(Z, n=1000, rng=None):
    rng = rng or np.random.default_rng(0); S = Z[rng.choice(len(Z), min(n, len(Z)), replace=False)]
    d = np.sqrt(((S[:, None] - S[None]) ** 2).sum(-1)); return float(np.median(d[d > 0]))

class HeteroGNN(nn.Module):
    """Eq. (10)-(11): relation-typed mean-aggregation message passing and bilinear corroboration scores."""
    def __init__(self, d_in, n_rel, n_types, d=64, layers=2):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        self.W = nn.ModuleList([nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_rel)]) for _ in range(layers)])
        self.W0 = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
        self.R = nn.Parameter(torch.eye(d).repeat(n_types, n_types, 1, 1) + 0.01 * torch.randn(n_types, n_types, d, d))
    def forward(self, X, edges, edge_weight=None):
        """edges: list (or dict keyed by relation) of LongTensor (2, E_r) [src, dst]; optional per-edge weights
        (used by the GNNExplainer-style R2 baseline)."""
        h = self.inp(X)
        items = list(edges.items()) if isinstance(edges, dict) else list(enumerate(edges))
        for Wl, W0 in zip(self.W, self.W0):
            agg = torch.zeros_like(h)
            for r, e in items:
                if e.numel() == 0: continue
                msg = Wl[int(r)](h[e[0]]); deg = torch.bincount(e[1], minlength=len(h)).clamp_min(1).float()
                if edge_weight is not None and r in edge_weight: msg = msg * edge_weight[r].unsqueeze(1)
                agg = agg.index_add(0, e[1], msg / deg[e[1]].unsqueeze(1))
            h = F.relu(agg + W0(h))
        return h
    def score(self, h, types, pairs):
        Rm = self.R[types[pairs[0]], types[pairs[1]]]                                              # E x d x d
        return torch.sigmoid(torch.einsum("ed,edk,ek->e", h[pairs[0]], Rm, h[pairs[1]]))

def top_k_chains(n_nodes, edge_scores, is_attack, k=5, max_len=4):
    """Eq. (12): k-best paths (sum of log corroboration) ending at ATT&CK nodes, bounded length."""
    import heapq
    adj = {}
    for (u, w), s in edge_scores.items():
        adj.setdefault(u, []).append((w, math.log(max(s, 1e-12))))
    best = []
    for start in range(n_nodes):
        stack = [(start, [start], 0.0)]
        while stack:
            u, path, sc = stack.pop()
            if is_attack[u] and len(path) > 1:
                heapq.heappush(best, (sc, tuple(path)))
                if len(best) > k: heapq.heappop(best)
            if len(path) <= max_len:
                for w, ls in adj.get(u, []):
                    if w not in path: stack.append((w, path + [w], sc + ls))
    return sorted(best, reverse=True)

def integrated_gradients(f, x, baseline, steps=32):
    """IG attributions for Eq. (13); f maps (B x d) -> (B,) scalar outputs."""
    alphas = torch.linspace(0, 1, steps).view(-1, 1)
    xs = (baseline + alphas * (x - baseline)).requires_grad_(True)
    out = f(xs).sum(); g, = torch.autograd.grad(out, xs)
    return ((x - baseline) * g.mean(0)).detach()

def region_relevance(ig, regions, rho_region):
    """Eq. (13): e(r) = rho_{v(r)} * |sum_{j in r} IG_j|."""
    return np.array([rho_region[i] * abs(float(ig[list(r)].sum())) for i, r in enumerate(regions)])

def conformal_threshold(cal_scores, alpha):
    """Eq. (14): q_hat = floor(alpha (n+1))-th smallest of s_i = min_{r in R*_i} e_i(r)."""
    s = np.sort(np.asarray(cal_scores)); k = int(math.floor(alpha * (len(s) + 1)))
    return -np.inf if k < 1 else float(s[k - 1])

def n_params(model):
    return sum(p.numel() for p in model.parameters())
