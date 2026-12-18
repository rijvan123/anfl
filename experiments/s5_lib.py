"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Shared experiment helpers: result logging (every number tagged measured/simulated), ANFL training, threshold metrics."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
from anfl.paths import WORK  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import os, sys, json, time, math
import numpy as np, torch, torch.nn.functional as F
from anfl import metrics as M
from anfl.models import ANFLNet, loss_cls, loss_variant_contrast, loss_infonce, n_params
R = WORK + "/results"

class Log:
    def __init__(self, name):
        os.makedirs(R, exist_ok=True); self.p = os.path.join(R, name + ".jsonl")
    def __call__(self, **kw):
        kw.setdefault("label", "measured"); kw["t"] = time.strftime("%H:%M:%S")
        with open(self.p, "a") as f:
            f.write(json.dumps(kw, default=float) + "\n")
    def done(self):
        s = set()
        if os.path.exists(self.p):
            for l in open(self.p):
                r = json.loads(l); s.add((r.get("exp"), r.get("dataset"), r.get("method"), r.get("seed")))
        return s

def seed_all(s):
    np.random.seed(s); torch.manual_seed(s)

def thr_at_fpr(y_val, s_val, fpr=0.01):
    b = np.sort(s_val[y_val == 0]); return float(b[min(len(b) - 1, int(math.ceil((1 - fpr) * len(b))) - 1)]) if len(b) else 0.5

def det_metrics(y, s, thr):
    p = (s >= thr).astype(int); P = np.stack([1 - s, s], 1)
    tpr = float(p[y == 1].mean()) if (y == 1).any() else float("nan"); fpr = float(p[y == 0].mean()) if (y == 0).any() else float("nan")
    out = {"tpr": tpr, "fpr": fpr}
    if len(set(y)) > 1:
        out.update(auroc=M.auroc(y, s), macro_f1=M.macro_f1(y, p), mcc=M.mcc(y, p), tpr_at_1pct=M.tpr_at_fpr(y, s, 0.01),
                   ece=M.ece(P, y))
    for pi in (0.01, 0.05, 0.10):
        out[f"prec_base_{pi}"] = M.base_rate_precision(tpr, fpr, pi) if (tpr == tpr and fpr == fpr and tpr + fpr > 0) else float("nan")
    return out

def train_anfl(V, I, A, y, yf, clus, tr_idx, n_cls, seed, epochs=8, lam_nce=0.05, lam_var=0.1, nce_pair=(0, 2), d=64,
               no_rel=False, lr=1e-3, bs=256, w_det=None):
    """Eqs. (2)-(6). no_rel=True replaces reliability indicators with zeros (attention fusion without reliability)."""
    seed_all(seed)
    Vt = [torch.as_tensor(v) for v in V]
    It = [torch.zeros_like(torch.as_tensor(i)) if no_rel else torch.as_tensor(i) for i in I]
    At = torch.as_tensor(A); yt = torch.as_tensor(y); yft = torch.as_tensor(yf); ct = torch.as_tensor(clus)
    net = ANFLNet([v.shape[1] for v in V], [i.shape[1] for i in I], max(n_cls, 1), d=d)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed); ids = np.array(tr_idx)
    for ep in range(epochs):
        rng.shuffle(ids); net.train()
        for b in range(0, len(ids), bs):
            j = torch.as_tensor(ids[b:b + bs])
            z, rho, beta, H = net([v[j] for v in Vt], [i[j] for i in It], At[j])
            l = loss_cls(net.det(z), yt[j], net.cls(z), yft[j], w_det)
            if lam_var > 0: l = l + lam_var * loss_variant_contrast(z, yft[j], ct[j])
            if lam_nce > 0 and nce_pair is not None:
                a, b2 = nce_pair; m = (At[j][:, a] > 0) & (At[j][:, b2] > 0)
                if m.sum() > 4: l = l + lam_nce * loss_infonce(H[m][:, a], H[m][:, b2])
            opt.zero_grad(); l.backward(); opt.step()
    net.eval(); net._no_rel = no_rel
    return net

@torch.no_grad()
def anfl_forward(net, V, I, A, bs=4096):
    Zs, Ps, Fs, Bs = [], [], [], []
    n = len(A)
    for b in range(0, n, bs):
        sl = slice(b, b + bs)
        It = [torch.zeros(i[sl].shape) if getattr(net, "_no_rel", False) else torch.as_tensor(i[sl]) for i in I]
        z, rho, beta, H = net([torch.as_tensor(v[sl]) for v in V], It, torch.as_tensor(A[sl]))
        Zs.append(z.numpy()); Ps.append(F.softmax(net.det(z), 1)[:, 1].numpy()); Fs.append(F.softmax(net.cls(z), 1).numpy()); Bs.append(beta.numpy())
    return np.concatenate(Zs), np.concatenate(Ps), np.concatenate(Fs), np.concatenate(Bs)
