"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Evaluation metrics (Eqs. 16-20 and those defined in words)."""
import numpy as np
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score, roc_curve, adjusted_rand_score

def macro_f1(y, p): return float(f1_score(y, p, average="macro"))
def gen_gap(f1_seen, f1_unseen): return f1_seen - f1_unseen                                         # Eq. (16)
def mcc(y, p): return float(matthews_corrcoef(y, p))
def auroc(y, s): return float(roc_auc_score(y, s))                                                  # Eq. (17)
def chain_precision_at_k(chains, gt_links, k):
    top = chains[:k]
    return float(np.mean([all((a, b) in gt_links for a, b in zip(c[:-1], c[1:])) for c in top])) if top else np.nan
def ari(a, b): return float(adjusted_rand_score(a, b))                                              # Eq. (18)
def prec_rec_at_k(scores, gt, k):                                                                   # Eq. (19)
    top = set(np.argsort(-np.asarray(scores))[:k]); hit = len(top & set(gt))
    return hit / k, hit / max(len(gt), 1)
def deletion_auc(curve): return float(np.trapezoid(curve, np.linspace(0, 1, len(curve))))
def base_rate_precision(tpr, fpr, pi): return tpr * pi / (tpr * pi + fpr * (1 - pi))                # Eq. (20)
def tpr_at_fpr(y, s, fpr_target=0.01):
    fpr, tpr, _ = roc_curve(y, s); return float(np.interp(fpr_target, fpr, tpr))
def ece(probs, y, bins=15):
    conf = probs.max(1); pred = probs.argmax(1); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)
def bootstrap_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x)
    b = [rng.choice(x, len(x)).mean() for _ in range(n)]; return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
