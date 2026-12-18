"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Evaluation protocols: P-variant, P-temporal, P-stream, P-base-rate, P-obfuscated, P-challenge,
P-cross-source, P-missing, P-tamper, P-correlation, P-localization. Simulated protocols (missing, tamper) are applied
equally to benign and malicious samples and are labelled 'simulated' in every output."""
import re

import numpy as np
import pandas as pd

BASE_RATES = (0.01, 0.05, 0.10)


def ember_temporal(meta, n_val_weeks=4):
    """P-temporal on EMBER2024: train weeks (files *_train) -> test weeks (*_test); last n_val_weeks of train = val."""
    tr = meta["member"].str.endswith("_train")
    te = meta["member"].str.endswith("_test")
    ch = meta["member"].str.contains("challenge")
    wk = meta["week_id"]
    last = wk[tr].max()
    split = np.where(ch, "challenge", np.where(te, "test", np.where(tr & (wk > last - n_val_weeks), "val", "train")))
    return pd.Series(split, index=meta.index)


def stream_windows(meta, split_col="split", time_col="week_id", split="test"):
    """P-stream: time-ordered windows (one per week, or per month for WinMET/Quo Vadis)."""
    m = meta[meta[split_col] == split]
    return [g.index.to_numpy() for _, g in m.sort_values(time_col).groupby(time_col, sort=True)]


def base_rate_subsample(idx, y, pi, seed=0):
    """P-base-rate: keep all benign test samples; draw malicious so that prevalence = pi."""
    rng = np.random.default_rng(seed)
    idx = np.asarray(idx); y = np.asarray(y)
    ben, mal = idx[y == 0], idx[y == 1]
    n_mal = int(round(pi * len(ben) / (1 - pi)))
    if n_mal > len(mal):
        n_ben = int(round(len(mal) * (1 - pi) / pi)); ben = rng.choice(ben, n_ben, replace=False); n_mal = len(mal)
    return np.sort(np.concatenate([ben, rng.choice(mal, n_mal, replace=False)]))


def challenge_protocol(meta):
    """P-challenge: EMBER2024 challenge malware (Win32/Win64) against the benign files of the test weeks."""
    return np.sort(np.concatenate([meta.index[meta.split == "challenge"].to_numpy(),
                                   meta.index[(meta.split == "test") & (meta.label == 0)].to_numpy()]))


def mask_views(avail, rate, seed=0, keep_one=True):
    """P-missing (simulated): drop each available view independently with probability `rate`, keeping >=1 view."""
    rng = np.random.default_rng(seed)
    a = avail.copy().astype(bool)
    drop = rng.random(a.shape) < rate
    a &= ~drop
    if keep_one:
        empty = ~a.any(1)
        for i in np.where(empty)[0]:
            cand = np.where(avail[i])[0]
            if len(cand):
                a[i, rng.choice(cand)] = True
    return a


def tamper_ledger(entries, k=1, seed=0):
    """P-tamper (simulated): alter the payload of k random ledger entries; Ledger.verify must flag the first."""
    import copy
    rng = np.random.default_rng(seed)
    e = copy.deepcopy(entries)
    pos = sorted(rng.choice(len(e), size=min(k, len(e)), replace=False).tolist())
    for p in pos:
        ev = e[p]["event"]; ev["payload"] = {**(ev.get("payload") or {}), "_tampered": True}
    return e, pos


_SUF = re.compile(r"(ex)?[aw]$")


def norm_api(name, strip_suffix=True):
    """P-cross-source token normalisation (CAPEv2 'CreateFileW' <-> Speakeasy 'kernel32.CreateFileW')."""
    n = str(name).split(".")[-1].lower()
    if n.startswith("nt") and len(n) > 3 and n[2:3].isalpha():
        pass
    return _SUF.sub("", n) if strip_suffix and len(n) > 4 else n


def api_vocab_overlap(cape_counts, spk_counts, top=1000):
    """Share of the most frequent normalised API names shared by the two sandboxes (cross-source coverage)."""
    a = {norm_api(k) for k, _ in sorted(cape_counts.items(), key=lambda t: -t[1])[:top]}
    b = {norm_api(k) for k, _ in sorted(spk_counts.items(), key=lambda t: -t[1])[:top]}
    return {"cape_top": len(a), "speakeasy_top": len(b), "shared": len(a & b),
            "jaccard": len(a & b) / max(len(a | b), 1)}


def leakage_check(df, id_col, split_col):
    """No identifier may occur in two splits (sample-level leakage)."""
    g = df[df[split_col].notna()].groupby(id_col)[split_col].nunique()
    return int((g > 1).sum())
