"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Forensic reliability indicators (iota_v in Eq. 2). Fitted on training data only."""
import numpy as np

class MemoryIndicators:
    """V5 indicators: share of plugin groups that returned all zeros (missing-plugin rate) and
    share of features equal to the training mode (zero-variance proxy)."""
    def fit(self, X, feats):
        self.groups = {}
        for j, f in enumerate(feats):
            self.groups.setdefault(f.split(".")[0], []).append(j)
        self.mode = np.array([np.bincount(np.clip(X[:, j], 0, None).astype(np.int64).clip(0, 10**6)).argmax()
                              if np.allclose(X[:, j], np.round(X[:, j])) else np.median(X[:, j]) for j in range(X.shape[1])])
        return self

    def transform(self, X):
        miss = np.stack([(np.abs(X[:, idx]).sum(1) == 0) for idx in self.groups.values()], 1).mean(1)
        atmode = (np.isclose(X, self.mode[None, :])).mean(1)
        return np.stack([miss, atmode], 1).astype(np.float32)

def pe_static_indicators(rec):
    """V1/V2 indicators from an EMBER2024 v3 raw record (field names to be confirmed on data).
    Returns a dict; missing fields yield NaN and are counted as parse failures."""
    out = {}
    g = lambda *ks: _get(rec, ks)
    ts = g("header", "coff", "timestamp")
    out["ts_implausible"] = float(ts is not None and (ts == 0 or ts < 788918400))  # before 1995 or zero
    out["n_pefile_warnings"] = float(len(g("pefile_warnings") or []))
    sig = g("authenticode")
    out["authenticode_absent"] = float(not sig)
    secs = g("section", "sections") or []
    ent = [s.get("entropy", np.nan) for s in secs if isinstance(s, dict)]
    out["max_section_entropy"] = float(np.nanmax(ent)) if ent else np.nan
    out["share_high_entropy"] = float(np.mean([e > 7.2 for e in ent])) if ent else np.nan
    return out

def cape_dynamic_indicators(report):
    """V4 indicators from a CAPEv2 report dict (structure: behavior.processes[].calls[], signatures[])."""
    procs = (report.get("behavior") or {}).get("processes") or []
    ncalls = sum(len(p.get("calls") or []) for p in procs)
    sigs = report.get("signatures") or []
    anti = sum(1 for s in sigs if any(k in str(s.get("name", "")).lower() for k in ("antivm", "antisandbox", "antidebug", "anti_vm", "anti-")))
    return {"empty_trace": float(ncalls < 10), "n_processes": float(len(procs)),
            "anti_analysis_sigs": float(anti),
            "error_exit_share": float(np.mean([bool(p.get("exit_code")) for p in procs])) if procs else np.nan}

def _get(d, ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d
