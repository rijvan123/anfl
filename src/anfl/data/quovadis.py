"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

D3 Quo Vadis: EMBER v2 static features (2381 dims, per class folder) and Speakeasy emulation reports aggregated
per sha256. Layout confirmed during data acquisition: quovadis-ember/{train,test}/{class}/{features.npy,hashes.txt,errors.log};
quovadis-speakeasy/windows_emulation_{trainset,testset}/report_{class}/<sha256>.dat.json = list of entry points with
ep_type, apis[{pc, api_name, args, ret_val}], error, dynamic_code_segments, and optional event lists."""
import os
from collections import Counter

import numpy as np

CLASSES = ["benign", "backdoor", "coinminer", "dropper", "keylogger", "ransomware", "rat", "trojan"]
SPK_DIR = {"clean": "benign", "windows_syswow64": "benign"}
EVENT_KEYS = ("file_access", "registry_access", "network_events", "dropped_files", "mem_access", "handled_exceptions")


def load_static(root, split):
    """Row i of features.npy belongs to the hash with index i in hashes.txt; rows of hashes listed in errors.log were
    left as zeros by the publisher's build script (build_quovadis_ember.py) and are excluded here."""
    Xs, rows = [], []
    for c in CLASSES:
        d = os.path.join(root, split, c)
        X = np.load(os.path.join(d, "features.npy"))
        hs = [l.strip().split(",") for l in open(os.path.join(d, "hashes.txt")) if l.strip()]
        err = [l.strip().split(",") for l in open(os.path.join(d, "errors.log")) if l.strip()]
        assert len(hs) + len(err) == X.shape[0], (c, split, len(hs), len(err), X.shape)
        idx = np.array([int(a) for a, _ in hs])
        if err:
            assert np.all(X[[int(e[0]) for e in err]] == 0), "errored rows are not zero"
        Xs.append(X[idx])
        rows += [{"sha256": b, "row_in_class": int(a), "cls": c, "split": split} for a, b in hs]
    return np.concatenate(Xs), rows


def speakeasy_summary(report, max_seq=512):
    eps = report if isinstance(report, list) else (report.get("entry_points") or [])
    api_c, seq, ev, errs, dyn = Counter(), [], Counter(), Counter(), 0
    for e in eps:
        for a in e.get("apis") or []:
            nm = str(a.get("api_name", "?")).lower()
            api_c[nm] += 1
            if len(seq) < max_seq:
                seq.append(nm)
        for k in EVENT_KEYS:
            v = e.get(k)
            if isinstance(v, (list, dict)):
                ev[k] += len(v)
        er = e.get("error")
        if isinstance(er, dict) and er.get("type"):
            errs[er["type"]] += 1
        dyn += len(e.get("dynamic_code_segments") or [])
    n = sum(api_c.values())
    return {"n_entry_points": len(eps), "n_api_calls": n, "n_unique_apis": len(api_c), "dyn_code_segments": dyn,
            "errors": dict(errs), "events": dict(ev),
            "rel_empty_trace": float(n < 10), "rel_emulation_error": float(sum(errs.values()) > 0),
            "api_counts": dict(api_c), "api_seq": seq}
