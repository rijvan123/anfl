"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Build compact tensors for the D2 WinMET evidence graphs (S4 graphs, crosswalk-finalised). Features only; no binaries."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
from anfl.paths import WORK, INDEX, DATA  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import gzip, json, sys, os, zlib, numpy as np, pandas as pd
from multiprocessing import Pool
P = DATA + "/parsed/D2"; O = WORK + "/cache/d2"
TYPES = ["process", "api_window", "network_event", "file_registry_event", "signature", "attack_technique"]
CATS = ['system', 'process', 'misc', 'registry', 'filesystem', 'threading', 'synchronization', '__notification__', 'device',
        'com', 'network', 'crypto', 'hooking', 'windows', 'services', 'browser']
def hb(s, m): return zlib.crc32(s.encode()) % m
# column layout
O_T, O_W, O_P, O_E, O_S, O_A = 0, 6, 56, 65, 68, 102; DIM = 118
def feat(nodes, rel_anti, rel_empty):
    n = len(nodes); X = np.zeros((n, DIM), np.float32); I = np.zeros((n, 5), np.float32)
    tok = np.full((n, 16), -1, np.int64); strs = []
    first_proc = True
    for i, (t, a) in enumerate(nodes):
        X[i, O_T + TYPES.index(t)] = 1
        if t == "api_window":
            c = a["cats"]; tot = sum(c.values())
            for k, v in c.items():
                if k in CATS: X[i, O_W + CATS.index(k)] = np.log1p(v)
            X[i, O_W + 16] = tot / 64; X[i, O_W + 17] = a["w"] / 48
            for s in a["seq16"]: X[i, O_W + 18 + hb(s, 32)] += 1
            X[i, O_W + 18:O_W + 50] = np.log1p(X[i, O_W + 18:O_W + 50])
            I[i] = [c.get("__notification__", 0) / max(tot, 1), tot / 64, a["w"] == 0, np.log1p(rel_anti), rel_empty]
            strs.append(("w", i, a["seq16"], list(c.keys())))
        elif t == "process":
            X[i, O_P] = np.log1p(a["n_calls"]) / 10; X[i, O_P + 1 + hb(a["name"].lower(), 8)] = 1
        elif t in ("network_event", "file_registry_event"):
            X[i, O_E] = np.log1p(a["count"]); 
            for o in a.get("ops", []): X[i, O_E + 1 + (o == "registry")] = 1
        elif t == "signature":
            X[i, O_S] = a["severity"] / 5; X[i, O_S + 1] = (a["confidence"] or 0) / 100; X[i, O_S + 2 + hb(a["name"], 32)] = 1
            strs.append(("s", i, a["name"]))
        elif t == "attack_technique":
            X[i, O_A + hb(a["id"], 16)] = 1; strs.append(("a", i, a["id"]))
    return X, I, strs
def run(v):
    idx = pd.read_parquet(INDEX + "/D2_index.parquet", columns=["sha256", "rel_anti_analysis_sigs", "rel_empty_trace"]).set_index("sha256")
    Xs, Is, Ts, Es, Gs, meta, strs = [], [], [], [], [], [], []
    with gzip.open(f"{P}/winmet_v{v}_graphs.jsonl.gz", "rt") as f:
        for l in f:
            g = json.loads(l); sha = g["sha256"]
            if sha not in idx.index: continue
            r = idx.loc[sha]; ra = float(np.nan_to_num(r.rel_anti_analysis_sigs)); re_ = float(np.nan_to_num(r.rel_empty_trace))
            X, I, st = feat(g["nodes"], ra, re_)
            T = np.array([TYPES.index(t) for t, _ in g["nodes"]], np.int8)
            E = np.array([(int(k), u, w) for k, es in g["edges"].items() for u, w in es], np.int32).reshape(-1, 3)
            G = np.array(g["gt_marks"], np.int32).reshape(-1, 2)
            Xs.append(X.astype(np.float16)); Is.append(I.astype(np.float16)); Ts.append(T); Es.append(E); Gs.append(G)
            meta.append((sha, len(T), len(E), len(G))); strs.append(st)
    np.savez(f"{O}/v{v}.npz", X=np.concatenate(Xs), I=np.concatenate(Is), T=np.concatenate(Ts), E=np.concatenate(Es), G=np.concatenate(Gs))
    pd.DataFrame(meta, columns=["sha256", "n_nodes", "n_edges", "n_gt"]).to_parquet(f"{O}/v{v}_meta.parquet")
    with gzip.open(f"{O}/v{v}_strs.jsonl.gz", "wt") as f:
        for s in strs: f.write(json.dumps(s) + "\n")
    return v, len(meta)
if __name__ == "__main__":
    with Pool(2) as p:
        for r in p.imap_unordered(run, [1, 2, 3, 4, 5]): print(r, flush=True)
