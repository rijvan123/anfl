"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Consolidate EMBER2024 per-week outputs into one compressed archive per source zip (X float32 rows aligned with meta)."""
import sys, os, glob, gzip, shutil, json
import numpy as np, pandas as pd
IN, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True)
groups = {}
for f in sorted(glob.glob(os.path.join(IN, "meta_*.parquet"))):
    stem = os.path.basename(f)[5:-8]
    grp = "challenge" if "challenge" in stem else stem.split("_", 2)[2]   # e.g. Win32_train
    groups.setdefault(grp, []).append(stem)
man = {}
for grp, stems in groups.items():
    Xs, ms = [], []
    for s in stems:
        m = pd.read_parquet(os.path.join(IN, f"meta_{s}.parquet")); X = np.load(os.path.join(IN, f"X_{s}.npy"))
        assert len(m) == len(X); ms.append(m); Xs.append(X)
    M = pd.concat(ms, ignore_index=True); X = np.concatenate(Xs) if Xs else np.zeros((0, 2568), np.float32)
    np.savez_compressed(os.path.join(OUT, f"D1_{grp}_X.npz"), X=X, sha256=M.sha256.to_numpy())
    M.to_parquet(os.path.join(OUT, f"D1_{grp}_meta.parquet"), index=False)
    with gzip.open(os.path.join(OUT, f"D1_{grp}_capa_imports.jsonl.gz"), "wb") as fo:
        for s in stems:
            with gzip.open(os.path.join(IN, f"extra_{s}.jsonl.gz"), "rb") as fi: shutil.copyfileobj(fi, fo)
    with gzip.open(os.path.join(OUT, f"D1_{grp}_all_sha256.txt.gz"), "wt") as fo:
        for s in stems: fo.write(gzip.open(os.path.join(IN, f"allsha_{s}.txt.gz"), "rt").read() + "\n")
    man[grp] = {"members": len(stems), "rows": len(M), "dims": int(X.shape[1])}
    print(grp, man[grp], flush=True)
json.dump({"stats": [json.load(open(f)) for f in sorted(glob.glob(os.path.join(IN, "stats_*.json")))], "groups": man},
          open(os.path.join(OUT, "D1_member_stats.json"), "w"), indent=0)
