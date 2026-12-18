"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

D5 MemMal-D2024 loader (memory view V5; separate benchmark, never joined by sample).
Cleans the 'Year ' column name and month typos; groups dumps by sample hash; drops exact duplicate rows."""
import re
import numpy as np
import pandas as pd

MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "arp": 4, "may": 5, "msy": 5, "jun": 6, "jul": 7, "aug": 8,
          "sep": 9, "oct": 10, "nov": 11, "nom": 11, "dec": 12, "dem": 12, "dev": 12}

def clean_month(m):
    if not isinstance(m, str):
        return np.nan
    s = m.strip().lower()
    if s.startswith("marh"):
        return 3
    return MONTHS.get(s[:3], np.nan)

def load(malware_csv, benign_csv):
    m = pd.read_csv(malware_csv, low_memory=False)
    b = pd.read_csv(benign_csv, low_memory=False)
    log = {"raw_rows_malware": len(m), "raw_rows_benign": len(b),
           "exact_dup_malware": int(m.duplicated().sum()), "exact_dup_benign": int(b.duplicated().sum())}
    m = m.drop_duplicates().copy(); b = b.drop_duplicates().copy()
    for t in (m, b):
        t.rename(columns={"Year ": "year", "Month": "month_raw", "Category": "category", "Class": "cls"}, inplace=True)
    parts = m["category"].str.extract(r"^(?P<mtype>[^-]+)-(?P<family>[^-]+)-(?P<sample>[0-9a-fA-F]{20,64})-(?P<dump>\d+)")
    m = pd.concat([m, parts], axis=1)
    m["month"] = m["month_raw"].map(clean_month)
    log["month_unparsed"] = int(m["month"].isna().sum())
    log["family_unparsed_rows"] = int(m["family"].isna().sum())
    log["hash_len_counts"] = m["sample"].str.len().value_counts().to_dict()
    b["mtype"], b["family"], b["sample"], b["dump"], b["month"] = "Benign", "Benign", None, None, np.nan
    # benign rows carry no file hash: each row is its own group
    b["sample"] = ["benign-%d" % i for i in range(len(b))]
    feats = [c for c in m.columns if "." in c]
    df = pd.concat([m, b], ignore_index=True)
    df["y_det"] = (df["cls"].str.lower() == "malware").astype(int)
    log.update({"rows_after_dedup": len(df), "malware_samples_unique": int(m["sample"].nunique()),
                "families": int(m["family"].nunique()), "n_features": len(feats)})
    return df, feats, log

def temporal_family_split(df, frac=(0.6, 0.2, 0.2), seed=0):
    """Per-family chronological split of *samples* (not dumps) by malware year then month:
    earliest 60% train, next 20% validation, last 20% test. Benign rows are split randomly by row group
    (no dates available), stated as a limitation."""
    rng = np.random.default_rng(seed)
    split = pd.Series(index=df.index, dtype=object)
    mal = df[df.y_det == 1]
    for fam, g in mal.groupby("family"):
        s = g.groupby("sample")[["year", "month"]].min().sort_values(["year", "month"], na_position="last")
        n = len(s); a = int(round(frac[0] * n)); b_ = int(round((frac[0] + frac[1]) * n))
        lab = {k: ("train" if i < a else "val" if i < b_ else "test") for i, k in enumerate(s.index)}
        split.loc[g.index] = g["sample"].map(lab)
    ben = rng.permutation(df[df.y_det == 0].index.to_numpy())
    a = int(frac[0] * len(ben)); b_ = int((frac[0] + frac[1]) * len(ben))
    split.loc[ben[:a]] = "train"; split.loc[ben[a:b_]] = "val"; split.loc[ben[b_:]] = "test"
    return split
