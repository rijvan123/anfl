"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Variant clusters (design document, variant clusters): import-table signature, MinHash Jaccard merge, chronological split."""
import hashlib
import numpy as np

def import_signature(imports):
    """imports: dict dll -> list of functions (EMBER raw 'imports') or list of 'dll!func' strings."""
    if isinstance(imports, dict):
        items = sorted(f"{d.lower()}!{fn.lower()}" for d, fns in imports.items() for fn in (fns or []))
    else:
        items = sorted(s.lower() for s in imports)
    return hashlib.sha1("|".join(items).encode()).hexdigest(), set(items)

def section_layout_signature(sections, entry_name=None):
    """Alternative key: ordered section names + log2-binned virtual sizes + entry section index."""
    names = [s.get("name", "") for s in sections]
    sizes = [int(np.log2(max(int(s.get("vsize", s.get("virtual_size", 1)) or 1), 1))) for s in sections]
    ent = names.index(entry_name) if entry_name in names else -1
    return hashlib.sha1(f"{names}|{sizes}|{ent}".encode()).hexdigest()

def minhash(items, n_perm=128, seed=1):
    rng = np.random.default_rng(seed); a = rng.integers(1, 2**61 - 1, n_perm); b = rng.integers(0, 2**61 - 1, n_perm)
    if not items: return np.full(n_perm, np.iinfo(np.int64).max)
    h = np.array([int(hashlib.md5(x.encode()).hexdigest()[:15], 16) for x in items], dtype=object)
    return np.array([min((int(ai) * int(x) + int(bi)) % (2**61 - 1) for x in h) for ai, bi in zip(a, b)])

def merge_signatures(sig_sets, thr=0.9, n_perm=128):
    """Single-link merge of signatures whose estimated Jaccard >= thr (union-find)."""
    keys = list(sig_sets); mh = {k: minhash(sig_sets[k], n_perm) for k in keys}
    parent = {k: k for k in keys}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if np.mean(mh[a] == mh[b]) >= thr: parent[find(a)] = find(b)
    return {k: find(k) for k in keys}

def chronological_cluster_split(cluster_first_seen, frac=(0.6, 0.2, 0.2)):
    """cluster_first_seen: dict cluster -> first-seen date of earliest member. Returns cluster -> split."""
    order = sorted(cluster_first_seen, key=cluster_first_seen.get); n = len(order)
    a = int(round(frac[0] * n)); b = int(round((frac[0] + frac[1]) * n))
    return {c: ("train" if i < a else "val" if i < b else "test") for i, c in enumerate(order)}

def eligible_families(fam_cluster_sizes, min_clusters=3, min_size=5):
    return [f for f, sizes in fam_cluster_sizes.items() if sum(s >= min_size for s in sizes) >= min_clusters]


def merge_signatures_lsh(sig_sets, thr=0.9, n_perm=128, seed=1):
    """Scalable version of merge_signatures: MinHash-LSH candidate pairs (datasketch), then union-find on pairs whose
    estimated Jaccard >= thr. thr >= 1.0 means exact import signatures only (no merging)."""
    keys = list(sig_sets)
    parent = {k: k for k in keys}
    if thr >= 1.0 or len(keys) < 2:
        return parent
    from datasketch import MinHash, MinHashLSH
    lsh = MinHashLSH(threshold=thr, num_perm=n_perm); mh = {}
    for k in keys:
        m = MinHash(num_perm=n_perm, seed=seed)
        for x in sig_sets[k]:
            m.update(x.encode())
        mh[k] = m; lsh.insert(k, m)
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for k in keys:
        for o in lsh.query(mh[k]):
            if o != k and mh[k].jaccard(mh[o]) >= thr:
                parent[find(k)] = find(o)
    return {k: find(k) for k in keys}


def build_variant_clusters(df, fam_col, key_col, items_by_key=None, thr=0.9, date_col="date", min_clusters=3, min_size=5):
    """Within each family, cluster samples by key (import signature) with optional Jaccard merging of keys.
    Returns df with 'cluster' and 'vsplit' columns plus a summary dict (design document, variant clusters)."""
    import pandas as pd
    df = df.copy(); df["cluster"] = None
    for fam, g in df.groupby(fam_col):
        keys = g[key_col].unique().tolist()
        if items_by_key is not None and thr < 1.0:
            rep = merge_signatures_lsh({k: items_by_key.get(k, set()) or {k} for k in keys}, thr=thr)
        else:
            rep = {k: k for k in keys}
        df.loc[g.index, "cluster"] = [f"{fam}::{rep[k]}" for k in g[key_col]]
    sizes = df.groupby([fam_col, "cluster"]).size()
    fam_sizes = {f: s.tolist() for f, s in sizes.groupby(level=0)}
    elig = set(eligible_families(fam_sizes, min_clusters, min_size))
    df["vsplit"] = "other"
    for fam in elig:
        g = df[df[fam_col] == fam]
        big = [c for c, n in g.groupby("cluster").size().items() if n >= min_size]
        first = g[g.cluster.isin(big)].groupby("cluster")[date_col].min().to_dict()
        sp = chronological_cluster_split(first)
        m = g.cluster.isin(big)
        df.loc[g.index[m], "vsplit"] = g.loc[m, "cluster"].map(sp)
        df.loc[g.index[~m], "vsplit"] = "other"
    summ = {"families": int(df[fam_col].nunique()), "eligible_families": len(elig),
            "clusters_total": int(df["cluster"].nunique()),
            "clusters_eligible": int(df.loc[df.vsplit.isin(["train", "val", "test"]), "cluster"].nunique()),
            "samples_eligible": int(df.vsplit.isin(["train", "val", "test"]).sum()),
            "test_clusters": int(df.loc[df.vsplit == "test", "cluster"].nunique()),
            "leak_clusters_across_splits": int(df[df.vsplit != "other"].groupby("cluster")["vsplit"].nunique().gt(1).sum())}
    return df, summ
