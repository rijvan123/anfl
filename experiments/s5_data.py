"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S5 data caches built from S4 outputs. Real data only. Scalers/vocabularies fitted on training rows only.
D1: 20% keyed-hash subset of the S4 EMBER2024 sample (~1,000 files per week; CPU budget) + every challenge file.
D3: 30% keyed-hash subset of Quo Vadis files that have both views. D2/D5: full."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
from anfl.paths import WORK, INDEX, DATA  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import os, sys, json, gzip, glob, hashlib, collections
import numpy as np, pandas as pd
P = DATA + "/parsed"; IDX = INDEX; C = WORK + "/cache"
def kh(s, key=b"anfl-s5"):
    return int.from_bytes(hashlib.blake2b(s.encode(), key=key, digest_size=8).digest(), "big") / 2 ** 64
def slog(X):
    return np.sign(X) * np.log1p(np.abs(X))

def build_d1(frac=0.20):
    from thrember.features import PEFeatureExtractor
    from anfl.data.ember import block_slices, V1_BLOCKS, V2_BLOCKS
    idx = pd.read_parquet(os.path.join(IDX, "D1_index.parquet"))
    d = idx[(idx.split == "challenge") | (idx.sha256.map(kh) < frac)].reset_index(drop=True)
    X = np.zeros((len(d), 2568), np.float32); caps = [[] for _ in range(len(d))]; pos = {s: i for i, s in enumerate(d.sha256)}
    for mem, g in d.groupby("member"):
        A = np.load(os.path.join(P, "D1", f"X_{mem}.npy"), mmap_mode="r"); X[g.index] = A[g.row.to_numpy()]
        want = set(g.sha256)
        for l in gzip.open(os.path.join(P, "D1", f"extra_{mem}.jsonl.gz"), "rt"):
            if l[12:76] in want:
                r = json.loads(l); caps[pos[r["sha256"]]] = r["caps"] + ["ttp:" + t for t in r["ttps_active"]]
    tr = (d.split == "train").to_numpy()
    voc = [c for c, _ in collections.Counter(c for cs, t in zip(caps, tr) if t for c in cs).most_common(512)]
    vi = {c: i for i, c in enumerate(voc)}
    X3 = np.zeros((len(d), len(voc)), np.float32)
    for i, cs in enumerate(caps):
        for c in cs:
            if c in vi: X3[i, vi[c]] = 1
    sl = block_slices(PEFeatureExtractor())
    v1 = np.concatenate([np.arange(*sl[b]) for b in V1_BLOCKS]); v2 = np.concatenate([np.arange(*sl[b]) for b in V2_BLOCKS])
    Xl = slog(X); mu, sd = Xl[tr].mean(0), Xl[tr].std(0) + 1e-6; Xs = ((Xl - mu) / sd).astype(np.float32)
    relc = [c for c in d.columns if c.startswith("rel_")]
    R = d[relc].fillna(0).to_numpy(np.float32); R = (R - R[tr].mean(0)) / (R[tr].std(0) + 1e-6)
    fam = d.family.where(d.label == 1, "")
    topf = [f for f, n in fam[tr & (fam != "")].value_counts().items() if n >= 30][:50]
    fi = {f: i for i, f in enumerate(topf)}
    np.savez(os.path.join(C, "D1.npz"), V1=Xs[:, v1], V2=Xs[:, v2], V3=X3, R=R, y=d.label.to_numpy().astype(np.int64),
             yf=fam.map(lambda f: fi.get(f, -1)).to_numpy().astype(np.int64), raw_full=X)
    d[["sha256", "split", "week_id", "label", "family", "cluster", "vsplit", "obf_tag", "obf_entropy", "packer", "file_type"]].to_parquet(os.path.join(C, "D1_meta.parquet"), index=False)
    json.dump({"rel_cols": relc, "families": topf, "capa_vocab": voc, "rows": len(d), "frac": frac}, open(os.path.join(C, "D1_info.json"), "w"))
    print("D1", len(d), d.split.value_counts().to_dict(), "families", len(topf))

def build_d3(frac=0.30):
    from anfl import baselines as B
    j = pd.read_parquet(os.path.join(IDX, "D3_index.parquet"))
    d = j[(j.has_static == 1) & (j.has_spk == 1) & (j.sha256.map(kh) < frac)].reset_index(drop=True)
    Xs_ = {s: np.load(os.path.join(P, "D3", f"qv_static_X_{s}.npy"), mmap_mode="r") for s in ("train", "test")}
    sm = {s: pd.read_parquet(os.path.join(P, "D3", f"qv_static_meta_{s}.parquet")) for s in ("train", "test")}
    rowmap = {}
    for s in ("train", "test"):
        for i, h in enumerate(sm[s].sha256):
            rowmap.setdefault(h, (s, i))
    X = np.stack([Xs_[rowmap[h][0]][rowmap[h][1]] for h in d.sha256]).astype(np.float32)
    want = set(d.sha256); seqs, cnts = {}, {}
    for l in gzip.open(os.path.join(P, "D3", "qv_speakeasy_extra.jsonl.gz"), "rt"):
        r = json.loads(l)
        if r["sha256"] in want: seqs[r["sha256"]] = r["api_seq"]; cnts[r["sha256"]] = r["api_counts"]
    tr = (d.split == "train").to_numpy()
    Xl = slog(X); mu, sd = Xl[tr].mean(0), Xl[tr].std(0) + 1e-6; Xs = ((Xl - mu) / sd).astype(np.float32)
    vocab = B.build_vocab([seqs[h] for h in d.sha256[tr]], min_count=3, max_size=2048)
    tok = B.encode_seqs([seqs[h] for h in d.sha256], vocab, 256)
    # bag-of-API view (V4) over train vocabulary, log counts
    X4 = np.zeros((len(d), len(vocab) + 2), np.float32)
    for i, h in enumerate(d.sha256):
        for a, n in cnts[h].items():
            X4[i, vocab.get(a, 1)] += n
    X4 = np.log1p(X4); m4, s4 = X4[tr].mean(0), X4[tr].std(0) + 1e-6; X4 = (X4 - m4) / s4
    sp = pd.read_parquet(os.path.join(P, "D3", "qv_speakeasy_records.parquet")).drop_duplicates("sha256").set_index("sha256")
    R4 = sp.loc[d.sha256, ["rel_empty_trace", "rel_emulation_error", "n_api_calls", "n_unique_apis"]].to_numpy(np.float32)
    R4[:, 2:] = np.log1p(R4[:, 2:]); R4 = (R4 - R4[tr].mean(0)) / (R4[tr].std(0) + 1e-6)
    Xr = slog(X)
    R1 = np.stack([Xr[:, 0], Xr[:, 1]], 1)  # EMBER v2 'general' size/vsize as static indicators
    R1 = (R1 - R1[tr].mean(0)) / (R1[tr].std(0) + 1e-6)
    cls = sorted(d.cls.unique()); ci = {c: i for i, c in enumerate(cls)}
    np.savez(os.path.join(C, "D3.npz"), V1=Xs, V4=X4.astype(np.float32), TOK=tok, R1=R1.astype(np.float32), R4=R4,
             y=d.label.to_numpy().astype(np.int64), ycls=d.cls.map(ci).to_numpy().astype(np.int64))
    d[["sha256", "split", "cls", "label"]].to_parquet(os.path.join(C, "D3_meta.parquet"), index=False)
    json.dump({"rows": len(d), "frac": frac, "classes": cls, "vocab": vocab}, open(os.path.join(C, "D3_info.json"), "w"))
    print("D3", len(d), d.split.value_counts().to_dict())

if __name__ == "__main__":
    os.makedirs(C, exist_ok=True)
    for w in sys.argv[1:]:
        {"d1": build_d1, "d3": build_d3}[w]()
