"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S6 Table 6: reproduced rows (measured here, same data/split/threshold rule as ANFL, 5 seeds, paired two-tailed t-tests,
Holm across all reproduced comparisons, Cohen's d_z, bootstrap 95% CI of the mean difference) kept apart from rows
"reported in [n]" (numbers copied verbatim from the cited paper; not comparable with ours)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))  # shared helpers
import sys, json, numpy as np, pandas as pd
from analysis import load, paired, holm, series
df = load(); df = df[~df._file.str.contains("superseded")]
def ser(exp, metric, method, **f):
    return series(df, exp, metric, **f).get(method, {})
def ms(d): v = np.array(list(d.values()), float); return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"
comp = [  # row id, method shown, ref, data/protocol, metric, exp, metric key, method key, ANFL key, filters, higher_better
 ("A1","Nebula-style API transformer","[4]","D3 Quo Vadis, P-temporal (Speakeasy API sequences)","TPR at 1% FPR","P-temporal","tpr_at_1pct","Nebula-style (reproduced)","ANFL",{"dataset":"D3"},1),
 ("A1","Nebula-style API transformer","[4]","D3 Quo Vadis, P-temporal","AUROC","P-temporal","auroc","Nebula-style (reproduced)","ANFL",{"dataset":"D3"},1),
 ("A1","Nebula-style API transformer","[4]","D3 Quo Vadis, P-temporal attribution (type)","Type macro-F1","P-temporal-attribution","macro_f1","Nebula-style (reproduced)","ANFL",{"dataset":"D3"},1),
 ("A2","CADE-style drift selection + retrain","[15]","D1 EMBER2024 stream, 12 windows","Mean macro-F1","P-stream","mean_macro_f1","R1_CADE_retrain","ANFL-adaptive",{},1),
 ("A3","Tent test-time adaptation","[17]","D1 EMBER2024 stream, 12 windows","Mean macro-F1","P-stream","mean_macro_f1","R1_tent","ANFL-adaptive",{},1),
 ("A4","GNNExplainer","[36]","D2 WinMET, 60-graph heavy subset","Localisation P@5","D2-localisation","p_at_5","R2_GNNExplainer","ANFL",{"subset":"heavy_subset"},1),
 ("A4","GNNExplainer","[36]","D2 WinMET, 60-graph heavy subset","Deletion AUC (lower better)","D2-localisation","deletion_auc","R2_GNNExplainer","ANFL",{"subset":"heavy_subset"},0),
]
rows = []
for rid, name, ref, data, metric, exp, key, mk, ak, f, hb in comp:
    a = ser(exp, key, mk, **f); b = ser(exp, key, ak, **f)
    if not a: print("missing", mk, exp); continue
    st = paired(b, a)   # ANFL minus method
    extra = ""
    if exp == "P-stream":
        lab = ser(exp, "labels_used", mk); extra = f"labels/seed {np.mean(list(lab.values())):.0f}"
    rows.append(dict(row=rid, method=name, ref=ref, data_protocol=data, metric=metric, method_value=ms(a), anfl_value=ms(b),
                     diff_anfl_minus_method=st["diff"], ci_lo=st["ci"][0], ci_hi=st["ci"][1], p=st["p"], dz=st["dz"], n_seeds=st["n_seeds"],
                     note=extra, label="measured"))
# adaptation gain over each method's own frozen backbone (stream rows): ANFL-adaptive - ANFL-frozen vs method - frozen MLP
fz = ser("P-stream", "mean_macro_f1", "R1_frozen_MLP"); af = ser("P-stream", "mean_macro_f1", "ANFL-frozen"); aa = ser("P-stream", "mean_macro_f1", "ANFL-adaptive")
ga = {k: aa[k] - af[k] for k in aa if k in af}
for nm, mk in (("CADE-style drift selection + retrain", "R1_CADE_retrain"), ("Tent test-time adaptation", "R1_tent")):
    m = ser("P-stream", "mean_macro_f1", mk); gm = {k: m[k] - fz[k] for k in m if k in fz}
    st = paired(ga, gm)
    rows.append(dict(row="gain", method=nm, ref="", data_protocol="D1 stream; gain over own frozen backbone", metric="Adaptation gain in mean macro-F1",
                     method_value=ms(gm), anfl_value=ms(ga), diff_anfl_minus_method=st["diff"], ci_lo=st["ci"][0], ci_hi=st["ci"][1], p=st["p"], dz=st["dz"],
                     n_seeds=st["n_seeds"], note="frozen MLP " + ms(fz) + "; ANFL frozen " + ms(af), label="measured"))
t = pd.DataFrame(rows); t["p_holm"] = holm(t.p.to_numpy())
t.to_csv("tables/Table6_reproduced_stats.csv", index=False)
rep = [
 ("B1","Nebula","[4]","Speakeasy + two other sandbox datasets","TPR at low FPR","peak 12% improvement over prior models at low FPR (average outperformance)"),
 ("B2","MeMalDet","[6]","MemMal-D2024, temporal split, unseen obfuscated malware","Accuracy; F1","up to 98.82%; 98.72%"),
 ("B3","MsDroid","[33]",">81K Android apps; zero-day, evolution, obfuscation","F1 vs 5 baselines","5.37% to 49.52% F1 advantage"),
 ("B4","DEEPCAPA","[30]","API sequences from memory snapshots, 29 ATT&CK techniques","Precision; recall","95.80%; 93.76%"),
 ("B5","Malware2ATT&CK","[26]","two test sets, malware-to-technique mapping","Average F1","83.6%"),
 ("B6","IG drift explanation","[19]","EMBER features, Windows PE families","Share flagged as drift","approx. 30% of post-training samples; IG > SHAP, LIME"),
]
pd.DataFrame(rep, columns=["row","method","ref","data_protocol","metric","reported_value"]).assign(label="reported").to_csv("tables/Table6_reported.csv", index=False)
def fp(p): return "–" if np.isnan(p) else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")
L = ["**Table 6** Comparison with state-of-the-art cross-variant, correlation and explainable malware methods (reproduced vs \"reported in [n]\" rows kept apart)", "",
     "| | Method | Data and protocol | Metric | Method | ANFL | Δ (ANFL − method) [95% CI] | Holm *P* | *d*~z~ |", "|---|---|---|---|---|---|---|---|---|",
     "| | **(a) Reproduced here: same data, split and threshold rule; mean ± s.d. over 5 seeds (measured)** | | | | | | | |"]
prev = None
for r in rows:
    pass
for _, r in t[t.row != "gain"].iterrows():
    nm = f"{r.method} {r.ref}" if r.row != prev else "″"; prev = r.row
    nt = f" ({r.note})" if r.note else ""
    L.append(f"| {r.row} | {nm} | {r.data_protocol}{nt} | {r.metric} | {r.method_value} | {r.anfl_value} | {r.diff_anfl_minus_method:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {fp(r.p_holm)} | {r.dz:+.2f} |")
L.append("| | **(b) Reported in the cited paper (own data and protocol; not comparable with rows in (a); not re-run)** | | | | | | | |")
for r in rep:
    L.append(f"| {r[0]} | {r[1]} {r[2]} | {r[3]} | {r[4]} | {r[5]} (reported in {r[2]}) | – | – | – | – |")
open("tables/Table6.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
