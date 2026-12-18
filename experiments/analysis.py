"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S5 analysis: statistics (paired two-tailed t-tests over seeds with Holm correction, Cohen's d_z, percentile bootstrap
95% CIs), Tables 2-5 and ESM tables. Every value is read from results/*.jsonl written by the experiment scripts."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
from anfl.paths import WORK, INDEX  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import os, json, glob, numpy as np, pandas as pd
from scipy import stats
R = WORK + "/results"; TD = WORK + "/tables"; os.makedirs(TD, exist_ok=True)

def load():
    rows = []
    for f in glob.glob(os.path.join(R, "*.jsonl")):
        for l in open(f):
            r = json.loads(l); r["_file"] = os.path.basename(f); rows.append(r)
    return pd.DataFrame(rows)

def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2: return (np.nan, np.nan)
    rng = np.random.default_rng(seed); b = rng.choice(x, (n, len(x))).mean(1); return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))

def paired(a, b):
    """a, b: dicts seed->value. Two-tailed paired t-test over common seeds; d_z; bootstrap CI of mean difference."""
    s = sorted(set(a) & set(b)); x = np.array([a[k] for k in s]); y = np.array([b[k] for k in s]); d = x - y
    if len(s) < 3 or np.allclose(d, d[0]):
        return dict(n_seeds=len(s), diff=float(d.mean()) if len(d) else np.nan, p=np.nan, t=np.nan, dz=np.nan, ci=(np.nan, np.nan))
    t, p = stats.ttest_rel(x, y)
    return dict(n_seeds=len(s), diff=float(d.mean()), p=float(p), t=float(t), dz=float(d.mean() / d.std(ddof=1)), ci=boot_ci(d))

def holm(ps):
    ps = np.asarray(ps, float); out = np.full(len(ps), np.nan); ok = ~np.isnan(ps); idx = np.where(ok)[0]
    order = idx[np.argsort(ps[idx])]; m = len(order); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (m - r) * ps[i])); out[i] = run
    return out

def fmt(v, d=3):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"

def fmt_p(p):
    if p is None or np.isnan(p): return "–"
    return f"{p:.2e}" if p < 1e-3 else f"{p:.3f}"

def series(df, exp, metric, **filt):
    q = df[df.exp == exp]
    for k, v in filt.items():
        if k not in q: return {}
        q = q[q[k] == v]
    return {m: dict(zip(g.seed, g[metric])) for m, g in q.groupby("method") if metric in g and g[metric].notna().any()}

def summarise(d):
    v = np.array(list(d.values()), float); return float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if len(v) > 1 else np.nan, boot_ci(v)

MAIN = [  # (label, dataset, exp, metric, filters, higher_is_better, ANFL method, baseline prefixes)
    ("Detection AUROC, P-temporal", "D1", "P-temporal", "auroc", dict(dataset="D1"), True, "ANFL", ("R0",)),
    ("Detection macro-F1, P-temporal", "D1", "P-temporal", "macro_f1", dict(dataset="D1"), True, "ANFL", ("R0",)),
    ("TPR at 1% FPR, P-temporal", "D1", "P-temporal", "tpr_at_1pct", dict(dataset="D1"), True, "ANFL", ("R0",)),
    ("Precision at 1% base rate", "D1", "P-temporal", "prec_base_0.01", dict(dataset="D1"), True, "ANFL", ("R0",)),
    ("Challenge-set recall (val FPR 1%)", "D1", "P-challenge", "recall_at_val_fpr1", dict(dataset="D1"), True, "ANFL", ("R0",)),
    ("Family macro-F1, later period", "D1", "P-temporal-attribution", "macro_f1", dict(dataset="D1"), True, "ANFL", ("R0",)),
    ("Macro-F1, unseen variant clusters", "D1", "P-variant", "f1_unseen", dict(dataset="D1"), True, "ANFL", ("R0",)),
    ("Generalisation gap (Eq. 16)", "D1", "P-variant", "gap", dict(dataset="D1"), False, "ANFL", ("R0",)),
    ("Stream mean macro-F1 (12 weeks)", "D1", "P-stream", "mean_macro_f1", dict(dataset="D1"), True, "ANFL-adaptive", ("R1", "ANFL-frozen")),
    ("Detection AUROC, P-temporal", "D3", "P-temporal", "auroc", dict(dataset="D3"), True, "ANFL", ("R0",)),
    ("Detection macro-F1, P-temporal", "D3", "P-temporal", "macro_f1", dict(dataset="D3"), True, "ANFL", ("R0",)),
    ("Precision at 1% base rate", "D3", "P-temporal", "prec_base_0.01", dict(dataset="D3"), True, "ANFL", ("R0",)),
    ("Type macro-F1, later period", "D3", "P-temporal-attribution", "macro_f1", dict(dataset="D3"), True, "ANFL", ("R0",)),
    ("Family macro-F1, later period", "D2", "D2-attribution", "macro_f1", dict(dataset="D2"), True, "ANFL", ("R0",)),
    ("Link AUROC (G-b), per graph", "D2", "D2-correlation", "link_auroc_pergraph_mean", dict(dataset="D2"), True, "ANFL", ("R_",)),
    ("Chain precision@5", "D2", "D2-chains", "chain_prec_at_5", dict(dataset="D2"), True, "ANFL", ("R_",)),
    ("Variant linking ARI", "D2", "D2-variant-linking", "ari", dict(dataset="D2"), True, "ANFL-chain-linking", ("R_",)),
    ("Variant linking mAP", "D2", "D2-variant-linking", "map", dict(dataset="D2"), True, "ANFL-chain-linking", ("R_",)),
    ("Variant linking ARI, graph embedding (secondary)", "D2", "D2-variant-linking", "ari", dict(dataset="D2"), True, "ANFL-graph-embedding", ("R_",)),
    ("Localisation P@5, obfuscated (entropy)", "D2", "D2-localisation", "p_at_5", dict(dataset="D2", subset="obf_entropy"), True, "ANFL", ("R2_attention", "R_")),
    ("Localisation P@5, heavy subset", "D2", "D2-localisation", "p_at_5", dict(dataset="D2", subset="heavy_subset"), True, "ANFL", ("R2_", "R_")),
    ("Deletion AUC (lower is better)", "D2", "D2-localisation", "deletion_auc", dict(dataset="D2", subset="heavy_subset"), False, "ANFL", ("R2_", "R_")),
    ("Insertion AUC", "D2", "D2-localisation", "insertion_auc", dict(dataset="D2", subset="heavy_subset"), True, "ANFL", ("R2_", "R_")),
    ("Family macro-F1, per-family chronological", "D5", "D5-attribution", "macro_f1", dict(dataset="D5", split="per-family-chronological"), True, "ANFL", ("R0",)),
]

def table3(df):
    out = []
    for lab, ds, exp, met, filt, hib, anfl, pref in MAIN:
        s = series(df, exp, met, **filt)
        if anfl not in s: continue
        bases = {m: v for m, v in s.items() if m.startswith(pref)}
        if not bases: continue
        best = max(bases, key=lambda m: (1 if hib else -1) * summarise(bases[m])[0])
        ma, sa, ca = summarise(s[anfl]); mb, sb, cb = summarise(bases[best]); pt = paired(s[anfl], bases[best])
        out.append(dict(dataset=ds, metric=lab, anfl_method=anfl, anfl_mean=ma, anfl_sd=sa, anfl_ci_lo=ca[0], anfl_ci_hi=ca[1], best_baseline=best,
                        base_mean=mb, base_sd=sb, base_ci_lo=cb[0], base_ci_hi=cb[1], diff=pt["diff"], diff_ci_lo=pt["ci"][0], diff_ci_hi=pt["ci"][1],
                        t=pt["t"], p=pt["p"], dz=pt["dz"], n_seeds=pt["n_seeds"], higher_is_better=hib))
    t = pd.DataFrame(out); t["p_holm"] = holm(t.p.to_numpy()) if len(t) else []
    return t

def ablation(df):
    spec = [("N1", "variant contrast", "D1", "P-variant", "f1_unseen", {}, "ANFL", "ANFL-no-variant-contrast"),
            ("N1", "variant contrast", "D1", "P-temporal-attribution", "macro_f1", {"dataset": "D1"}, "ANFL", "ANFL-no-variant-contrast"),
            ("N1", "adaptive memory", "D1", "P-stream", "mean_macro_f1", {}, "ANFL-adaptive", "ANFL-frozen"),
            ("N1", "rollback (simulated poison w=0.7)", "D1", "P-poison", "final_clean_macro_f1", {"poison_weight": 0.7}, "ANFL-adaptive", "ANFL-adaptive-no-rollback"),
            ("N1", "rollback (simulated poison w=0.9)", "D1", "P-poison", "final_clean_macro_f1", {"poison_weight": 0.9}, "ANFL-adaptive", "ANFL-adaptive-no-rollback"),
            ("N2", "cross-view edges", "D2", "D2-correlation", "link_auroc_pergraph_mean", {}, "ANFL", "ANFL-no-cross-view-edges"),
            ("N2", "cross-view edges", "D2", "D2-chains", "chain_prec_at_5", {}, "ANFL", "ANFL-no-cross-view-edges"),
            ("N2", "corroboration training", "D2", "D2-correlation", "link_auroc_pergraph_mean", {}, "ANFL", "ANFL-no-corroboration-training"),
            ("N2", "chain ranking", "D2", "D2-chains", "chain_prec_at_5", {}, "ANFL", "ANFL-no-chain-ranking"),
            ("N3", "reliability weighting (D1 detection AUROC)", "D1", "P-temporal", "auroc", {"dataset": "D1"}, "ANFL", "ANFL-no-reliability"),
            ("N3", "reliability weighting (localisation P@5, obfuscated)", "D2", "D2-localisation", "p_at_5", {"subset": "obf_entropy"}, "ANFL", "ANFL-no-reliability-weighting"),
            ("N3", "reliability weighting (D3 AUROC, 50% API view lost, simulated)", "D3", "P-missing", "auroc", {"dataset": "D3", "rate": 0.5}, "ANFL", "ANFL-no-reliability"),
            ("N3", "conformal set vs fixed top-10 (any-region coverage, under drift)", "D2", None, None, {}, None, None),
            ("N3", "ledger (tamper detection, simulated)", "ledger", "P-tamper", "detection_rate", {"tamper": "edit-payload-1"}, "ANFL-ledger", None)]
    out = []
    for nov, comp, ds, exp, met, filt, full, abl in spec:
        if exp is None:
            if "alpha" not in df: continue
            c = df[(df.exp == "D2-conformal") & (df.method == "ANFL-conformal") & (df.alpha == 0.1) & (df.setting == "under-drift") & (df.criterion == "any-region") & (df.subset == "all")]
            f = df[(df.exp == "D2-conformal") & (df.method == "ANFL-no-conformal-top10") & (df.setting == "under-drift")]
            if len(c) and len(f):
                a = dict(zip(c.seed, c.coverage)); b = dict(zip(f.seed, f.coverage_any_region)); pt = paired(a, b)
                out.append(dict(novelty=nov, component=comp, dataset=ds, metric="coverage (target 0.90)", full=summarise(a)[0], full_sd=summarise(a)[1], ablated=summarise(b)[0], ablated_sd=summarise(b)[1], diff=pt["diff"], p=pt["p"], dz=pt["dz"]))
            continue
        q = df[(df.exp == exp)]
        if any(k not in q for k in filt) or met not in q: continue
        for k, v in filt.items(): q = q[q[k] == v]
        s = {m: dict(zip(g.seed, g[met])) for m, g in q.groupby("method") if met in g}
        if full not in s: continue
        if abl is None:
            a = s[full]; out.append(dict(novelty=nov, component=comp, dataset=ds, metric=met, full=summarise(a)[0], full_sd=summarise(a)[1], ablated=0.0, ablated_sd=0.0, diff=summarise(a)[0], p=np.nan, dz=np.nan, note="without the ledger no tampering is detectable by construction"))
            continue
        if abl not in s: continue
        pt = paired(s[full], s[abl])
        out.append(dict(novelty=nov, component=comp, dataset=ds, metric=met, full=summarise(s[full])[0], full_sd=summarise(s[full])[1], ablated=summarise(s[abl])[0], ablated_sd=summarise(s[abl])[1], diff=pt["diff"], p=pt["p"], dz=pt["dz"]))
    t = pd.DataFrame(out); t["p_holm"] = holm(t.p.to_numpy()) if len(t) else []
    return t

def sensitivity(df):
    q = df[df.exp.isin(["sens-loss-weights", "sens-adaptation", "sens-graph-depth", "sens-calibration"])].copy()
    if not len(q): return pd.DataFrame()
    mets = {"sens-loss-weights": ["auroc", "macro_f1", "attribution_macro_f1"], "sens-adaptation": ["clean_mean_macro_f1", "poisoned_final_clean_macro_f1", "clean_alarms", "poisoned_rollbacks"],
            "sens-graph-depth": ["link_auroc_pergraph_mean", "chain_prec_at_5", "attribution_macro_f1"], "sens-calibration": ["coverage_mean"]}
    out = []
    for (e, m), g in q.groupby(["exp", "method"]):
        r = {"exp": e, "setting": m.split("|", 1)[1], "n_seeds": g.seed.nunique()}
        for k in mets[e]:
            r[k] = f"{g[k].mean():.3f} ± {g[k].std(ddof=1):.3f}" if g[k].notna().sum() > 1 else fmt(g[k].mean())
        out.append(r)
    return pd.DataFrame(out)

def table2():
    import pandas as pd
    m1 = pd.read_parquet(WORK + "/cache/D1_meta.parquet"); m3 = pd.read_parquet(WORK + "/cache/D3_meta.parquet")
    m2 = pd.read_parquet(INDEX + "/D2_index.parquet")
    d5 = [json.loads(l) for l in open(os.path.join(R, "d5.jsonl"))]; d5i = [r for r in d5 if r["exp"] == "info"][0]
    rows = [dict(id="D1", dataset="EMBER2024 (thrember v3 features)", licence="see S4 provenance log", views="V1 static structure; V2 byte/string statistics; V3 capa capabilities",
                 used_in_S5=f"{len(m1):,} files (keyed-hash 20% of the S4 Win32/Win64 sample plus all challenge files)", splits=" / ".join(f"{k} {v:,}" for k, v in m1.split.value_counts().items()),
                 role="detection, family attribution, variant generalisation, adaptation stream"),
            dict(id="D2", dataset="WinMET v3 (CAPEv2 reports)", licence="GPL-3.0-or-later", views="V4 dynamic (API windows, events, signatures) as evidence graphs",
                 used_in_S5=f"{len(m2):,} reports", splits=" / ".join(f"{k} {v:,}" for k, v in m2.split.value_counts().items()), role="attribution, correlation, variant linking, localisation (never detection)"),
            dict(id="D3", dataset="Quo Vadis (EMBER v2 features + Speakeasy traces)", licence="see S4 provenance log", views="V1/V2 static; V4 emulated API calls",
                 used_in_S5=f"{len(m3):,} files (keyed-hash 30% of files with both views)", splits=" / ".join(f"{k} {v:,}" for k, v in m3.split.value_counts().items()), role="detection, type attribution, cross-source"),
            dict(id="D4", dataset="Avast-CTU", licence="MIT", views="–", used_in_S5="not used (host click-through; WinMET time split used instead)", splits="–", role="–"),
            dict(id="D5", dataset="MemMal-D2024", licence="Apache-2.0", views="V5 memory (Volatility features)", used_in_S5=f"{d5i['rows_after_dedup']:,} rows after de-duplication; malware rows only for attribution",
                 splits="per-family chronological 60/20/20; global year split <=2018 vs 2019-2021", role="memory-view attribution benchmark (never detection, never joined by sample)")]
    return pd.DataFrame(rows)

def to_md(t, path, cap):
    with open(path, "w") as f:
        f.write(cap + "\n\n" + t.to_markdown(index=False) + "\n")

if __name__ == "__main__":
    df = load(); df.to_csv(os.path.join(TD, "ESM_all_results_long.csv"), index=False)
    t3 = table3(df); t3.to_csv(os.path.join(TD, "Table3_main_results.csv"), index=False)
    t4 = ablation(df); t4.to_csv(os.path.join(TD, "Table4_ablation.csv"), index=False)
    t5 = sensitivity(df); t5.to_csv(os.path.join(TD, "Table5_sensitivity.csv"), index=False)
    t2 = table2(); t2.to_csv(os.path.join(TD, "Table2_datasets.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(t3[["dataset", "metric", "anfl_mean", "anfl_sd", "best_baseline", "base_mean", "diff", "p", "p_holm", "dz", "n_seeds"]].round(4).to_string())
    print(t4.round(4).to_string()); print(t5.to_string())

def esm_summary(df):
    keys = ["exp", "dataset", "method", "label", "definition", "pi", "rate", "split", "subset", "setting", "criterion", "alpha", "poison_weight", "tamper", "source", "target"]
    keys = [k for k in keys if k in df]
    skip = {"seed", "t", "n", "n_graphs", "families", "classes", "trials"}
    num = [c for c in df.columns if c not in keys and c not in skip and pd.api.types.is_numeric_dtype(df[c])]
    d = df.copy()
    for k in keys: d[k] = d[k].astype(str).replace("nan", "")
    g = d.groupby(keys, dropna=False)
    out = g[num].agg(["mean", "std"]); out.columns = [f"{a}_{b}" for a, b in out.columns]
    out = out.dropna(axis=1, how="all"); out.insert(0, "n_seeds", g.seed.nunique())
    return out.reset_index()

if __name__ == "__main__":
    esm_summary(load()).to_csv(os.path.join(TD, "ESM_summary_mean_sd_by_protocol.csv"), index=False)
