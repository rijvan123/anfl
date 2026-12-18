"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S4 build: de-duplication, splits, variant clusters (+ sensitivity), obfuscation ground truth (+ agreement),
correlation and localization ground truth (coverage), protocol index files. Real data only; nothing simulated here.
Usage: python -I s4_build.py PARSED_ROOT OUT_DIR PKG_DIR [parts=ember,winmet,qv,cross]"""
import sys, os, json, gzip, glob, time, collections
PARSED, OUT, PKG = sys.argv[1:4]
PARTS = (sys.argv[4] if len(sys.argv) > 4 else "ember,winmet,qv,cross").split(",")
sys.path.insert(0, PKG)
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
from anfl import clusters as C, protocols as P

os.makedirs(OUT, exist_ok=True)
_cwf = os.environ.get("ANFL_CWF")
CWF = {}
if _cwf:
    _c = pd.read_csv(_cwf).dropna(subset=["v20.1_id"]); CWF = dict(zip(_c.old_id, _c["v20.1_id"]))
REPORT = json.load(open(os.path.join(OUT, "s4_build_summary.json"))) if os.path.exists(os.path.join(OUT, "s4_build_summary.json")) else {}
def save(name, obj):
    REPORT[name] = obj
    json.dump(REPORT, open(os.path.join(OUT, "s4_build_summary.json"), "w"), indent=1, default=str)
def kappa(a, b):
    a, b = np.asarray(a).astype(int), np.asarray(b).astype(int)
    return float(cohen_kappa_score(a, b)) if len(set(a)) > 1 and len(set(b)) > 1 else float("nan")

# ============================================================== D1 EMBER2024
def ember():
    D = os.path.join(PARSED, "D1")
    files = sorted(glob.glob(os.path.join(D, "meta_*.parquet")))
    metas = []
    for f in files:
        m = pd.read_parquet(f); m["row"] = np.arange(len(m)); metas.append(m)
    meta = pd.concat(metas, ignore_index=True)
    n0 = len(meta)
    # de-duplicate by SHA-256 across members: keep the earliest week (challenge copies of train/test files dropped)
    meta["is_ch"] = meta.member.str.contains("challenge")
    meta = meta.sort_values(["is_ch", "week_id"]).drop_duplicates("sha256", keep="first").sort_index()
    meta["split"] = P.ember_temporal(meta)
    meta["date"] = pd.to_datetime(meta.first_submission_date, unit="s")
    st = {"records_subsampled": n0, "after_sha256_dedup": len(meta), "dups_removed": n0 - len(meta),
          "by_split": meta.split.value_counts().to_dict(),
          "by_split_label": meta.groupby(["split", "label"]).size().pipe(lambda s: {f"{a}|{b}": int(v) for (a, b), v in s.items()}),
          "file_type": meta.file_type.value_counts().to_dict(),
          "families_nonempty_share_malicious": float((meta.loc[meta.label == 1, "family"] != "").mean()),
          "n_families": int(meta.loc[meta.label == 1, "family"].replace("", np.nan).nunique()),
          "weeks": int(meta.week_id.nunique())}
    # full-member counts (before sub-sampling), for the provenance log
    full = [json.load(open(x.replace("meta_", "stats_").replace(".parquet", ".json"))) for x in files]
    st["full_lines"] = int(sum(s["lines"] for s in full)); st["full_unique_sha256"] = int(sum(s["unique_sha256"] for s in full))
    st["full_duplicate_lines"] = int(sum(s["duplicate_lines"] for s in full))
    # capa coverage (V3) and technique mapping
    caps_n, ttp_act, ttp_inact, mbc_n, inact_ids = {}, {}, {}, {}, collections.Counter()
    imports = {}; remapped = collections.Counter()
    mal_fam = set(meta.loc[(meta.label == 1) & (meta.family != ""), "sha256"])
    for f in [x.replace("meta_", "extra_").replace(".parquet", ".jsonl.gz") for x in files]:
        for l in gzip.open(f, "rt"):
            r = json.loads(l); s = r["sha256"]
            act = set(r["ttps_active"]) | {CWF[t] for t in r["ttps_inactive"] if t in CWF}
            still = [t for t in r["ttps_inactive"] if t not in CWF]
            caps_n[s] = len(r["caps"]); ttp_act[s] = len(act); ttp_inact[s] = len(still)
            mbc_n[s] = len(r["mbc"]); inact_ids.update(still); remapped.update(t for t in r["ttps_inactive"] if t in CWF)
            if s in mal_fam:
                imports[s] = set(r["imports"])
    meta["n_caps"] = meta.sha256.map(caps_n).fillna(0).astype(int)
    meta["n_ttps_active"] = meta.sha256.map(ttp_act).fillna(0).astype(int)
    st["capa"] = {"share_with_caps": float((meta.n_caps > 0).mean()),
                  "share_with_caps_malicious": float((meta.loc[meta.label == 1, "n_caps"] > 0).mean()),
                  "share_with_caps_benign": float((meta.loc[meta.label == 0, "n_caps"] > 0).mean()),
                  "mean_caps_when_present": float(meta.loc[meta.n_caps > 0, "n_caps"].mean()),
                  "share_with_active_ttps": float((meta.n_ttps_active > 0).mean()),
                  "unmapped_inactive_ttp_ids": inact_ids.most_common(15),
                  "remapped_by_full_crosswalk": dict(remapped)}
    # ---- obfuscation ground truth: packer tag vs entropy rule (V2) ; agreement
    tag = (meta.packer != "").astype(int)
    ent = ((meta.rel_max_section_entropy > 7.2) | (meta.rel_file_entropy > 7.5)).astype(int)
    obf = {"packer_tag_share": float(tag.mean()), "entropy_rule_share": float(ent.mean()),
           "kappa_tag_vs_entropy": kappa(tag, ent),
           "agreement_tag_vs_entropy": float((tag == ent).mean()),
           "packer_tag_top": meta.loc[meta.packer != "", "packer"].str.split("|").explode().value_counts().head(15).to_dict(),
           "file_property_top": meta.loc[meta.file_property != "", "file_property"].str.split("|").explode().value_counts().head(15).to_dict()}
    meta["obf_tag"] = tag; meta["obf_entropy"] = ent
    st["obfuscation"] = obf
    # ---- variant clusters within families (malicious with family label), sensitivity
    mf = meta[(meta.label == 1) & (meta.family != "") & (meta.split != "challenge")].copy()
    items_by_key = {}
    for s, k in zip(mf.sha256, mf.import_sig):
        if k not in items_by_key:
            items_by_key[k] = imports.get(s, set())
    sens = []
    main = None
    for name, key, thr in [("import_J0.9", "import_sig", 0.9), ("import_J0.8", "import_sig", 0.8),
                           ("import_J1.0", "import_sig", 1.0), ("section_layout", "section_sig", 1.0)]:
        t0 = time.time()
        dfc, summ = C.build_variant_clusters(mf, "family", key, items_by_key if key == "import_sig" else None, thr=thr, date_col="date")
        summ.update({"definition": name, "seconds": round(time.time() - t0, 1)}); sens.append(summ)
        if name == "import_J0.9":
            main = dfc
        print("clusters", summ, flush=True)
    st["variant_clusters_sensitivity"] = sens
    meta = meta.merge(main[["sha256", "cluster", "vsplit"]], on="sha256", how="left")
    meta["vsplit"] = meta["vsplit"].fillna("none")
    st["leakage_temporal_sha256"] = P.leakage_check(meta, "sha256", "split")
    save("D1_EMBER2024", st)
    keep = ["sha256", "member", "row", "week_id", "date", "label", "file_type", "family", "family_confidence", "behavior",
            "file_property", "packer", "split", "cluster", "vsplit", "obf_tag", "obf_entropy", "n_caps", "n_ttps_active",
            "import_sig", "section_sig"] + [c for c in meta.columns if c.startswith("rel_")]
    meta[keep].to_parquet(os.path.join(OUT, "D1_index.parquet"), index=False)
    pd.DataFrame(sens).to_csv(os.path.join(OUT, "variant_cluster_sensitivity_D1.csv"), index=False)
    return meta

# ============================================================== D2 WinMET
def winmet(ember_meta=None):
    D = os.path.join(PARSED, "D2")
    recs = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(D, "winmet_v*_records.parquet")))], ignore_index=True)
    n0 = len(recs); recs = recs.drop_duplicates("sha256")
    st = {"reports": n0, "after_sha256_dedup": len(recs), "volumes": sorted(recs.volume.unique().tolist())}
    cons = json.load(open(os.path.join(PARSED, "..", "raw", "D2", "reports_consensus_label.json"))) if os.path.exists(os.path.join(PARSED, "..", "raw", "D2", "reports_consensus_label.json")) else {}
    recs["avclass_cons"] = recs.sha256.map(lambda s: (cons.get(s) or {}).get("avclass", "") if isinstance(cons.get(s), dict) else "")
    recs["cape_cons"] = recs.sha256.map(lambda s: (cons.get(s) or {}).get("cape", "") if isinstance(cons.get(s), dict) else "")
    recs["family"] = recs.avclass.fillna("").str.strip()
    recs.loc[recs.family.isin(["", "(n/a)", "n/a", "None"]), "family"] = ""
    lab = recs[recs.family != ""]
    capef = lab.cape_family.fillna("").str.split(";").str[0].str.lower()
    st["labels"] = {"with_avclass": int((recs.family != "").sum()), "families": int(lab.family.nunique()),
                    "top_families": lab.family.value_counts().head(20).to_dict(),
                    "avclass_vs_cape_agree_share": float((lab.family.str.lower() == capef).mean()),
                    "consensus_entries": int(sum(1 for k, v in cons.items() if isinstance(v, dict)))}
    recs["date"] = pd.to_datetime(recs.collect_date.replace("", np.nan), errors="coerce")
    an = pd.to_datetime(recs.first_seen.str.slice(0, 19), errors="coerce")
    bad_date = recs.date.notna() & an.notna() & (recs.date > an)
    st_bad_dates = int(bad_date.sum()); recs.loc[bad_date, "date"] = pd.NaT   # a collection date after the sandbox run is invalid
    st["dates"] = {"collect_date_share": float(recs.date.notna().mean()),
                   "collect_range": [str(recs.date.min()), str(recs.date.max())],
                   "analysis_range": [str(an.min()), str(an.max())], "invalid_collect_dates_dropped": st_bad_dates}
    recs["date_src"] = np.where(recs.date.notna(), "collection", "analysis")
    recs["date"] = recs.date.fillna(an)
    # P-temporal / D4 fallback: time split of WinMET only (60/20/20 by date)
    q = recs.date.rank(method="first") / len(recs)
    recs["split"] = np.where(q <= 0.6, "train", np.where(q <= 0.8, "val", "test"))
    # obfuscation ground truth: packer signatures, PEiD, entropy
    sig_obf, sig_anti, n_sig_known, n_sig, n_sig_ttp = {}, {}, 0, 0, 0
    sig_names = collections.Counter(); imports = {}; sig_tech = {}
    for f in sorted(glob.glob(os.path.join(D, "winmet_v*_extra.jsonl.gz"))):
        for l in gzip.open(f, "rt"):
            r = json.loads(l); s = r["sha256"]
            names = [x["name"] for x in r["signatures"]]
            sig_names.update(names)
            sig_obf[s] = int(any("packer" in str(n).lower() or "obfusc" in str(n).lower() for n in names))
            n_sig += len(names); n_sig_known += sum(x["known"] for x in r["signatures"]); n_sig_ttp += sum(bool(set(x["ttps_active"]) | {CWF[t] for t in x["ttps"] if t in CWF}) for x in r["signatures"])
            imports[s] = set(r["imports"])
            sig_tech[s] = {x["name"]: sorted(set(x["ttps_active"]) | {CWF[t] for t in x["ttps"] if t in CWF}) for x in r["signatures"]}
    recs["obf_sig"] = recs.sha256.map(sig_obf).fillna(0).astype(int)
    recs["obf_peid"] = (recs.peid.fillna("").str.len() > 2).astype(int)
    recs["obf_entropy"] = (recs.max_section_entropy > 7.2).astype(int)
    pe = recs.has_pe == 1
    st["obfuscation"] = {"share_sig": float(recs.obf_sig[pe].mean()), "share_peid": float(recs.obf_peid[pe].mean()),
                         "share_entropy": float(recs.obf_entropy[pe].mean()),
                         "kappa_sig_entropy": kappa(recs.obf_sig[pe], recs.obf_entropy[pe]),
                         "kappa_sig_peid": kappa(recs.obf_sig[pe], recs.obf_peid[pe]),
                         "kappa_peid_entropy": kappa(recs.obf_peid[pe], recs.obf_entropy[pe]),
                         "majority2of3_share": float(((recs.obf_sig + recs.obf_peid + recs.obf_entropy)[pe] >= 2).mean())}
    st["signatures"] = {"total": n_sig, "known_in_cape_community": n_sig_known / max(n_sig, 1),
                        "with_active_v20.1_ttp": n_sig_ttp / max(n_sig, 1), "distinct": len(sig_names),
                        "top": sig_names.most_common(15)}
    # G-b localization / correlation ground truth coverage from graphs
    nn_, gm, pr, has = [], [], 0, 0
    tcount = collections.Counter()
    for f in sorted(glob.glob(os.path.join(D, "winmet_v*_graphs.jsonl.gz"))):
        for l in gzip.open(f, "rt"):
            g = json.loads(l)
            nn_.append(len(g["nodes"])); gm.append(len(g["gt_marks"])); pr += g["gt_marks_pruned"]; has += bool(g["gt_marks"])
            tcount.update(n[0] for n in g["nodes"])
    st["graphs"] = {"n": len(nn_), "mean_nodes": float(np.mean(nn_)), "max_nodes": int(np.max(nn_)),
                    "share_with_Gb_marks": has / max(len(nn_), 1), "mean_Gb_marks": float(np.mean(gm)),
                    "Gb_marks_lost_to_pruning": int(pr), "node_type_totals": dict(tcount)}
    # variant clusters: imphash key with Jaccard merge on import items; section layout alternative
    recs["section_sig"] = recs.section_names.fillna("") + "#" + recs.section_vsize_log2.fillna("")
    mf = recs[(recs.family != "") & pe & (recs.imphash.fillna("") != "")].copy()
    items_by_key = {}
    for s, k in zip(mf.sha256, mf.imphash):
        items_by_key.setdefault(k, imports.get(s, set()))
    sens, main = [], None
    for name, key, thr in [("imphash_J0.9", "imphash", 0.9), ("imphash_J0.8", "imphash", 0.8),
                           ("imphash_J1.0", "imphash", 1.0), ("section_layout", "section_sig", 1.0)]:
        dfc, summ = C.build_variant_clusters(mf, "family", key, items_by_key if key == "imphash" else None, thr=thr, date_col="date")
        summ["definition"] = name; sens.append(summ)
        if name == "imphash_J0.9":
            main = dfc
        print("winmet clusters", summ, flush=True)
    st["variant_clusters_sensitivity"] = sens
    recs = recs.merge(main[["sha256", "cluster", "vsplit"]], on="sha256", how="left"); recs["vsplit"] = recs.vsplit.fillna("none")
    # G-a: same sample present in EMBER2024 (capa) and WinMET (signatures)
    if ember_meta is not None:
        allsha = set()
        for f in glob.glob(os.path.join(PARSED, "D1", "allsha_*.txt.gz")):
            allsha.update(gzip.open(f, "rt").read().split())
        ov = set(recs.sha256) & allsha
        st["Ga_overlap_with_EMBER2024_full"] = len(ov)
        st["Ga_overlap_in_EMBER_subsample"] = int(len(ov & set(ember_meta.sha256)))
        with open(os.path.join(OUT, "D2_D1_overlap_sha256.txt"), "w") as fo:
            fo.write("\n".join(sorted(ov)))
    # G-a ground truth on the D1 ∩ D2 overlap: capa technique (EMBER2024, file level) and CAPE signature mapped to the same
    # v20.1 technique in the same sample. EMBER2024 lists capa techniques per file, not per capability, so links are formed
    # between the capa technique set and signatures.
    ovp = os.path.join(PARSED, "D1_D2_overlap_capa.jsonl.gz")
    if os.path.exists(ovp):
        ga_rows = []
        for l in gzip.open(ovp, "rt"):
            r = json.loads(l); s_ = r["sha256"]
            if s_ not in sig_tech: continue
            capt = set(r["ttps_active"])
            links = [(t, sn) for sn, ts in sig_tech[s_].items() for t in ts if t in capt]
            ga_rows.append({"sha256": s_, "n_caps": len(r["caps"]), "n_capa_ttps": len(capt), "n_sigs": len(sig_tech[s_]),
                            "n_Ga_links": len(links), "Ga_links": json.dumps(links)})
        ga = pd.DataFrame(ga_rows)
        if len(ga):
            ga.to_parquet(os.path.join(OUT, "Ga_ground_truth_D1xD2.parquet"), index=False)
            st["Ga"] = {"overlap_samples_with_report": len(ga), "with_capa": int((ga.n_caps > 0).sum()),
                        "with_>=1_link": int((ga.n_Ga_links > 0).sum()), "links_total": int(ga.n_Ga_links.sum()),
                        "mean_links_when_present": float(ga.loc[ga.n_Ga_links > 0, "n_Ga_links"].mean()) if (ga.n_Ga_links > 0).any() else 0}
    st["leakage_temporal_sha256"] = P.leakage_check(recs, "sha256", "split")
    save("D2_WinMET", st)
    pd.DataFrame(sens).to_csv(os.path.join(OUT, "variant_cluster_sensitivity_D2.csv"), index=False)
    recs.drop(columns=["section_names", "section_vsize_log2"]).to_parquet(os.path.join(OUT, "D2_index.parquet"), index=False)
    return recs

# ============================================================== D3 Quo Vadis
def quovadis():
    D = os.path.join(PARSED, "D3")
    sm = pd.concat([pd.read_parquet(os.path.join(D, f"qv_static_meta_{s}.parquet")) for s in ("train", "test")], ignore_index=True)
    sm["static_row"] = sm.groupby("split").cumcount()
    sp = pd.read_parquet(os.path.join(D, "qv_speakeasy_records.parquet"))
    st = {"static_rows": len(sm), "static_unique_sha256": int(sm.sha256.nunique()), "speakeasy_reports": len(sp),
          "speakeasy_unique_sha256": int(sp.sha256.nunique())}
    sm = sm.drop_duplicates("sha256"); sp = sp.drop_duplicates("sha256")
    j = sm.merge(sp[["sha256", "split", "cls", "n_api_calls", "rel_empty_trace", "rel_emulation_error", "error_types"]],
                 on="sha256", how="outer", suffixes=("_static", "_spk"))
    j["split"] = j.split_static.fillna(j.split_spk); j["cls"] = j.cls_static.fillna(j.cls_spk)
    j["has_static"] = j.split_static.notna().astype(int); j["has_spk"] = j.split_spk.notna().astype(int)
    j["label"] = (j.cls != "benign").astype(int)
    st.update({"joined": len(j), "both_views": int((j.has_static & j.has_spk).sum()),
               "static_only": int((j.has_static & ~j.has_spk.astype(bool)).sum()),
               "speakeasy_only": int((~j.has_static.astype(bool) & j.has_spk.astype(bool)).sum()),
               "split_mismatch": int(((j.split_static.notna()) & (j.split_spk.notna()) & (j.split_static != j.split_spk)).sum()),
               "class_mismatch": int(((j.cls_static.notna()) & (j.cls_spk.notna()) & (j.cls_static != j.cls_spk)).sum()),
               "by_split_class": j.groupby(["split", "cls"]).size().pipe(lambda s: {f"{a}|{b}": int(v) for (a, b), v in s.items()}),
               "speakeasy_empty_trace_share": float(sp.rel_empty_trace.mean()),
               "speakeasy_error_share": float(sp.rel_emulation_error.mean()),
               "malware_prevalence_test": float(j.loc[j.split == "test", "label"].mean())})
    st["leakage_sha256"] = P.leakage_check(j, "sha256", "split")
    save("D3_QuoVadis", st)
    j.to_parquet(os.path.join(OUT, "D3_index.parquet"), index=False)
    return j

# ============================================================== cross-source
def cross():
    capec, spkc = collections.Counter(), collections.Counter()
    for f in sorted(glob.glob(os.path.join(PARSED, "D2", "winmet_v*_extra.jsonl.gz")))[:1]:
        for i, l in enumerate(gzip.open(f, "rt")):
            capec.update(json.loads(l)["api_counts"])
            if i > 3000: break
    p = os.path.join(PARSED, "D3", "qv_speakeasy_extra.jsonl.gz")
    for i, l in enumerate(gzip.open(p, "rt")):
        spkc.update(json.loads(l)["api_counts"])
        if i > 20000: break
    st = {"api_vocab": P.api_vocab_overlap(capec, spkc), "note": "samples: first 3,000 WinMET reports and 20,000 Speakeasy reports"}
    d1 = pd.read_parquet(os.path.join(OUT, "D1_index.parquet")) if os.path.exists(os.path.join(OUT, "D1_index.parquet")) else None
    d2 = pd.read_parquet(os.path.join(OUT, "D2_index.parquet")) if os.path.exists(os.path.join(OUT, "D2_index.parquet")) else None
    if d1 is not None and d2 is not None:
        f1 = set(d1.loc[d1.family != "", "family"].str.lower()); f2 = set(d2.loc[d2.family != "", "family"].str.lower())
        st["family_overlap_D1_D2"] = sorted(f1 & f2)[:60]; st["n_family_overlap_D1_D2"] = len(f1 & f2)
    save("cross_source", st)

if __name__ == "__main__":
    em = None
    if "ember" in PARTS: em = ember()
    elif os.path.exists(os.path.join(OUT, "D1_index.parquet")): em = pd.read_parquet(os.path.join(OUT, "D1_index.parquet"))
    if "winmet" in PARTS: winmet(em)
    if "qv" in PARTS: quovadis()
    if "cross" in PARTS: cross()
    print(json.dumps(REPORT, indent=1, default=str)[:6000])
