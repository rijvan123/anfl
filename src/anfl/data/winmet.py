"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

D2 WinMET v3 parser (CAPEv2 JSON traces, MALVADA-sanitised). One report -> compact record + evidence graph.

Field layout confirmed on WinMET v3 volume 1 (14 Dec 2026):
  target.file.{sha256,type,size,pe}; pe sub-fields are Python-repr strings (parsed with ast.literal_eval);
  behavior.processes[].{process_id,parent_id,process_name,first_seen,calls[]}; calls[].{api,category,id,...};
  behavior.summary.* (repr strings); behavior.enhanced[] events; signatures[].{name,severity,confidence,data[]},
  where data[] entries {'type':'call','pid','cid'} name the marked call (localization ground truth G-b);
  detections[].family (CAPE label); avclass_detection (AVClass label).
Nothing in a report is executed; reports contain no binaries."""
import ast
import re
import hashlib
from collections import Counter

import numpy as np

WIN = 64                 # calls per API window (evidence-graph schema)
MAX_WIN_PER_PROC = 48    # windows kept per process before graph pruning
MAX_NODES = 512
NET_CATS = {"network"}
FILEREG_CATS = {"filesystem", "registry"}
ANTI_KEYS = ("antivm", "antisandbox", "antidebug", "anti_vm", "anti_sandbox", "anti_debug", "antianalysis", "anti_analysis")


def lit(v, default=None):
    """Parse a MALVADA repr string; never evaluates code (literal_eval only)."""
    if not isinstance(v, str):
        return v if v is not None else default
    if v in ("None", ""):
        return default
    try:
        return ast.literal_eval(v)
    except Exception:
        return default


def h64(s):
    return int(hashlib.blake2b(str(s).encode(), digest_size=8).hexdigest(), 16) & ((1 << 63) - 1)


def static_view(f):
    """V1 (CAPE static) fields from target.file.pe; returns dict and the import set for variant clusters."""
    out = {"has_pe": 0}
    pe = f.get("pe")
    if not isinstance(pe, dict):
        return out, set()
    out["has_pe"] = 1
    imps = lit(pe.get("imports"), {}) or {}
    items = set()
    if isinstance(imps, dict):
        for k, v in imps.items():
            dll = (v.get("dll") if isinstance(v, dict) else k) or k
            for fn in (v.get("imports") if isinstance(v, dict) else []) or []:
                nm = fn.get("name") if isinstance(fn, dict) else fn
                if nm:
                    items.add(f"{str(dll).lower()}!{str(nm).lower()}")
    secs = lit(pe.get("sections"), []) or []
    ents, names, vs = [], [], []
    for s in secs if isinstance(secs, list) else []:
        if not isinstance(s, dict):
            continue
        names.append(str(s.get("name", "")))
        try:
            ents.append(float(s.get("entropy")))
        except (TypeError, ValueError):
            pass
        try:
            vs.append(int(str(s.get("virtual_size", "0")), 16))
        except ValueError:
            vs.append(0)
    ep = pe.get("entrypoint")
    out.update({
        "imphash": pe.get("imphash") or "",
        "n_imports": len(items), "n_import_dlls": len(imps) if isinstance(imps, dict) else 0,
        "n_sections": len(names), "section_names": "|".join(names),
        "section_vsize_log2": "|".join(str(int(np.log2(max(v, 1)))) for v in vs),
        "max_section_entropy": max(ents) if ents else np.nan,
        "share_high_entropy": float(np.mean([e > 7.2 for e in ents])) if ents else np.nan,
        "pe_timestamp": pe.get("timestamp") or "",
        "peid": str(lit(pe.get("peid_signatures"), "") or ""),
        "n_signers": len(lit(pe.get("digital_signers"), []) or []),
        "checksum_mismatch": int(pe.get("reported_checksum") not in (None, pe.get("actual_checksum"))),
        "has_overlay": int(bool(lit(pe.get("overlay"), None))),
        "n_resources": len(lit(pe.get("resources"), []) or []),
        "has_pdb": int(bool(lit(pe.get("pdbpath"), None))),
        "entrypoint": ep or "",
    })
    return out, items


def parse_report(d, sigmap, crosswalk, active):
    f = d["target"]["file"]
    sha = f["sha256"]
    st, imports = static_view(f)
    beh = d.get("behavior") or {}
    procs = beh.get("processes") or []
    cat_c, api_c = Counter(), Counter()
    first_seen = []
    ncalls = 0
    seq = []
    for p in procs:
        calls = p.get("calls") or []
        ncalls += len(calls)
        if p.get("first_seen"):
            first_seen.append(p["first_seen"])
        for c in calls:
            cat_c[c.get("category", "?")] += 1
            api_c[c.get("api", "?")] += 1
    # time-ordered first 512 API names over the two busiest processes (sequence view for V4)
    for p in sorted(procs, key=lambda p: -len(p.get("calls") or []))[:2]:
        seq.extend(c.get("api", "?") for c in (p.get("calls") or [])[:256])
    summ = {k: len(lit(v, []) or []) for k, v in (beh.get("summary") or {}).items()}
    enh = Counter((e.get("event"), e.get("object")) for e in (beh.get("enhanced") or []) if isinstance(e, dict))
    sigs = []
    for s in d.get("signatures") or []:
        nm = s.get("name")
        marks = [(int(x["pid"]), int(x["cid"])) for x in (s.get("data") or [])
                 if isinstance(x, dict) and x.get("type") == "call" and "pid" in x and "cid" in x]
        meta = sigmap.get(nm) or {}
        ttps = sorted({crosswalk.get(t.upper(), t.upper()) for t in meta.get("ttps", [])})
        sigs.append({"name": nm, "severity": s.get("severity"), "confidence": s.get("confidence"),
                     "ttps": ttps, "ttps_active": [t for t in ttps if t in active], "known": nm in sigmap,
                     "n_marks": len(marks), "marks": marks[:256]})
    anti = sum(any(k in str(s["name"]).lower() for k in ANTI_KEYS) for s in sigs)
    exits = []
    for p in procs:
        ec = p.get("exit_code")
        if ec is not None:
            exits.append(bool(ec))
    rec = {
        "sha256": sha, "file_type": str(f.get("type", ""))[:80], "size": int(f.get("size") or 0),
        "first_seen": min(first_seen) if first_seen else "",
        "collect_date": _collect_date(f),
        "avclass": d.get("avclass_detection") or "",
        "cape_family": ";".join(sorted({x.get("family", "") for x in d.get("detections") or [] if isinstance(x, dict)})),
        "n_processes": len(procs), "n_calls": ncalls, "n_signatures": len(sigs),
        "n_sig_marks": sum(s["n_marks"] for s in sigs),
        "rel_empty_trace": float(ncalls < 10), "rel_anti_analysis_sigs": float(anti),
        "rel_error_exit_share": float(np.mean(exits)) if exits else np.nan,
        "rel_static_missing": float(not st["has_pe"]),
        "has_procdump": int("procdump" in d), "has_dropped": int("dropped" in d),
        **st,
    }
    extra = {"sha256": sha, "cat_counts": dict(cat_c), "api_counts": dict(api_c), "api_seq": seq,
             "summary_counts": summ, "enhanced_counts": {f"{a}:{b}": n for (a, b), n in enh.items()},
             "signatures": sigs, "imports": sorted(imports)}
    graph = build_graph(sha, procs, sigs)
    return rec, extra, graph


_DATE = re.compile(r"(20\d\d-[01]\d-[0-3]\d)")


def _collect_date(f):
    """Collection date from the sanitised source path in target.file.virustotal (e.g. .../Malwarebazaar_malware/2023-05-25/...)."""
    m = _DATE.findall(str(f.get("virustotal", "")))
    return min(m) if m else ""


def build_graph(sha, procs, sigs):
    """Evidence graph per S2 schema (node types/relations as anfl.graph). Ground truth kept apart from inputs:
    gt_marks (G-b) are signature->window/process links from signature data; sig->technique edges are inputs."""
    nodes, edges = [], {r: [] for r in range(9)}

    def add(t, **a):
        nodes.append([t, a])
        return len(nodes) - 1
    pid2n, win_of = {}, {}
    procs_sorted = sorted(procs, key=lambda p: -len(p.get("calls") or []))
    for p in procs_sorted:
        pid = int(p.get("process_id") or -1)
        calls = p.get("calls") or []
        pn = add("process", name=str(p.get("process_name", ""))[:64], n_calls=len(calls))
        pid2n[pid] = pn
        for wi, w0 in enumerate(range(0, len(calls), WIN)):
            if wi >= MAX_WIN_PER_PROC:
                break
            w = calls[w0:w0 + WIN]
            cats = Counter(c.get("category", "?") for c in w)
            wn = add("api_window", pid=pid, w=wi, cats=dict(cats), seq16=[c.get("api", "?") for c in w[:16]])
            edges[0].append((pn, wn))
            for c in w:
                if "id" in c:
                    win_of[(pid, int(c["id"]))] = wn
            if NET_CATS & set(cats):
                en = add("network_event", count=sum(cats[k] for k in NET_CATS if k in cats))
                edges[1].append((wn, en))
            if FILEREG_CATS & set(cats):
                en = add("file_registry_event", count=sum(cats[k] for k in FILEREG_CATS if k in cats),
                         ops=[k for k in FILEREG_CATS if k in cats])
                edges[2].append((wn, en))
    for p in procs_sorted:
        par = pid2n.get(int(p.get("parent_id") or -1))
        if par is not None:
            edges[7].append((par, pid2n[int(p.get("process_id") or -1)]))
    tech = {}
    gt_marks = set()
    for s in sigs:
        sn = add("signature", name=s["name"], severity=s["severity"], confidence=s["confidence"])
        for t in s["ttps_active"]:
            if t not in tech:
                tech[t] = add("attack_technique", id=t)
            edges[6].append((sn, tech[t]))
        for pid, cid in s["marks"]:
            wn = win_of.get((pid, cid))
            if wn is not None:
                gt_marks.add((sn, wn))
            elif pid in pid2n:
                gt_marks.add((sn, pid2n[pid]))
    if len(nodes) > MAX_NODES:
        pri = {"signature": 0, "attack_technique": 0, "capability": 0, "process": 1,
               "network_event": 2, "file_registry_event": 2, "api_window": 3}
        keep = sorted(sorted(range(len(nodes)), key=lambda i: (pri[nodes[i][0]], i))[:MAX_NODES])
        rm = {o: i for i, o in enumerate(keep)}
        nodes = [nodes[o] for o in keep]
        edges = {r: [(rm[u], rm[v]) for u, v in es if u in rm and v in rm] for r, es in edges.items()}
        n_before = len(gt_marks)
        gt_marks = {(rm[u], rm[v]) for u, v in gt_marks if u in rm and v in rm}
        pruned = n_before - len(gt_marks)
    else:
        pruned = 0
    return {"sha256": sha, "nodes": nodes, "edges": {str(k): v for k, v in edges.items() if v},
            "gt_marks": sorted(gt_marks), "gt_marks_pruned": pruned}
