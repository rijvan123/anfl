"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Behavioural evidence graph builder (evidence-graph schema) and correlation ground truth from CAPEv2-format reports.
Parser follows the public CAPEv2 report layout (target.file, behavior.processes[].calls[], signatures[],
CAPE/capa sections); exact field names are confirmed on WinMET/Avast-CTU data when they can be downloaded."""
import json, os
import numpy as np

NODE_TYPES = ["capability", "process", "api_window", "network_event", "file_registry_event", "signature", "attack_technique"]
RELS = [("process", "executes", "api_window"), ("api_window", "produces", "network_event"),
        ("api_window", "produces", "file_registry_event"), ("signature", "marks", "process"),
        ("signature", "marks", "api_window"), ("capability", "maps_to", "attack_technique"),
        ("signature", "maps_to", "attack_technique"), ("process", "spawns", "process"),
        ("capability", "candidate_cross_view", "api_window")]
MAX_NODES, WIN = 512, 64

def load_crosswalk(path):
    import csv
    with open(path) as f:
        return {r["old_id"]: r["v20.1_id"] for r in csv.DictReader(f)}

def map_ttp(t, cw):
    t = str(t).strip().upper()
    return cw.get(t, t)

def build_graph(report, capa_matches=None, crosswalk=None, active_ids=None):
    """Returns dict(nodes=[(type, attrs)], edges={rel_index: [(u, w)]}, gt_links=set, marks=set)."""
    cw = crosswalk or {}; nodes, edges = [], {i: [] for i in range(len(RELS))}
    def add(t, **a):
        nodes.append((t, a)); return len(nodes) - 1
    tech = {}
    def tnode(tid):
        tid = map_ttp(tid, cw)
        if active_ids is not None and tid not in active_ids: return None
        if tid not in tech: tech[tid] = add("attack_technique", id=tid)
        return tech[tid]
    procs = (report.get("behavior") or {}).get("processes") or []
    procs = sorted(procs, key=lambda p: -len(p.get("calls") or []))
    pid2node, win_index = {}, {}
    for p in procs:
        pn = add("process", name=p.get("process_name"), n_calls=len(p.get("calls") or []))
        pid2node[p.get("process_id")] = pn
        calls = p.get("calls") or []
        for w0 in range(0, len(calls), WIN):
            wn = add("api_window", apis=[c.get("api") for c in calls[w0:w0 + WIN]][:16],
                     cats=[c.get("category") for c in calls[w0:w0 + WIN]])
            edges[0].append((pn, wn))
            for c in calls[w0:w0 + WIN]:
                win_index[(p.get("process_id"), c.get("id", None))] = wn
    for p in procs:
        par = pid2node.get(p.get("parent_id"))
        if par is not None: edges[7].append((par, pid2node[p.get("process_id")]))
    cap_nodes = {}
    for m in capa_matches or []:
        cn = add("capability", rule=m.get("rule"), namespace=m.get("namespace"))
        cap_nodes[cn] = set()
        for t in m.get("attack", []) or []:
            tn = tnode(t)
            if tn is not None: edges[5].append((cn, tn)); cap_nodes[cn].add(nodes[tn][1]["id"])
    gt, marks = set(), set()
    for s in report.get("signatures") or []:
        sn = add("signature", name=s.get("name"), severity=s.get("severity"))
        stech = set()
        for t in s.get("ttp", []) or s.get("ttps", []) or []:
            tid = t if isinstance(t, str) else (t.get("ttp") or t.get("id"))
            tn = tnode(tid)
            if tn is not None: edges[6].append((sn, tn)); stech.add(nodes[tn][1]["id"])
        for d in s.get("data", []) or []:
            if isinstance(d, dict) and "pid" in d and d["pid"] in pid2node:
                marks.add((sn, pid2node[d["pid"]])); edges[3].append((sn, pid2node[d["pid"]]))
        for cn, ct in cap_nodes.items():                      # G-a: same technique, same sample
            if ct & stech: gt.add((cn, sn))
    wins = [i for i, (t, _) in enumerate(nodes) if t == "api_window"][:16]
    for cn in cap_nodes:
        for wn in wins: edges[8].append((cn, wn))           # candidates only; scored by Eq. (11)
    if len(nodes) > MAX_NODES:
        keep = _prune(nodes); remap = {o: i for i, o in enumerate(keep)}
        nodes = [nodes[o] for o in keep]
        edges = {r: [(remap[u], remap[w]) for u, w in es if u in remap and w in remap] for r, es in edges.items()}
        gt = {(remap[u], remap[w]) for u, w in gt if u in remap and w in remap}
        marks = {(remap[u], remap[w]) for u, w in marks if u in remap and w in remap}
    return {"nodes": nodes, "edges": edges, "gt_links": gt, "marks": marks}

def _prune(nodes):
    pri = {"capability": 0, "signature": 0, "attack_technique": 0, "process": 1, "network_event": 2,
           "file_registry_event": 2, "api_window": 3}
    order = sorted(range(len(nodes)), key=lambda i: (pri[nodes[i][0]], i))
    return sorted(order[:MAX_NODES])

def iter_cape_reports(stream_json_lines):
    """Incremental reader for one-report-per-line JSON streams (used with 7z -so / py7zr streaming)."""
    for line in stream_json_lines:
        line = line.strip()
        if line: yield json.loads(line)
