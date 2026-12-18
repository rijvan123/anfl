"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Re-map signature -> ATT&CK technique edges in WinMET evidence graphs with the full v20.1 crosswalk (official STIX
revoked-by relations), adding technique nodes that the S0 crosswalk missed. Writes final graphs and a coverage log.
Usage: python -I finalize_graphs.py IN_DIR OUT_DIR SIGMAP CROSSWALK_FULL ACTIVE_CSV"""
import sys, os, json, gzip, glob, csv
IN, OUT, SIG, CWF, ACT = sys.argv[1:6]
sig = json.load(open(SIG))
cw = {r["old_id"]: r["v20.1_id"] for r in csv.DictReader(open(CWF)) if r["v20.1_id"]}
act = {r["technique_id"] for r in csv.DictReader(open(ACT))}
os.makedirs(OUT, exist_ok=True)
stats = {"graphs": 0, "tech_edges_before": 0, "tech_edges_after": 0, "tech_nodes_added": 0, "deprecated_no_successor": {}}
for f in sorted(glob.glob(os.path.join(IN, "winmet_v*_graphs.jsonl.gz"))):
    fo = gzip.open(os.path.join(OUT, os.path.basename(f)), "wt", compresslevel=6)
    for l in gzip.open(f, "rt"):
        g = json.loads(l); stats["graphs"] += 1
        nodes = g["nodes"]; e6 = [tuple(x) for x in g["edges"].get("6", [])]
        stats["tech_edges_before"] += len(e6)
        tech = {a["id"]: i for i, (t, a) in enumerate(nodes) if t == "attack_technique"}
        have = set(e6)
        for i, (t, a) in enumerate(nodes):
            if t != "signature":
                continue
            for raw in (sig.get(a.get("name")) or {}).get("ttps", []):
                tid = cw.get(raw.upper(), raw.upper())
                if tid not in act:
                    stats["deprecated_no_successor"][raw] = stats["deprecated_no_successor"].get(raw, 0) + 1
                    continue
                if tid not in tech:
                    if len(nodes) >= 512:
                        continue
                    nodes.append(["attack_technique", {"id": tid}]); tech[tid] = len(nodes) - 1; stats["tech_nodes_added"] += 1
                if (i, tech[tid]) not in have:
                    e6.append((i, tech[tid])); have.add((i, tech[tid]))
        g["edges"]["6"] = [list(x) for x in e6]
        stats["tech_edges_after"] += len(e6)
        fo.write(json.dumps(g) + "\n")
    fo.close()
json.dump(stats, open(os.path.join(OUT, "graph_crosswalk_log.json"), "w"), indent=1)
print(json.dumps(stats)[:800])
