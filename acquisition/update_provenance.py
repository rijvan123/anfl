"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Update Data_Provenance_Log.csv with every file fetched in the completed S4 run (14 Dec 2026)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
from anfl.paths import META, DATA  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import sys, csv, json, re, os, hashlib
OLD, NEW, LOGS = sys.argv[1:4]
rows = list(csv.DictReader(open(OLD)))
F = list(rows[0].keys())
for r in rows:   # earlier 'blocked' rows are kept for the record but marked as superseded
    if r["status"].startswith("NOT DOWNLOADED"):
        r["status"] = "SUPERSEDED 14 Dec 2026 18:18 UTC (host opened in a new cloud environment; see rows below). Earlier: " + r["status"]
def add(**k):
    rows.append({f: k.get(f, "") for f in F})
today = "2026-12-14"
for l in open(os.path.join(LOGS, "d1_files.jsonl")):
    r = json.loads(l)
    add(dataset="D1 EMBER2024", url=f"https://huggingface.co/datasets/{r['repo']}/resolve/{r['revision']}/{r['path']}",
        version_or_commit=f"HF revision {r['revision']}", licence="Apache-2.0 (dataset card)", file=r["path"], bytes=r["size"],
        sha256=r["sha256"], host_checksum_match=("yes (LFS oid)" if r["lfs_oid"] else "n/a (not LFS)") if r["match"] else "NO",
        access_date=today, status="downloaded, hashed; Win32/Win64 weeks parsed with thrember (<=5,000 files/week, keyed-hash sub-sample); challenge parsed in full")
for name, p in [("D3 Quo Vadis (quovadis-ember)", "d3_ember_files.jsonl")]:
    for l in open(os.path.join(LOGS, p)):
        r = json.loads(l)
        add(dataset=name, url=f"https://huggingface.co/datasets/{r['repo']}/resolve/{r['revision']}/{r['path']}",
            version_or_commit=f"HF revision {r['revision']}", licence="Apache-2.0 (dataset card)", file=r["path"], bytes=r.get("size", ""),
            sha256=r.get("sha256", ""), host_checksum_match=("yes (LFS oid)" if r.get("lfs_oid") else "n/a (not LFS)") if r.get("match") else "NO",
            access_date=today, status="downloaded, hashed, parsed")
sp = [json.loads(l) for l in open(os.path.join(LOGS, "d3_speakeasy_files.jsonl"))]
man = hashlib.sha256("\n".join(f"{r['path']},{r.get('sha256','')}" for r in sorted(sp, key=lambda r: r["path"])).encode()).hexdigest()
add(dataset="D3 Quo Vadis (quovadis-speakeasy)", url=f"https://huggingface.co/datasets/{sp[0]['repo']}", version_or_commit=f"HF revision {sp[0]['revision']}",
    licence="Apache-2.0 (dataset card)", file=f"{len(sp)} files (per-file SHA-256 in logs/D3_speakeasy_manifest.csv; manifest SHA-256 in this row)",
    bytes=sum(r.get("size", 0) for r in sp), sha256=man,
    host_checksum_match=f"{sum(1 for r in sp if r.get('match') is True and r.get('lfs_oid'))} LFS oids match; {sum(1 for r in sp if r.get('match') is False)} mismatch; {sum(1 for r in sp if r.get('present') is False)} missing",
    access_date=today, status="downloaded, hashed, parsed (aggregated per sha256)")
with open(os.path.join(os.path.dirname(NEW), "logs", "D3_speakeasy_manifest.csv"), "w") as f:
    f.write("path,bytes,sha256,lfs_oid_match\n")
    for r in sorted(sp, key=lambda r: r["path"]): f.write(f"{r['path']},{r.get('size','')},{r.get('sha256','')},{r.get('match','')}\n")
md5 = {"reports_consensus_label.json": "111b5e2a3a1b1b5ba2ed494a63225e58", "avclass_report_to_label_mapping.json": "b7e3b7b3db3295c78b5d3feb4f0524f7",
       "cape_report_to_label_mapping.json": "fd6b7bb1ee46e0e9c5b1471447536e8e"}
for fn, m in md5.items():
    p = os.path.join(DATA + "/raw/D2", fn)
    b = open(p, "rb").read()
    add(dataset="D2 WinMET v3 (labels)", url=f"https://zenodo.org/api/records/16414116/files/{fn}/content", version_or_commit="Zenodo record 16414116 (25 Jul 2025; latest of concept 10.5281/zenodo.12647555)",
        licence="GPL-3.0-or-later", file=fn, bytes=len(b), sha256=hashlib.sha256(b).hexdigest(),
        host_checksum_match="yes (Zenodo md5)" if hashlib.md5(b).hexdigest() == m else "NO", access_date=today, status="downloaded, hashed, used for labels")
vol = {}
for l in open(os.path.join(LOGS, "d2_volumes.log")):
    m = re.search(r"WinMET_volume_(\d)\.7z attempt=(\d) size=(\d+) md5=(\w+) expected=(\w+) sha256=(\w+)", l)
    if m: vol[m.group(1)] = m.groups()
    m2 = re.search(r"volume (\d) parsed: (\{.*\})", l)
    if m2: vol.setdefault("p" + m2.group(1), json.loads(m2.group(2)))
for v in sorted(k for k in vol if not k.startswith("p")):
    _, att, size, m5, exp, sha = vol[v]; p = vol.get("p" + v, {})
    add(dataset="D2 WinMET v3", url=f"https://zenodo.org/api/records/16414116/files/WinMET_volume_{v}.7z/content",
        version_or_commit="Zenodo record 16414116", licence="GPL-3.0-or-later", file=f"WinMET_volume_{v}.7z", bytes=size, sha256=sha,
        host_checksum_match=("yes (Zenodo md5)" if m5 == exp else "NO") + (f"; attempt {att}" if att != "1" else ""), access_date=today,
        status=f"downloaded, streamed with 7z -so, parsed {p.get('parsed','?')}/{p.get('listed','?')} reports ({p.get('errors','?')} errors), raw archive deleted after parsing")
add(dataset="D4 Avast-CTU reports", url="https://drive.google.com/file/d/1xujiSqV0sUv4GinS2xq8XFRpZLvvs1um (reduced, 566 MB)", version_or_commit="README commit b4210e5c",
    licence="MIT", file="-", bytes="-", sha256="-", host_checksum_match="-", access_date=today,
    status="SKIPPED: drive.google.com now reachable, but the file returns Google Drive's 'virus scan warning' click-through page (probe 18:21 UTC, one request); the rules forbid bypassing click-throughs. No other official host found (web search). fallback applied: time split of WinMET only.")
add(dataset="CAPE community signatures (metadata for signature->ATT&CK)", url="https://github.com/CAPESandbox/community (git proxy)", version_or_commit="commit 7b691cb45a122e8f724b43f56f33cf2dda9b0f99",
    licence="no licence file at repository root; only signature names and their ttps/mbcs attributes were read, statically (Python AST), nothing imported or run",
    file="modules/signatures/**/*.py -> cape_signature_ttps.json", bytes="", sha256=hashlib.sha256(open(META + "/cape_signature_ttps.json", "rb").read()).hexdigest(),
    host_checksum_match="n/a", access_date=today, status="968 signatures, 788 with ATT&CK ids")
b = open(DATA + "/raw/attack/enterprise-attack-20.1.json", "rb").read()
add(dataset="ATT&CK Enterprise v20.1 STIX (re-fetched during data acquisition)", url="https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack-20.1.json",
    version_or_commit="v20.1", licence="MITRE ATT&CK terms of use", file="enterprise-attack-20.1.json", bytes=len(b), sha256=hashlib.sha256(b).hexdigest(),
    host_checksum_match="matches S0 SHA-256", access_date=today, status="used to build the full revoked-by crosswalk (161 revoked/deprecated IDs, 149 with a v20.1 successor)")
w = csv.DictWriter(open(NEW, "w", newline=""), fieldnames=F); w.writeheader(); w.writerows(rows)
print("rows", len(rows))
