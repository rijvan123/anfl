"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Evidence ledger for S4 acquisition (Eq. 15): one event per downloaded file (from the provenance log) and per parsed
output file, hash-chained; verified by replay and by a simulated tamper (P-tamper)."""
import sys, csv, os, glob, json
sys.path.insert(0, sys.argv[3])
from anfl.ledger import Ledger, sha256_file
from anfl.protocols import tamper_ledger
prov, outdir = sys.argv[1], sys.argv[2]
lp = os.path.join(outdir, "ledger_s4_acquisition.jsonl")
if os.path.exists(lp): os.remove(lp)
L = Ledger(lp)
for r in csv.DictReader(open(prov)):
    if r["sha256"] not in ("", "-"):
        L.append("input", {"dataset": r["dataset"], "file": r["file"], "sha256": r["sha256"], "host_match": r["host_checksum_match"]})
for f in sorted(glob.glob(os.path.join(outdir, "parsed", "**", "*"), recursive=True)) + sorted(glob.glob(os.path.join(outdir, "index", "*"))):
    if os.path.isfile(f):
        L.append("parsed_output", {"file": os.path.relpath(f, outdir), "sha256": sha256_file(f), "bytes": os.path.getsize(f)})
E = Ledger.load(lp); bad, pos = tamper_ledger(E, 1, 0)
res = {"events": len(E), "intact": Ledger.verify(E) == -1, "head": E[-1]["head"], "simulated_tamper_at": pos, "detected_at": Ledger.verify(bad)}
json.dump(res, open(os.path.join(outdir, "logs", "ledger_s4_acquisition_check.json"), "w"), indent=1); print(res)
