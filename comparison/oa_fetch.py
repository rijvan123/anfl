"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))  # shared helpers
import json, sys, urllib.request, urllib.parse, time
dois = {4:"10.1109/TIFS.2024.3409083",6:"10.1016/j.cose.2024.103864",9:"10.1016/j.cose.2022.102872",10:"10.1016/j.cose.2024.104177",
11:"10.1016/j.inffus.2026.104975",12:"10.1007/s13042-026-03224-z",13:"10.1016/j.jisa.2025.104354",14:"10.1109/SP46214.2022.9833659",
16:"10.48550/arXiv.2505.18734",18:"10.1109/TIFS.2026.3714132",19:"10.1186/s42400-026-00691-3",20:"10.1016/j.cose.2024.103706",
21:"10.1016/j.knosys.2026.116534",22:"10.1016/j.inffus.2026.104897",23:"10.1007/s00607-025-01543-7",24:"10.1007/s13042-024-02492-x",
26:"10.1016/j.cose.2024.103772",29:"10.1016/j.cose.2024.103788",30:"10.1109/ACSAC63791.2024.00072",32:"10.1016/j.cose.2023.103409",
33:"10.1109/TDSC.2022.3168285",40:"10.1007/s13042-026-03371-3",8:"10.1016/j.cose.2020.102166"}
out = {}
for n, d in dois.items():
    rec = {"ref": n, "doi": d}
    try:
        u = "https://api.openalex.org/works/doi:" + d
        j = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "research-client"}), timeout=30))
        inv = j.get("abstract_inverted_index") or {}
        pos = sorted((p, w) for w, ps in inv.items() for p in ps)
        rec.update(title=j.get("title"), year=j.get("publication_year"), venue=((j.get("primary_location") or {}).get("source") or {}).get("display_name"), abstract=" ".join(w for _, w in pos))
    except Exception as e:
        rec["openalex_error"] = str(e)
    if not rec.get("abstract"):
        try:
            u = "https://api.crossref.org/works/" + urllib.parse.quote(d)
            j = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "research-client"}), timeout=30))["message"]
            rec.update(title=rec.get("title") or (j.get("title") or [None])[0], cr_abstract=j.get("abstract"))
        except Exception as e:
            rec["crossref_error"] = str(e)
    out[n] = rec; print(n, rec.get("title"), len(rec.get("abstract") or rec.get("cr_abstract") or ""), flush=True); time.sleep(0.3)
json.dump(out, open("verify/abstracts.json", "w"), indent=1)
