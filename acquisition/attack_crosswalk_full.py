"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Full v20.1 crosswalk for revoked/deprecated technique IDs from the official STIX bundle (revoked-by relations)."""
import json, sys, csv
b = json.load(open(sys.argv[1]))['objects']
aps = {o['id']: o for o in b if o.get('type') == 'attack-pattern'}
ext = lambda o: next((r['external_id'] for r in o.get('external_references', []) if r.get('source_name') == 'mitre-attack'), None)
rev = {r['source_ref']: r['target_ref'] for r in b if r.get('type') == 'relationship' and r.get('relationship_type') == 'revoked-by'}
rows = []
for sid, o in aps.items():
    if not (o.get('revoked') or o.get('x_mitre_deprecated')): continue
    old = ext(o); t = sid; hops = 0
    while t in rev and hops < 5: t = rev[t]; hops += 1
    tgt = aps.get(t) if t != sid else None
    new = ext(tgt) if tgt and not tgt.get('revoked') and not tgt.get('x_mitre_deprecated') else ''
    rows.append({'old_id': old, 'v20.1_id': new, 'v20.1_name': tgt.get('name', '') if tgt and new else '',
                 'status': 'revoked' if o.get('revoked') else 'deprecated', 'old_name': o.get('name', '')})
rows.sort(key=lambda r: r['old_id'] or '')
w = csv.DictWriter(open(sys.argv[2], 'w', newline=''), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), 'mapped', sum(bool(r['v20.1_id']) for r in rows))
for r in rows:
    if r['old_id'] in ('T1562.004', 'T1562.009', 'T1562', 'T1562.001', 'T1070.001', 'T1064', 'T1093', 'T1045'): print(r)
