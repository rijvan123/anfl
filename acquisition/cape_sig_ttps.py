"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Static (AST) extraction of CAPE community signature metadata: name -> ttps, mbcs, categories.
Source files are parsed, never imported or executed."""
import ast, sys, os, json
root, out = sys.argv[1], sys.argv[2]
res = {}
for dp, _, fs in os.walk(os.path.join(root, 'modules', 'signatures')):
    for f in fs:
        if not f.endswith('.py'): continue
        try: tree = ast.parse(open(os.path.join(dp, f), encoding='utf-8', errors='replace').read())
        except SyntaxError: continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef): continue
            attrs = {}
            for st in node.body:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    try: attrs[st.targets[0].id] = ast.literal_eval(st.value)
                    except Exception: pass
            if isinstance(attrs.get('name'), str):
                res[attrs['name']] = dict(ttps=list(attrs.get('ttps') or []), mbcs=list(attrs.get('mbcs') or []),
                                         categories=list(attrs.get('categories') or []), severity=attrs.get('severity'),
                                         file=os.path.relpath(os.path.join(dp, f), root))
json.dump(res, open(out, 'w'), indent=0, sort_keys=True)
print('signatures', len(res), 'with ttps', sum(bool(v['ttps']) for v in res.values()))
