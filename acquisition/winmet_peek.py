"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Read the first N reports from the 7z -so stream (split by listed sizes) and print structure stats."""
import sys, json, subprocess, collections, orjson
arch, listing, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
blocks = open(listing).read().split('\n\n')
recs = [dict(l.split(' = ', 1) for l in b.strip().split('\n') if ' = ' in l) for b in blocks]
recs = [r for r in recs if 'Path' in r and 'Size' in r and r.get('Folder') != '+' and 'Physical Size' not in r]
p = subprocess.Popen(['7z', 'x', '-so', '-pinfected', arch], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=1 << 24)
tf = collections.Counter(); pe = collections.Counter(); top = collections.Counter(); sigd = collections.Counter(); ex = None
for i, r in enumerate(recs[:n]):
    b = p.stdout.read(int(r['Size'])); d = orjson.loads(b)
    assert d['target']['file']['sha256'] == r['Path'].rsplit('.', 1)[0], (i, r['Path'])
    top.update(d.keys()); f = d['target']['file']; tf.update(f.keys())
    if 'pe' in f:
        v = f['pe']; pe.update(v.keys() if isinstance(v, dict) else ['<%s>' % type(v).__name__])
        if ex is None: ex = {k: str(v2)[:200] for k, v2 in (v.items() if isinstance(v, dict) else [])}
    for s in d.get('signatures') or []:
        for x in s.get('data') or []:
            if isinstance(x, dict): sigd.update(x.keys())
p.kill()
print('top', top.most_common()); print('target.file', tf.most_common()); print('pe', pe.most_common()); print('sig data keys', sigd.most_common(15)); print(json.dumps(ex, indent=0)[:3000])
