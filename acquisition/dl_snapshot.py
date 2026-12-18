"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Snapshot-download a HF dataset (no login), then verify every file's SHA-256 against its LFS oid."""
import sys, json, hashlib, time, os
from huggingface_hub import snapshot_download, HfApi
from concurrent.futures import ThreadPoolExecutor
repo, rev, outdir, logf = sys.argv[1:5]
snapshot_download(repo, repo_type='dataset', revision=rev, local_dir=outdir, max_workers=16)
files = [f for f in HfApi().list_repo_tree(repo, repo_type='dataset', revision=rev, recursive=True) if hasattr(f, 'size')]
def chk(f):
    p = os.path.join(outdir, f.path)
    if not os.path.exists(p): return dict(path=f.path, present=False)
    h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    exp = f.lfs.sha256 if f.lfs else None
    return dict(path=f.path, size=os.path.getsize(p), sha256=h, lfs_oid=exp, match=(exp is None or exp == h))
with ThreadPoolExecutor(8) as ex: recs = list(ex.map(chk, files))
t = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
with open(logf, 'w') as log:
    for r in recs: r.update(repo=repo, revision=rev, accessed=t); log.write(json.dumps(r) + '\n')
print(repo, 'files', len(recs), 'missing', sum(not r.get('present', True) for r in recs), 'mismatch', sum(r.get('match') is False for r in recs))
