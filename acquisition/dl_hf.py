"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Download Hugging Face dataset files (no login) and verify SHA-256 against the LFS oid."""
import sys, json, hashlib, time, os
from huggingface_hub import hf_hub_download, HfApi
repo, rev, outdir, logf = sys.argv[1:5]
patterns = sys.argv[5:]
api = HfApi()
files = [f for f in api.list_repo_tree(repo, repo_type='dataset', revision=rev, recursive=True) if hasattr(f, 'size')]
sel = [f for f in files if any(f.path == p or f.path.startswith(p) for p in patterns)]
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
with open(logf, 'a') as log:
    for f in sel:
        for attempt in (1, 2):
            p = hf_hub_download(repo, f.path, repo_type='dataset', revision=rev, local_dir=outdir)
            h = sha(p); exp = f.lfs.sha256 if f.lfs else None
            ok = (exp is None) or (h == exp)
            rec = dict(repo=repo, revision=rev, path=f.path, size=os.path.getsize(p), sha256=h, lfs_oid=exp,
                       match=ok, attempt=attempt, accessed=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            log.write(json.dumps(rec) + '\n'); log.flush()
            if ok: break
            os.remove(p)
