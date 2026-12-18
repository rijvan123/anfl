"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Parse Quo Vadis static features and Speakeasy reports. Usage: python -I parse_quovadis.py EMBER_DIR SPK_DIR OUT PKG"""
import sys, os, json, gzip, glob
from concurrent.futures import ProcessPoolExecutor
E, S, OUT, PKG = sys.argv[1:5]
sys.path.insert(0, PKG)
import numpy as np, pandas as pd, orjson
from anfl.data import quovadis as qv

def one(p):
    try:
        d = orjson.loads(open(p, 'rb').read())
        s = qv.speakeasy_summary(d)
        err = None
    except Exception as e:
        s, err = None, repr(e)[:200]
    parts = p.split(os.sep)
    k = max(i for i, x in enumerate(parts) if x.startswith('report_'))
    split = 'train' if 'trainset' in parts[k - 1] else 'test'
    cls = parts[k].replace('report_', ''); cls = qv.SPK_DIR.get(cls, cls)
    sha = parts[-1].split('.')[0]
    return sha, split, cls, parts[k], s, err

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for split in ('train', 'test'):
        X, rows = qv.load_static(E, split)
        np.save(os.path.join(OUT, f'qv_static_X_{split}.npy'), X.astype(np.float32))
        pd.DataFrame(rows).to_parquet(os.path.join(OUT, f'qv_static_meta_{split}.parquet'), index=False)
        print(split, X.shape, flush=True)
    files = sorted(glob.glob(os.path.join(S, 'windows_emulation_*set', 'report_*', '**', '*.json'), recursive=True))
    print('speakeasy files', len(files), flush=True)
    recs, errs = [], []
    fx = gzip.open(os.path.join(OUT, 'qv_speakeasy_extra.jsonl.gz'), 'wt', compresslevel=5)
    with ProcessPoolExecutor(3) as ex:
        for sha, split, cls, folder, s, err in ex.map(one, files, chunksize=64):
            if err:
                errs.append({'sha256': sha, 'folder': folder, 'error': err}); continue
            fx.write(json.dumps({'sha256': sha, 'api_counts': s['api_counts'], 'api_seq': s['api_seq'],
                                 'errors': s['errors'], 'events': s['events']}) + '\n')
            recs.append({'sha256': sha, 'split': split, 'cls': cls, 'folder': folder,
                         **{k: v for k, v in s.items() if k not in ('api_counts', 'api_seq', 'errors', 'events')},
                         'error_types': '|'.join(sorted(s['errors']))})
    fx.close()
    pd.DataFrame(recs).to_parquet(os.path.join(OUT, 'qv_speakeasy_records.parquet'), index=False)
    json.dump({'files': len(files), 'parsed': len(recs), 'errors': len(errs), 'err_list': errs[:100]},
              open(os.path.join(OUT, 'qv_speakeasy_summary.json'), 'w'), indent=1)
    print('parsed', len(recs), 'errors', len(errs), flush=True)
