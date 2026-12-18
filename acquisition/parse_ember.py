"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Parse EMBER2024 Win32/Win64 weekly JSONL members (streamed with 7z e -so) into compact arrays.
Usage: python -I parse_ember.py RAW_DIR OUT_DIR PKG_DIR CROSSWALK ACTIVE_CSV [workers]
Per member: X_<member>.npy (float32, thrember v3 vector, 2568 dims), meta_<member>.parquet, extra_<member>.jsonl.gz.
All sha256 of the full member (not only the sub-sample) go to allsha_<member>.txt.gz for de-duplication and joins."""
import sys, os, re, json, gzip, subprocess, csv, time
from concurrent.futures import ProcessPoolExecutor, as_completed

RAW, OUT, PKG, CW, ACT = sys.argv[1:6]
NW = int(sys.argv[6]) if len(sys.argv) > 6 else 2
RATE = 0.125          # Win32 30,000/week -> ~3,750; Win64 10,000/week -> ~1,250 (<= 5,000 per week in total)
SHA = re.compile(rb'"sha256":\s*"([0-9a-f]{64})"')

def members(arch):
    out = subprocess.run(['7z', 'l', '-slt', arch], capture_output=True, text=True).stdout
    return [l.split(' = ', 1)[1] for l in out.splitlines() if l.startswith('Path = ') and l.endswith('.jsonl')]

def job(arch, member):
    sys.path.insert(0, PKG)
    import numpy as np, orjson, pandas as pd
    from thrember.features import PEFeatureExtractor
    from anfl.data import ember
    cw = {r['old_id']: r['v20.1_id'] for r in csv.DictReader(open(CW))}
    act = {r['technique_id'] for r in csv.DictReader(open(ACT))}
    fe = PEFeatureExtractor()
    stem = member[:-6]
    if os.path.exists(os.path.join(OUT, f'meta_{stem}.parquet')):
        return stem, 'skip', 0, 0
    rate = 1.0 if 'challenge' in member else RATE
    allsha_set = set()
    p = subprocess.Popen(['7z', 'e', '-so', arch, member], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=1 << 24)
    X, metas, allsha = [], [], []
    fx = gzip.open(os.path.join(OUT, f'extra_{stem}.jsonl.gz'), 'wt', compresslevel=5)
    n = bad = dup = 0; keep = {}
    for line in p.stdout:
        m = SHA.search(line[:400]) or SHA.search(line)
        if not m:
            bad += 1; continue
        sha = m.group(1).decode(); n += 1
        if sha in keep or sha in allsha_set:
            dup += 1
            # EMBER2024 week files list each file twice (one copy with capa results, one without): keep the richer copy
            if sha in keep and b'"caps": []' in keep[sha] and b'"caps": []' not in line:
                keep[sha] = line
            continue
        allsha.append(sha); allsha_set.add(sha)
        if ember.sample_keep(sha, rate):
            keep[sha] = line
    for sha, line in keep.items():
        rec = orjson.loads(line)
        if rec.get('file_type') not in ('Win32', 'Win64'):
            continue
        try:
            v = fe.process_raw_features(rec)
        except Exception:
            bad += 1; continue
        X.append(np.asarray(v, dtype=np.float32))
        md = ember.meta(rec); md.update(ember.reliability(rec)); md['member'] = stem; metas.append(md)
        cv = ember.capa_view(rec, cw, act)
        fx.write(json.dumps({'sha256': sha, **cv, 'imports': ember.import_items(rec)}) + '\n')
    keep.clear()
    p.wait(); fx.close()
    np.save(os.path.join(OUT, f'X_{stem}.npy'), np.stack(X) if X else np.zeros((0, fe.dim), np.float32))
    with gzip.open(os.path.join(OUT, f'allsha_{stem}.txt.gz'), 'wt') as f:
        f.write('\n'.join(allsha))
    pd.DataFrame(metas).to_parquet(os.path.join(OUT, f'meta_{stem}.parquet'), index=False)
    json.dump({'member': stem, 'lines': n, 'unique_sha256': len(allsha), 'duplicate_lines': dup, 'bad': bad, 'kept': len(metas)},
              open(os.path.join(OUT, f'stats_{stem}.json'), 'w'))
    return stem, 'ok', n, len(allsha), dup, len(metas)

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    tasks = []
    for a in ['challenge.zip', 'Win64_test.zip', 'Win32_test.zip', 'Win64_train.zip', 'Win32_train.zip']:
        arch = os.path.join(RAW, a)
        tasks += [(arch, m) for m in members(arch) if 'challenge' not in a or ('Win32' in m or 'Win64' in m or 'malicious' in m)]
    print('members', len(tasks), flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(NW) as ex:
        futs = [ex.submit(job, a, m) for a, m in tasks]
        for f in as_completed(futs):
            try:
                print(json.dumps(f.result()), f'{time.time()-t0:.0f}s', flush=True)
            except Exception as e:
                print('ERROR', repr(e)[:300], flush=True)
