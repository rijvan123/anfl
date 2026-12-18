"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Stream one WinMET 7z volume (7z x -so, split by listed sizes) and parse every report in worker processes.
Usage: python -I parse_winmet_volume.py ARCHIVE LISTING OUTDIR VOLNO PKGDIR SIGMAP CROSSWALK ACTIVE_CSV"""
import sys, os, json, gzip, time, subprocess, csv
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait

arch, listing, outdir, vol, pkg, sigmap_p, cw_p, act_p = sys.argv[1:9]
sys.path.insert(0, pkg)
import orjson
import pandas as pd

def load_listing(p):
    blocks = open(p).read().split('\n\n')
    recs = [dict(l.split(' = ', 1) for l in b.strip().split('\n') if ' = ' in l) for b in blocks]
    return [r for r in recs if 'Path' in r and 'Size' in r and r.get('Folder') != '+' and 'Physical Size' not in r]

_G = {}
def init(pkg, sigmap_p, cw_p, act_p):
    sys.path.insert(0, pkg)
    from anfl.data import winmet
    _G['w'] = winmet
    _G['sig'] = json.load(open(sigmap_p))
    _G['cw'] = {r['old_id']: r['v20.1_id'] for r in csv.DictReader(open(cw_p))}
    _G['act'] = {r['technique_id'] for r in csv.DictReader(open(act_p))}

def work(args):
    name, b = args
    try:
        d = orjson.loads(b)
        del b
        if d['target']['file']['sha256'] != name.rsplit('.', 1)[0]:
            return name, None, 'sha256 mismatch with file name'
        return name, _G['w'].parse_report(d, _G['sig'], _G['cw'], _G['act']), None
    except Exception as e:
        return name, None, repr(e)[:300]

def main():
    files = load_listing(listing)
    os.makedirs(outdir, exist_ok=True)
    bad = [r['Path'] for r in files if not r['Path'].lower().endswith('.json')]
    if bad:  # executables or other payloads are never opened
        print('NON-JSON entries (skipped unopened):', bad[:10], flush=True)
    p = subprocess.Popen(['7z', 'x', '-so', '-pinfected', arch], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=1 << 24)
    recs, errs = [], []
    fx = gzip.open(os.path.join(outdir, f'winmet_v{vol}_extra.jsonl.gz'), 'wt', compresslevel=5)
    fg = gzip.open(os.path.join(outdir, f'winmet_v{vol}_graphs.jsonl.gz'), 'wt', compresslevel=5)
    t0 = time.time(); done = 0; inflight = set(); inbytes = {}
    LIM = 3 * 1024 ** 3
    def drain(block):
        nonlocal done
        if not inflight: return
        ds, _ = wait(inflight, return_when=FIRST_COMPLETED) if block else (set(f for f in inflight if f.done()), None)
        for fu in ds:
            inflight.discard(fu); inbytes.pop(fu, None)
            name, res, err = fu.result()
            if err: errs.append({'file': name, 'error': err}); continue
            rec, extra, g = res
            rec['volume'] = int(vol); recs.append(rec)
            fx.write(json.dumps(extra) + '\n'); fg.write(json.dumps(g) + '\n'); done += 1
            if done % 250 == 0:
                print(f'{done}/{len(files)} {time.time()-t0:.0f}s', flush=True)
    with ProcessPoolExecutor(3, initializer=init, initargs=(pkg, sigmap_p, cw_p, act_p)) as ex:
        for r in files:
            n = int(r['Size']); b = p.stdout.read(n)
            if len(b) != n:
                errs.append({'file': r['Path'], 'error': f'short read {len(b)}/{n}'}); break
            if not r['Path'].lower().endswith('.json'):
                del b; continue
            while len(inflight) >= 6 or (inflight and sum(inbytes.values()) + n > LIM):
                drain(True)
            fu = ex.submit(work, (r['Path'], b)); inflight.add(fu); inbytes[fu] = n; del b
            drain(False)
        while inflight: drain(True)
    p.stdout.close(); rc = p.wait()
    fx.close(); fg.close()
    pd.DataFrame(recs).to_parquet(os.path.join(outdir, f'winmet_v{vol}_records.parquet'), index=False)
    summ = {'volume': int(vol), 'listed': len(files), 'parsed': len(recs), 'errors': len(errs), 'err_list': errs[:50],
            'seconds': round(time.time() - t0, 1), '7z_rc': rc, 'non_json_skipped': bad}
    json.dump(summ, open(os.path.join(outdir, f'winmet_v{vol}_summary.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != 'err_list'}), flush=True)

if __name__ == '__main__':
    main()
