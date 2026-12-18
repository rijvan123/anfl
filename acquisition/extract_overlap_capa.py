"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Extract EMBER2024 capa results (and labels) for every file whose sha256 is also a WinMET report, scanning all
Win32/Win64 week members (the richer duplicate, with capa, is kept). Needed for G-a ground truth (capa capability and
CAPE signature mapped to the same technique in the same sample).
Usage: python -I extract_overlap_capa.py RAW_D1 SHA_LIST OUT_JSONL_GZ PKG CROSSWALK_FULL ACTIVE_CSV"""
import sys, os, re, json, gzip, subprocess, csv
from concurrent.futures import ProcessPoolExecutor
RAW, SHAS, OUT, PKG, CWF, ACT = sys.argv[1:7]
SHA = re.compile(rb'"sha256":\s*"([0-9a-f]{64})"')

def members(arch):
    out = subprocess.run(['7z', 'l', '-slt', arch], capture_output=True, text=True).stdout
    return [l.split(' = ', 1)[1] for l in out.splitlines() if l.startswith('Path = ') and l.endswith('.jsonl')]

def job(arch, member):
    want = set(open(SHAS).read().split())
    p = subprocess.Popen(['7z', 'e', '-so', arch, member], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=1 << 24)
    hit = {}
    for line in p.stdout:
        m = SHA.search(line[:400])
        if m and m.group(1).decode() in want:
            s = m.group(1).decode()
            if s not in hit or (b'"caps": []' in hit[s] and b'"caps": []' not in line):
                hit[s] = line
    p.wait()
    return member, [l.decode() for l in hit.values()]

if __name__ == '__main__':
    sys.path.insert(0, PKG)
    import orjson
    from anfl.data import ember
    cw = {r['old_id']: r['v20.1_id'] for r in csv.DictReader(open(CWF)) if r['v20.1_id']}
    act = {r['technique_id'] for r in csv.DictReader(open(ACT))}
    tasks = []
    for a in ['Win32_train.zip', 'Win32_test.zip', 'Win64_train.zip', 'Win64_test.zip', 'challenge.zip']:
        arch = os.path.join(RAW, a); tasks += [(arch, m) for m in members(arch)]
    found = {}
    with ProcessPoolExecutor(2) as ex:
        for member, lines in ex.map(job, *zip(*tasks)):
            for l in lines:
                r = orjson.loads(l); s = r['sha256']
                cv = ember.capa_view(r, cw, act)
                if s not in found or (not found[s]['caps'] and cv['caps']):
                    found[s] = {'sha256': s, 'member': member, 'label': r.get('label'), 'family': r.get('family'),
                                'packer': r.get('packer'), 'first_submission_date': r.get('first_submission_date'), **cv}
            print(member, len(lines), len(found), flush=True)
    with gzip.open(OUT, 'wt') as f:
        for v in found.values():
            f.write(json.dumps(v) + '\n')
    print('overlap files with EMBER record', len(found), 'with capa', sum(bool(v['caps']) for v in found.values()))
