"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S5 / ledger (Eq. 15): append/verify overhead, simulated tampering (P-tamper) detection and localisation, and
replay of the adaptation ledger written by the D1 stream run. Usage: python -I exp_ledger.py SEED [...]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
from anfl.paths import WORK  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import sys, os, json, time, copy, hashlib, numpy as np
from s5_lib import Log
from anfl.ledger import Ledger, GENESIS
from anfl import protocols as P
L = Log("ledger"); RES = WORK + "/results"

def build(n, rng):
    led = Ledger(None); t = []
    for i in range(n):
        pay = {"window": i, "model_sha256": hashlib.sha256(rng.bytes(32)).hexdigest(), "data_sha256": hashlib.sha256(rng.bytes(32)).hexdigest(),
               "mmd2": float(rng.random()), "rolled_back": bool(rng.random() < 0.1), "top_regions": rng.integers(0, 512, 10).tolist(), "q_hat": float(rng.random())}
        t0 = time.perf_counter(); led.append("adaptation" if i % 2 else "explanation", pay, model_version=f"v{i}"); t.append(time.perf_counter() - t0)
    return led, np.array(t)

def run(seed, n=1000, trials=1000):
    rng = np.random.default_rng(seed); led, ta = build(n, rng)
    t0 = time.perf_counter(); ok = Ledger.verify(led.entries); tv = time.perf_counter() - t0
    size = np.mean([len(json.dumps(e, sort_keys=True)) + 1 for e in led.entries])
    L(exp="ledger-overhead", dataset="synthetic-ledger", method="ANFL-ledger", seed=seed, n_entries=n, append_ms_mean=1e3 * ta.mean(),
      append_ms_p99=1e3 * np.percentile(ta, 99), verify_ms_total=1e3 * tv, bytes_per_entry=float(size), intact=ok == -1)
    E = led.entries; res = {}
    for kind in ("edit-payload-1", "edit-payload-3", "delete-entry", "swap-two-entries", "insert-forged-entry", "rewrite-tail-with-new-hashes"):
        det = loc = 0
        for tr in range(trials):
            r = np.random.default_rng(seed * 100000 + tr)
            if kind.startswith("edit"):
                e, pos = P.tamper_ledger(E, k=int(kind[-1]), seed=seed * 100000 + tr); first = pos[0]
            else:
                e = copy.deepcopy(E); p = int(r.integers(1, n - 1)); first = p
                if kind == "delete-entry": del e[p]
                elif kind == "swap-two-entries": e[p], e[p + 1] = e[p + 1], e[p]
                elif kind == "insert-forged-entry":
                    f = copy.deepcopy(e[p]); f["event"]["payload"]["rolled_back"] = not f["event"]["payload"]["rolled_back"]; e.insert(p, f)
                else:   # attacker edits entry p and recomputes every later hash; caught only against the externally anchored head
                    e[p]["event"]["payload"]["rolled_back"] = not e[p]["event"]["payload"]["rolled_back"]; h = e[p - 1]["head"]
                    for q in range(p, len(e)):
                        s = json.dumps(e[q]["event"], sort_keys=True, separators=(",", ":")); h = hashlib.sha256((s + h).encode()).hexdigest(); e[q]["head"] = h
            b = Ledger.verify(e)
            if kind == "rewrite-tail-with-new-hashes":
                d = (b != -1) or (e[-1]["head"] != led.head); det += d; loc += (b == first)
            else:
                det += b != -1; loc += b == first
        L(exp="P-tamper", dataset="synthetic-ledger", method="ANFL-ledger", seed=seed, label="simulated", tamper=kind, trials=trials,
          detection_rate=det / trials, localisation_rate=loc / trials, note="tail rewrite detected via externally anchored head" if kind.startswith("rewrite") else "")
    # N3 ablation: without the ledger nothing is detected by construction (no hashes to check)
    L(exp="P-tamper", dataset="synthetic-ledger", method="ANFL-no-ledger", seed=seed, label="simulated", tamper="all", trials=trials, detection_rate=0.0, localisation_rate=0.0,
      note="no hash chain: tampering is undetectable by construction")

def replay(seed):
    p = os.path.join(RES, "ledger_stream_d1_seed0.jsonl")
    if os.path.exists(p):
        ent = Ledger.load(p); t0 = time.perf_counter(); b = Ledger.verify(ent)
        L(exp="ledger-replay", dataset="D1", method="ANFL-ledger", seed=seed, n_entries=len(ent), intact=b == -1, verify_ms=1e3 * (time.perf_counter() - t0))

if __name__ == "__main__":
    done = {r[3] for r in L.done() if r[0] == "P-tamper"}
    for s in map(int, sys.argv[1:]):
        if s not in done: run(s); print("seed", s, "done", flush=True)
        replay(s)
