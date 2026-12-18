"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Hash-chained neuro-forensic ledger, Eq. (15): h_i = H(e_i || h_{i-1})."""
import hashlib, json, time

GENESIS = hashlib.sha256(b"ANFL-ledger-genesis").hexdigest()

def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()

class Ledger:
    def __init__(self, path=None):
        self.path, self.entries, self.head = path, [], GENESIS

    def append(self, kind, payload, model_version=None):
        body = {"i": len(self.entries), "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "kind": kind,
                "model_version": model_version, "payload": payload}
        e = json.dumps(body, sort_keys=True, separators=(",", ":"))
        self.head = hashlib.sha256((e + self.head).encode()).hexdigest()
        rec = {"event": body, "head": self.head}
        self.entries.append(rec)
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
        return self.head

    @staticmethod
    def verify(entries):
        """Replay the chain; return index of the first broken entry or -1 if intact."""
        h = GENESIS
        for k, rec in enumerate(entries):
            e = json.dumps(rec["event"], sort_keys=True, separators=(",", ":"))
            h = hashlib.sha256((e + h).encode()).hexdigest()
            if h != rec["head"]:
                return k
        return -1

    @staticmethod
    def load(path):
        with open(path) as f:
            return [json.loads(l) for l in f if l.strip()]
