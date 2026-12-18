#!/usr/bin/env python3
"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Insert the minted Zenodo DOI everywhere the DOI token appears, then run check_metadata.py --strict.

Usage: python tools/update_doi.py 10.5281/zenodo.1234567 [path ...]
Paths default to the repository root; add the manuscript source folder to update the paper as well
(e.g. python tools/update_doi.py 10.5281/zenodo.1234567 . ../latex_source).
"""
import os, re, subprocess, sys

TOKEN = "10.5281/zenodo.XXXXXXX"
EXT = (".py", ".md", ".cff", ".bib", ".json", ".toml", ".tex", ".txt", ".sh")


def main():
    if len(sys.argv) < 2 or not re.fullmatch(r"10\.5281/zenodo\.\d{5,10}", sys.argv[1]):
        sys.exit("give the DOI as 10.5281/zenodo.<digits>")
    doi = sys.argv[1]
    here = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    roots = [os.path.abspath(p) for p in sys.argv[2:]] or [here]
    changed = []
    for root in roots:
        for d, ds, fs in os.walk(root):
            ds[:] = [x for x in ds if x not in {".git", "__pycache__", "work", "data_store"}]
            for f in fs:
                p = os.path.join(d, f)
                if not f.endswith(EXT) or os.path.samefile(p, os.path.abspath(__file__)) or f == "check_metadata.py":
                    continue
                try:
                    t = open(p, encoding="utf-8").read()
                except UnicodeDecodeError:
                    continue
                if TOKEN in t:
                    open(p, "w", encoding="utf-8").write(t.replace(TOKEN, doi)); changed.append(p)
    print(f"DOI {doi} written to {len(changed)} file(s):"); print("\n".join("  " + c for c in changed))
    return subprocess.call([sys.executable, os.path.join(here, "tools", "check_metadata.py"), "--strict", here])


if __name__ == "__main__":
    sys.exit(main())
