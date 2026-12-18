#!/usr/bin/env python3
"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Check author metadata, placeholders and voice in every repository file.

Exit 0 when every check passes. Before the Zenodo DOI is set, the DOI token 10.5281/zenodo.XXXXXXX is allowed;
with --strict (used by update_doi.py) the token is an error too.
Usage: python tools/check_metadata.py [--strict] [repo_root]
"""
import codecs, json, os, re, sys

STRICT = "--strict" in sys.argv
ROOT = next((a for a in sys.argv[1:] if not a.startswith("--")), os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ROOT = os.path.abspath(ROOT)

TITLE = ("An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, "
         "Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats")
AUTHOR = "Rijvan Beg"
AFFIL = "Department of Computer Science and Engineering, SRM University-AP"
EMAIL = "rijvan.beg@gmail.com"
JOURNAL = "International Journal of Machine Learning and Cybernetics"
DOI_TOKEN = "10.5281/zenodo.XXXXXXX"
REPO = "https://github.com/rijvan123/anfl"

# files that must carry the full metadata block (author, affiliation, e-mail, title, journal)
FULL = ["README.md", "CITATION.cff", "CITATION.bib", ".zenodo.json", "pyproject.toml"]
# placeholder patterns (the DOI token is handled separately)
PLACEHOLDERS = [r"\bTODO\b", r"\bTBD\b", r"\bFIXME\b", r"\bXXX+\b", r"<[A-Z _-]{3,}>", r"Your Name", r"your\.?email",
                r"example\.(com|org)", r"lorem ipsum", r"0000-0000-0000-0000", r"\byyyy-mm-dd\b"]
# voice check: words that must not appear in any file (rot13-encoded so that this file does not match itself)
_VOICE = ["pynhqr", "naguebcvp", "pungtcg", "bcranv", "ynathntr zbqry", "\\oyyz\\o", "pbcvybg", "trzvav", "TCG-[0-9]",
          "trarengrq ol nv", "nv nffvfgnag"]
VOICE = [codecs.decode(v, "rot13") for v in _VOICE]
TEXT_EXT = (".py", ".sh", ".md", ".txt", ".toml", ".cff", ".bib", ".json", ".cfg", ".yml", ".yaml", ".csv", ".tex", "")
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "work", "data_store"}
BIG = 5 * 1024 * 1024


def files():
    for d, ds, fs in os.walk(ROOT):
        ds[:] = [x for x in ds if x not in SKIP_DIRS and not x.endswith(".egg-info")]
        for f in fs:
            p = os.path.join(d, f)
            if os.path.splitext(f)[1] in TEXT_EXT and os.path.getsize(p) < BIG:
                yield p


def main():
    err = []
    rel = lambda p: os.path.relpath(p, ROOT)
    for p in files():
        try:
            t = open(p, encoding="utf-8").read()
        except UnicodeDecodeError:
            continue
        r = rel(p)
        is_data = r.startswith(("data/", "results/"))
        if r not in (os.path.join("tools", "check_metadata.py"), os.path.join("tools", "update_doi.py")):
            body = t.replace(DOI_TOKEN, "") if not STRICT else t
            if STRICT and DOI_TOKEN in t:
                err.append(f"{r}: DOI token still present")
            if not is_data:
                for pat in PLACEHOLDERS:
                    if re.search(pat, body, re.I if pat.islower() else 0):
                        err.append(f"{r}: placeholder /{pat}/")
            for pat in VOICE:
                if re.search(pat, t, re.I):
                    err.append(f"{r}: voice check failed")
        if p.endswith((".py", ".sh")):
            head = t[:900]
            for need in (AUTHOR, "SRM University-AP", EMAIL, "Adaptive Neuro-Forensic Learning", JOURNAL, "MIT"):
                if need not in head:
                    err.append(f"{r}: header lacks '{need}'")
    for f in FULL:
        p = os.path.join(ROOT, f)
        if not os.path.exists(p):
            err.append(f"{f}: missing"); continue
        t = open(p, encoding="utf-8").read()
        flat = re.sub(r"\s+", " ", t)
        for need in (AUTHOR if f != ".zenodo.json" else "Beg, Rijvan", AFFIL, TITLE, JOURNAL):
            if need not in flat and not (f == "CITATION.bib" and need == AFFIL):
                err.append(f"{f}: lacks '{need[:40]}'")
        if EMAIL not in t and f not in (".zenodo.json", "CITATION.bib"):
            err.append(f"{f}: lacks e-mail")
        if DOI_TOKEN not in t and not re.search(r"10\.5281/zenodo\.\d+", t) and f not in (".zenodo.json", "pyproject.toml"):
            err.append(f"{f}: no DOI (token or minted)")
    lic = open(os.path.join(ROOT, "LICENSE")).read()
    if "Copyright (c) 2026 Rijvan Beg" not in lic or "MIT License" not in lic:
        err.append("LICENSE: copyright line or MIT text missing")
    json.load(open(os.path.join(ROOT, ".zenodo.json")))
    for d in ("docs",):
        for f in os.listdir(os.path.join(ROOT, d)):
            t = open(os.path.join(ROOT, d, f)).read()
            if AUTHOR not in t or EMAIL not in t:
                err.append(f"{d}/{f}: lacks author metadata")
    if err:
        print("check_metadata: FAIL (%d)" % len(err)); print("\n".join(sorted(set(err)))); return 1
    print("check_metadata: PASS" + (" (strict)" if STRICT else " (DOI token allowed until update_doi.py runs)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
