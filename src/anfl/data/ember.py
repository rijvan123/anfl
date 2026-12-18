"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

D1 EMBER2024 (feature version 3) reader: weekly JSONL records -> V1/V2 vectors (thrember), V3 capa bags,
labels/tags, reliability indicators and variant-cluster keys. Field names confirmed on real records (14 Dec 2026):
md5, sha1, sha256, tlsh, first_submission_date, label, file_type, family, family_confidence, behavior, file_property,
packer, exploit, group, histogram, byteentropy, strings, general, header{coff,optional,dos}, section{entry,sections,overlay},
imports{dll:[fn]}, exports, datadirectories, richheader, authenticode{...}, pefilewarnings, week_id, caps, ttps, mbc."""
import hashlib
import re

import numpy as np

V1_BLOCKS = ["general", "header", "section", "imports", "exports", "datadirectories", "richheader", "authenticode", "pefilewarnings"]
V2_BLOCKS = ["histogram", "byteentropy", "strings"]
_TID = re.compile(r"\[(T\d{4}(?:\.\d{3})?)\]")
_MBC = re.compile(r"\[([A-Z]{1,2}\d{4}(?:\.[a-z0-9]{3})?)\]")


def sample_keep(sha256, rate, key=b"anfl-s4"):
    """Keyed-hash sub-sampling: reproducible, independent of file order and uniform even though EMBER2024's
    own selection makes raw sha256 prefixes non-uniform (observed during data acquisition: 18.7% of unique hashes < 0x20000000)."""
    if rate >= 1.0:
        return True
    h = hashlib.blake2b(sha256.encode(), key=key, digest_size=8).digest()
    return int.from_bytes(h, "big") / 2 ** 64 < rate


def block_slices(extractor):
    out, o = {}, 0
    for f in extractor.features:
        out[f.name] = (o, o + f.dim)
        o += f.dim
    return out


def import_items(rec):
    imps = rec.get("imports") or {}
    return sorted({f"{d.lower()}!{str(fn).lower()}" for d, fns in imps.items() for fn in (fns or [])})


def section_layout_key(rec):
    sec = rec.get("section") or {}
    ss = sec.get("sections") or []
    names = [s.get("name", "") for s in ss]
    sizes = [int(np.log2(max(int(s.get("vsize", 1) or 1), 1))) for s in ss]
    ent = sec.get("entry", "")
    ei = names.index(ent) if ent in names else -1
    return hashlib.sha1(f"{names}|{sizes}|{ei}".encode()).hexdigest()


def reliability(rec):
    """V1/V2/V3 forensic reliability indicators (S2 Table of indicators)."""
    coff = ((rec.get("header") or {}).get("coff") or {})
    ts = coff.get("timestamp")
    fsd = rec.get("first_submission_date") or 0
    secs = (rec.get("section") or {}).get("sections") or []
    ent = [s.get("entropy", np.nan) for s in secs]
    au = rec.get("authenticode") or {}
    gen = rec.get("general") or {}
    ov = (rec.get("section") or {}).get("overlay") or {}
    return {
        "rel_ts_implausible": float(ts is None or ts == 0 or ts < 788918400 or (fsd and ts > fsd + 86400)),
        "rel_n_pefile_warnings": float(len(rec.get("pefilewarnings") or [])),
        "rel_authenticode_absent": float(not au or au.get("num_certs", 0) == 0),
        "rel_authenticode_parse_error": float(au.get("parse_error", 0) or 0),
        "rel_max_section_entropy": float(np.nanmax(ent)) if ent else np.nan,
        "rel_share_high_entropy": float(np.mean([e > 7.2 for e in ent])) if ent else np.nan,
        "rel_file_entropy": float(gen.get("entropy", np.nan)),
        "rel_overlay_ratio": float(ov.get("size_ratio", 0.0) or 0.0),
        "rel_n_imports": float(sum(len(v or []) for v in (rec.get("imports") or {}).values())),
        "rel_capa_empty": float(not (rec.get("caps") or [])),
        "rel_not_pe": float(not gen.get("is_pe", 1)),
    }


def capa_view(rec, crosswalk, active):
    caps = sorted({f"{c.get('Namespace', '')}::{c.get('Capability', '')}" for c in rec.get("caps") or []})
    caps_addr = {f"{c.get('Namespace', '')}::{c.get('Capability', '')}": len(c.get("Addrs") or []) for c in rec.get("caps") or []}
    ttps = set()
    for t in rec.get("ttps") or []:
        for tid in _TID.findall(str(t.get("Technique", ""))):
            ttps.add(crosswalk.get(tid, tid))
    mbc = sorted({m for b in rec.get("mbc") or [] for m in _MBC.findall(str(b.get("Behavior", "")))})
    return {"caps": caps, "caps_n_addrs": caps_addr, "ttps": sorted(ttps), "ttps_active": sorted(t for t in ttps if t in active),
            "ttps_inactive": sorted(t for t in ttps if t not in active), "mbc": mbc}


def meta(rec):
    return {
        "sha256": rec["sha256"], "md5": rec.get("md5"), "tlsh": rec.get("tlsh") or "",
        "first_submission_date": int(rec.get("first_submission_date") or 0), "week_id": int(rec.get("week_id", -1)),
        "label": int(rec.get("label", -1)), "file_type": rec.get("file_type"), "family": rec.get("family") or "",
        "family_confidence": float(rec.get("family_confidence") or 0.0), "detection_ratio": rec.get("detection_ratio") or "",
        "behavior": "|".join(rec.get("behavior") or []), "file_property": "|".join(rec.get("file_property") or []),
        "packer": "|".join(rec.get("packer") or []), "exploit": "|".join(rec.get("exploit") or []),
        "group": "|".join(rec.get("group") or []),
        "import_sig": hashlib.sha1("|".join(import_items(rec)).encode()).hexdigest(),
        "section_sig": section_layout_key(rec),
    }
