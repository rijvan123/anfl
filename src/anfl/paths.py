"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Locations used by the experiment, comparison and acquisition scripts.

ANFL_DATA   raw and parsed datasets downloaded by acquisition/ (never redistributed); default ./data_store
ANFL_WORK   caches, results, figures written by experiments/ and comparison/;         default ./work
ANFL_INDEX  split, variant-cluster and ground-truth index shipped in data/index;     default ./data/index
ANFL_META   ATT&CK v20.1 crosswalk and CAPEv2 signature map shipped in data/meta;   default ./data/meta
"""
import os

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.environ.get("ANFL_DATA", os.path.join(os.getcwd(), "data_store"))
WORK = os.environ.get("ANFL_WORK", os.path.join(os.getcwd(), "work"))
INDEX = os.environ.get("ANFL_INDEX", os.path.join(_ROOT, "data", "index"))
META = os.environ.get("ANFL_META", os.path.join(_ROOT, "data", "meta"))
