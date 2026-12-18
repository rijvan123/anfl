"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

Unit tests on hand-written fixtures and synthetic arrays (no dataset needed)."""
import json

import numpy as np
import pytest

from anfl import metrics as M
from anfl.ledger import Ledger, GENESIS
from anfl.graph import build_graph
from anfl.clusters import import_signature, merge_signatures, chronological_cluster_split


def test_ledger_chain_and_tamper(tmp_path):
    p = tmp_path / "ledger.jsonl"
    L = Ledger(str(p))
    for i in range(20):
        L.append("update", {"i": i, "delta": float(i) / 10}, model_version=f"v{i}")
    entries = Ledger.load(str(p))
    assert len(entries) == 20 and Ledger.verify(entries) == -1
    entries[7]["event"]["payload"]["delta"] = 99.0          # simulated tampering
    assert Ledger.verify(entries) == 7                      # first broken entry is localized
    assert len(GENESIS) == 64


def test_metrics_eqs_16_to_20():
    y = np.array([0, 0, 1, 1]); s = np.array([0.1, 0.4, 0.35, 0.8])
    assert M.auroc(y, s) == pytest.approx(0.75)
    assert M.gen_gap(0.9, 0.7) == pytest.approx(0.2)
    assert M.ari([0, 0, 1, 1], [1, 1, 0, 0]) == pytest.approx(1.0)
    assert M.base_rate_precision(0.9, 0.01, 0.01) == pytest.approx(0.9 * 0.01 / (0.9 * 0.01 + 0.01 * 0.99))
    chains = [["a", "b", "c"], ["a", "x"]]
    assert M.chain_precision_at_k(chains, {("a", "b"), ("b", "c")}, 2) == pytest.approx(0.5)


def test_graph_builder_fixture():
    fx = {"behavior": {"processes": [
        {"process_id": 1, "parent_id": 0, "process_name": "a.exe", "calls": [{"api": "NtWriteFile", "category": "file"}] * 70},
        {"process_id": 2, "parent_id": 1, "process_name": "b.exe", "calls": [{"api": "connect", "category": "network"}] * 5}]},
        "signatures": [{"name": "packer_upx", "severity": 2, "ttp": ["T1027.002"], "data": [{"pid": 1}]},
                       {"name": "disables_eventlog", "severity": 3, "ttp": ["T1562.002"]}]}
    capa = [{"rule": "packed with UPX", "namespace": "anti-analysis/packer", "attack": ["T1027.002"]}]
    g = build_graph(fx, capa, crosswalk={"T1562.002": "T1685.001"})
    types = [t for t, _ in g["nodes"]]
    assert types.count("process") == 2 and types.count("api_window") == 3
    assert any(a.get("id") == "T1685.001" for t, a in g["nodes"] if t == "attack_technique")
    assert len(g["gt_links"]) == 1 and len(g["marks"]) == 1 and len(g["edges"][7]) == 1


def test_variant_clusters():
    s1, items1 = import_signature({"kernel32.dll": ["CreateFileA", "WriteFile"]})
    s2, items2 = import_signature(["KERNEL32.dll!createfilea", "kernel32.dll!WriteFile"])
    assert s1 == s2 and items1 == items2
    first_seen = {f"c{i}": i for i in range(10)}
    split = chronological_cluster_split(first_seen)
    assert set(split) == set(first_seen)


def test_schema_is_valid_json():
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sc = json.load(open(os.path.join(root, "schema", "evidence_graph_schema.json")))
    assert isinstance(sc, dict) and sc


torch = pytest.importorskip("torch")


def test_anfl_forward_and_losses():
    from anfl.models import ANFLNet, loss_cls, loss_infonce, loss_variant_contrast
    torch.manual_seed(0)
    B = 16
    net = ANFLNet([10, 6], [2, 3], n_classes=4, d=32)
    views = [torch.randn(B, 10), torch.randn(B, 6)]
    inds = [torch.rand(B, 2), torch.rand(B, 3)]
    avail = torch.ones(B, 2); avail[:4, 1] = 0                # view 2 missing for 4 samples
    z, rho, beta, H = net(views, inds, avail)
    assert z.shape == (B, 32) and beta.shape == (B, 2)
    assert torch.allclose(beta.sum(1), torch.ones(B), atol=1e-5)
    assert torch.all(beta[:4, 1] < 1e-6)                    # Eq. (3): a missing view gets no weight
    y = torch.randint(0, 2, (B,)); fam = torch.randint(-1, 4, (B,)); clus = torch.randint(0, 3, (B,))
    l = loss_cls(net.det(z), y, net.cls(z), fam) + loss_infonce(H[:, 0], H[:, 1]) + loss_variant_contrast(net.proj(z), fam, clus)
    l.backward()
    assert torch.isfinite(l)


def test_prototype_memory_and_drift():
    from anfl.models import PrototypeMemory, drift_test, median_bandwidth
    rng = np.random.default_rng(0)
    Z = np.vstack([rng.normal(0, 1, (50, 4)), rng.normal(5, 1, (50, 4))]).astype(np.float32)
    y = np.repeat([0, 1], 50)
    pm = PrototypeMemory(Z, y, 2, eps_mu=10.0, eps_H=1.0)
    mu2, n_acc = pm.propose(Z + 0.1)
    need, dH, shift = pm.rollback_needed(mu2, Z)
    assert not need and shift < 1.0 and sum(n_acc.values()) > 0
    bw = median_bandwidth(Z)
    drift, obs, thr = drift_test(Z[:50], Z[:50] + 3.0, bw, n_perm=50)
    assert drift and obs > thr
