"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S5 / parameter sensitivity (Fig. 8, Table 5). Part a: loss weights (D1). Part b: adaptation rate eta, drift-test
reference size and drift threshold alpha (D1 stream, clean and simulated poisoned). Part c: graph depth (D2).
Usage: python -I exp_sens.py PART SEED [SEED ...]   (PART in a, b, c)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
from anfl.paths import WORK  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import sys, os, time, numpy as np, torch
from s5_lib import Log, seed_all, thr_at_fpr, det_metrics, M
torch.set_num_threads(int(os.environ.get("NT", "2")))
L = Log("sens"); part = sys.argv[1]; seeds = list(map(int, sys.argv[2:]))
done = {(r[2], r[3]) for r in L.done()}

if part == "a":
    import exp_d1 as E
    from s5_lib import train_anfl, anfl_forward
    rng = np.random.default_rng(0); trs = np.sort(rng.choice(E.tr, 15000, replace=False))
    grid = [(0.1, 0.05)] + [(v, 0.05) for v in (0.0, 0.05, 0.2, 0.5)] + [(0.1, n) for n in (0.0, 0.02, 0.1, 0.2)]
    for seed in seeds:
        for lv, ln in grid:
            name = f"a|lam_var={lv}|lam_nce={ln}"
            if (name, seed) in done: continue
            net = train_anfl([E.V1, E.V2, E.V3], [E.I1, E.I2, E.I3], E.A, E.y, E.yf, E.clus, trs, E.NF, seed, lam_var=lv, lam_nce=ln)
            _, s, fp, _ = anfl_forward(net, [E.V1, E.V2, E.V3], [E.I1, E.I2, E.I3], E.A)
            thr = thr_at_fpr(E.y[E.va], s[E.va]); dm = det_metrics(E.y[E.te], s[E.te], thr)
            mm = E.te[(E.y[E.te] == 1) & (E.yf[E.te] >= 0)]
            L(exp="sens-loss-weights", dataset="D1", method=name, seed=seed, lam_var=lv, lam_nce=ln, auroc=dm["auroc"], macro_f1=dm["macro_f1"],
              attribution_macro_f1=M.macro_f1(E.yf[mm], fp[mm].argmax(1)), n_train=len(trs))

if part == "b":
    import exp_stream_d1 as S
    for seed in seeds:
        net = S.load_net(seed); Z = S.anfl_forward(net, [S.V1, S.V2, S.V3], [S.I1, S.I2, S.I3], S.A)[0]
        win = [(Z[w], S.y[w]) for w in S.weeks]
        rng = np.random.default_rng(seed); ben = S.tr[S.y[S.tr] == 0]; pw = []
        for k, w in enumerate(S.weeks):     # simulated poisoned stream, weight 0.7 (same construction as P-poison)
            if 2 <= k <= 7:
                mal = rng.choice(w[S.y[w] == 1], int(0.4 * len(w))); bb = rng.choice(ben, len(mal)); mix = lambda V: 0.3 * V[mal] + 0.7 * V[bb]
                Zp = S.anfl_forward(net, [mix(S.V1), mix(S.V2), mix(S.V3)], [S.I1[mal], S.I2[mal], S.I3[mal]], S.A[mal])[0]
                pw.append((np.r_[Z[w], Zp], np.r_[S.y[w], np.ones(len(mal), int)]))
            else:
                pw.append((Z[w], S.y[w]))
        grid = [("eta", e, dict(eta=e)) for e in (0.02, 0.05, 0.1, 0.2, 0.4)] + [("nref", n, dict(nref=n)) for n in (64, 128, 256, 512)] + \
               [("alpha", a, dict(alpha=a)) for a in (0.001, 0.01, 0.05, 0.1)]
        for pname, val, kw in grid:
            name = f"b|{pname}={val}"
            if (name, seed) in done: continue
            oc = S.run_proto_stream(Z, seed, win, **kw); op = S.run_proto_stream(Z, seed, pw, eval_sets=(Z[S.te], S.y[S.te]), **kw)
            L(exp="sens-adaptation", dataset="D1", method=name, seed=seed, param=pname, value=val, clean_mean_macro_f1=float(np.mean(oc["per_window"])),
              clean_alarms=oc["alarms"], clean_rollbacks=oc["rollbacks"], poisoned_final_clean_macro_f1=op["final_clean_macro_f1"], poisoned_rollbacks=op["rollbacks"],
              poison_label="simulated (weight 0.7, share 0.4)")

if part == "c":
    import exp_d2 as E2
    from d2_lib import train_d2
    ids = E2.TE[E2.n_win_marks[E2.TE] > 0]; ids = np.sort(np.random.default_rng(0).choice(ids, 1500, replace=False))
    for seed in seeds:
        for layers in (1, 2, 3):
            name = f"c|layers={layers}"
            if (name, seed) in done: continue
            net = train_d2(E2.D, E2.TR, E2.yfam, len(E2.K), seed, epochs=3, layers=layers)
            per, pooled, chains, _ = E2.correlation(seed, {"ANFL": (net, ())}, ids)
            te_f = E2.TE[E2.yfam[E2.TE] >= 0]; pr = []
            with torch.no_grad():
                for b in range(0, len(te_f), 128):
                    X, I, T, gid, edges, _ = E2.D.batch(te_f[b:b + 128]); pr.append(net(X, I, T, gid, edges, len(te_f[b:b + 128]))[1].argmax(1).numpy())
            L(exp="sens-graph-depth", dataset="D2", method=name, seed=seed, layers=layers, link_auroc_pergraph_mean=float(np.mean(per["ANFL"])),
              chain_prec_at_5=float(np.mean(chains["ANFL"][5])), attribution_macro_f1=M.macro_f1(E2.yfam[te_f], np.concatenate(pr)), n_graphs=len(per["ANFL"]))

if part == "d":   # calibration-set size and alpha for the conformal set (Eq. 14), from the saved localisation scores
    import pandas as pd
    from anfl.models import conformal_threshold
    for seed in seeds:
        df = pd.read_parquet(os.path.join(WORK + "/results", f"d2_loc_seed{seed}.parquet")); va = df[df.split == "val"]; te = df[df.split == "test"]
        for n_cal in (25, 50, 100, 200, 400):
            for alpha in (0.05, 0.1, 0.2):
                name = f"d|n_cal={n_cal}|alpha={alpha}"
                if (name, seed) in done: continue
                cov = []
                for rep in range(50):
                    r = np.random.default_rng(seed * 1000 + rep); cal = va.iloc[r.choice(len(va), min(n_cal, len(va)), replace=False)]
                    q = conformal_threshold(cal.s_max.to_numpy(), alpha); cov.append(float((te.s_max >= q).mean()))
                L(exp="sens-calibration", dataset="D2", method=name, seed=seed, n_cal=n_cal, alpha=alpha, coverage_mean=float(np.mean(cov)), coverage_sd=float(np.std(cov)),
                  criterion="any-region", setting="under-drift", repeats=50)
