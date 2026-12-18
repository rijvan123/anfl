"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

S5 figures 5-8 (Springer artwork rules): Matplotlib, vector PDF + 600 dpi PNG, width 174 mm, one sans font at 8 pt,
Okabe-Ito palette with line styles / hatching, measured = solid, simulated = dashed lines or hatched bars,
no titles inside images, bold lower-case panel letters. Every plotted value comes from results/*.jsonl."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))  # shared helpers
from anfl.paths import WORK  # set ANFL_WORK / ANFL_DATA (see docs/reproduce.md)
import os, json, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch
R = WORK + "/results"; FD = os.path.join(WORK, "figures"); os.makedirs(FD, exist_ok=True)
OI = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7", "#F0E442", "#000000"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "lines.linewidth": 1.2})
MM = 1 / 25.4; W = 160 * MM
STY = {"ANFL": (OI[3], "-", "o"), "ANFL-adaptive": (OI[3], "-", "o"), "ANFL-frozen": (OI[1], "--", "s"), "ANFL-adaptive-no-rollback": (OI[4], ":", "x"),
       "R1_periodic_retrain": (OI[0], "-.", "^"), "R1_frozen_lightgbm": (OI[7], (0, (1, 1)), "v"), "R1_CADE_retrain": (OI[2], (0, (3, 1, 1, 1)), "D"),
       "R1_replay_continual": (OI[5], (0, (5, 2)), "P"), "R1_tent": (OI[4], (0, (2, 2)), "*")}

def df_all():
    rows = []
    for f in glob.glob(os.path.join(R, "*.jsonl")):
        rows += [json.loads(l) for l in open(f)]
    return pd.DataFrame(rows)

def letter(ax, s, x=-0.14, y=1.04): ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")

def ms(q, col):
    g = q.groupby("method")[col]; return g.mean(), g.std(ddof=1), g.count()

NAMES = {"ANFL-no-cross-view-edges": "−cross-view", "ANFL-no-corroboration-training": "−corrob. train", "ANFL-no-chain-ranking": "−chain rank",
         "ANFL-no-variant-contrast": "−var. contrast", "ANFL-no-reliability": "−reliability", "ANFL-no-reliability-weighting": "−rel. weighting",
         "R_cooccurrence_PMI": "PMI", "R_rule_based": "rule-based", "R_random": "random", "ANFL-chain-linking": "ANFL chains",
         "ANFL-graph-embedding": "ANFL graph emb.", "R_static-feature-clustering": "static feat.", "R_evidence-count-clustering": "evidence counts",
         "R0_lightgbm": "LightGBM", "R0_xgboost": "XGBoost", "R0_best_single_view": "best view", "R0_early_fusion": "early fusion",
         "R0_late_fusion": "late fusion", "R0_attention_fusion": "attn. fusion", "R2_attention": "attention", "R2_GNNExplainer": "GNNExplainer",
         "R2_KernelSHAP": "Kernel SHAP", "ANFL-frozen": "ANFL frozen", "ANFL-adaptive": "ANFL adaptive", "ANFL-adaptive-no-rollback": "ANFL −rollback",
         "R1_periodic_retrain": "periodic retrain", "R1_frozen_lightgbm": "frozen LightGBM", "R1_CADE_retrain": "CADE retrain",
         "R1_replay_continual": "replay", "R1_tent": "Tent"}
def short(m):
    if m in NAMES: return NAMES[m]
    return (m.replace("R0_", "").replace("R1_", "").replace("R2_", "").replace("R_", "").replace("ANFL-no-", "−").replace("_", " ")
             .replace("-", " ") if not m.startswith("ANFL-no") else "ANFL " + m.replace("ANFL-no-", "−").replace("-", " "))

def bars(ax, methods, groups, means, sds, colors, hatch=None, labels=None, width=0.8):
    n = len(groups); x = np.arange(len(methods))
    for j, g in enumerate(groups):
        ax.bar(x + (j - (n - 1) / 2) * width / n, [means[g].get(m, np.nan) for m in methods], width / n, yerr=[sds[g].get(m, np.nan) for m in methods],
               color=colors[j], edgecolor="black", linewidth=0.4, hatch=(hatch[j] if hatch else None), capsize=1.5, error_kw={"elinewidth": 0.6}, label=labels[j] if labels else g)
    ax.set_xticks(x); ax.set_xticklabels([short(m) for m in methods], rotation=35, ha="right")

def save(fig, name):
    fig.savefig(os.path.join(FD, name + ".pdf"), bbox_inches="tight", pad_inches=0.02); fig.savefig(os.path.join(FD, name + ".png"), dpi=600, bbox_inches="tight", pad_inches=0.02); plt.close(fig)

def fig5(D):
    fig = plt.figure(figsize=(W, 80 * MM)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.75, wspace=0.42)
    ax = fig.add_subplot(gs[0, 0]); q = D[(D.exp == "P-variant") & (D.dataset == "D1")]
    if len(q):
        meth = ["R0_lightgbm", "R0_early_fusion", "ANFL", "ANFL-no-variant-contrast", "ANFL-no-reliability"]
        a = ms(q, "f1_seen"); b = ms(q, "f1_unseen")
        bars(ax, meth, ["seen", "unseen"], {"seen": a[0], "unseen": b[0]}, {"seen": a[1], "unseen": b[1]}, [OI[1], OI[4]], labels=["seen clusters", "unseen clusters"])
        ax.set_ylabel("Family macro-F1"); ax.legend(frameon=False, loc="upper left", ncol=1, handlelength=1); ax.set_ylim(0, 1.3); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    letter(ax, "a")
    # (b) stream: clean (measured) top, poisoned (simulated) bottom
    sub = gs[0, 1:].subgridspec(1, 2, wspace=0.3); axc = fig.add_subplot(sub[0]); axp = fig.add_subplot(sub[1], sharey=axc)
    q = D[(D.exp == "P-stream") & (D.dataset == "D1")]
    for m in ["ANFL-frozen", "ANFL-adaptive", "R1_periodic_retrain", "R1_frozen_lightgbm", "R1_CADE_retrain", "R1_replay_continual", "R1_tent"]:
        g = q[q.method == m]
        if not len(g): continue
        P = np.array(g.per_window.tolist(), float); c, ls, mk = STY[m]
        axc.plot(np.arange(1, P.shape[1] + 1), P.mean(0), color=c, ls=ls, marker=mk, ms=2.5, label=short(m))
    led = os.path.join(R, "ledger_stream_d1_seed0.jsonl")
    if os.path.exists(led):
        ev = [json.loads(l)["event"]["payload"] for l in open(led)]
        for e in ev:
            axc.axvline(e["window"] + 1, color=OI[4] if e["rolled_back"] else "grey", lw=0.6, ls="--" if e["rolled_back"] else ":", zorder=0)
    axc.set_xlabel("Test week (time order)"); axc.set_ylabel("Macro-F1"); axc.set_ylim(0.45, 1.0); axc.legend(frameon=False, fontsize=5.5, ncol=2, loc="lower left", columnspacing=0.6, handlelength=1.8)
    letter(axc, "b")
    q = D[(D.exp == "P-poison") & (D.poison_weight == 0.7)] if "poison_weight" in D else D.iloc[:0]
    for m in ["ANFL-frozen", "ANFL-adaptive", "ANFL-adaptive-no-rollback"]:
        g = q[q.method == m]
        if not len(g): continue
        P = np.array(g.per_window.tolist(), float); c, _, mk = STY[m]
        axp.plot(np.arange(1, P.shape[1] + 1), P.mean(0), color=c, ls="--", marker=mk, mfc="white", ms=2.5, label=short(m) + " (simulated)")
    axp.axvspan(3, 8, color=OI[6], alpha=0.25, lw=0); axp.set_xlabel("Week (poisoned weeks shaded)"); axp.legend(frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    # (c) challenge recall + base-rate precision
    axr = fig.add_subplot(gs[1, 0]); axb = fig.add_subplot(gs[1, 1:])
    meth = ["R0_lightgbm", "R0_xgboost", "R0_best_single_view", "R0_early_fusion", "R0_late_fusion", "R0_attention_fusion", "ANFL"]
    q = D[(D.exp == "P-challenge") & (D.dataset == "D1")]
    if len(q):
        a = ms(q, "recall_at_val_fpr1"); bars(axr, meth, ["r"], {"r": a[0]}, {"r": a[1]}, [OI[2]]); axr.set_ylabel("Challenge recall at val. FPR 1%"); axr.legend().remove()
    letter(axr, "c")
    q = D[(D.exp == "P-temporal") & D.dataset.isin(["D1", "D3"])]
    if len(q):
        x = np.arange(len(meth)); k = 0
        for j, (ds, pi) in enumerate([(d, p) for d in ("D1", "D3") for p in (0.01, 0.05, 0.10)]):
            g = q[q.dataset == ds]; a = g.groupby("method")[f"prec_base_{pi}"].agg(["mean", "std"])
            axb.bar(x + (j - 2.5) * 0.13, [a["mean"].get(m, np.nan) for m in meth], 0.13, yerr=[a["std"].get(m, np.nan) for m in meth], color=[OI[1], OI[0], OI[5]][j % 3],
                    hatch=None if ds == "D1" else "///", edgecolor="black", lw=0.3, capsize=1, error_kw={"elinewidth": 0.5}, label=f"{'EMBER2024' if ds == 'D1' else 'Quo Vadis'}, π = {int(pi * 100)}%")
        axb.set_xticks(x); axb.set_xticklabels([short(m) for m in meth], rotation=35, ha="right"); axb.set_ylabel("Precision at base rate π"); axb.set_ylim(0, 1)
        axb.legend(frameon=False, ncol=3, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "Fig5_cross_variant_detection")

def fig6(D):
    fig = plt.figure(figsize=(W, 50 * MM)); gs = fig.add_gridspec(1, 3, wspace=0.42, left=0.07, right=0.99, bottom=0.3, top=0.88)
    ax = fig.add_subplot(gs[0, 0]); meth = ["ANFL", "ANFL-no-cross-view-edges", "ANFL-no-corroboration-training", "R_cooccurrence_PMI", "R_rule_based", "R_random"]
    q = D[D.exp == "D2-correlation"]
    if len(q):
        a = ms(q, "link_auroc_pergraph_mean"); bars(ax, meth, ["x"], {"x": a[0]}, {"x": a[1]}, [OI[3]]); ax.legend().remove(); ax.set_ylabel("Link AUROC (G-b)"); ax.set_ylim(0.3, 1)
    letter(ax, "a", x=-0.25)
    ax2 = fig.add_subplot(gs[0, 1]); q = D[D.exp == "D2-chains"]; meth2 = ["ANFL", "ANFL-no-chain-ranking", "ANFL-no-cross-view-edges", "R_cooccurrence_PMI", "R_rule_based", "R_random"]
    if len(q):
        m_, s_ = {}, {}
        for k in (1, 5, 10): a = ms(q, f"chain_prec_at_{k}"); m_[k], s_[k] = a[0], a[1]
        bars(ax2, meth2, [1, 5, 10], m_, s_, [OI[0], OI[1], OI[2]], labels=["k = 1", "k = 5", "k = 10"]); ax2.set_ylabel("Chain precision@k"); ax2.legend(frameon=False, fontsize=6)
    letter(ax2, "b", x=-0.25)
    ax4 = fig.add_subplot(gs[0, 2]); q = D[D.exp == "D2-variant-linking"]; meth4 = ["ANFL-chain-linking", "ANFL-graph-embedding", "R_static-feature-clustering", "R_evidence-count-clustering"]
    if len(q):
        a = ms(q, "ari"); b = ms(q, "map"); bars(ax4, meth4, ["ARI", "mAP"], {"ARI": a[0], "mAP": b[0]}, {"ARI": a[1], "mAP": b[1]}, [OI[5], OI[2]]); ax4.legend(frameon=False, ncol=2, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.2)); ax4.set_ylabel("Score")
    letter(ax4, "c", x=-0.25)
    save(fig, "Fig6_correlation_linking")

def fig7(D):
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(W, 64 * MM)); gs = fig.add_gridspec(1, 4, wspace=0.55, left=0.06, right=0.995, bottom=0.42, top=0.9)
    ax = fig.add_subplot(gs[0, 0])
    meth = ["ANFL", "ANFL-no-reliability-weighting", "R2_attention", "R2_GNNExplainer", "R2_KernelSHAP", "R_random"]
    if "subset" in D:
        m_, s_ = {}, {}
        for sub in ("obf_entropy", "non_obf_entropy"):
            g = D[(D.exp == "D2-localisation") & (D.subset == sub)]; a = ms(g, "p_at_5"); m_[sub], s_[sub] = a[0], a[1]
        bars(ax, meth[:3] + meth[5:], ["obf_entropy", "non_obf_entropy"], m_, s_, [OI[4], OI[1]], labels=["obfuscated (entropy tag)", "not obfuscated"])
        ax.set_ylabel("Precision@5 (marked)"); ax.legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.42)); ax.set_ylim(0, 1)
    letter(ax, "a", x=-0.3)
    ax2 = fig.add_subplot(gs[0, 1])
    if "alpha" in D:
        q = D[(D.exp == "D2-conformal") & (D.method == "ANFL-conformal") & (D.subset == "all")]
        for (st, cr), c, ls in ((("in-period", "any-region"), OI[3], "-"), (("under-drift", "any-region"), OI[0], "--"), (("in-period", "all-regions"), OI[2], "-."), (("under-drift", "all-regions"), OI[5], ":")):
            g = q[(q.setting == st) & (q.criterion == cr)].groupby("alpha")
            m = g.coverage.mean(); s = g.coverage.std(ddof=1); sz = g.mean_set_fraction.mean()
            ax2.errorbar(1 - m.index, m.values, yerr=s.values, color=c, ls=ls, marker="o", ms=2.5, capsize=1.5, label=f"{st}, {cr}\n(set {', '.join(f'{v:.2f}' for v in sz.values)})")
        ax2.plot([0.75, 1], [0.75, 1], color="grey", lw=0.6); ax2.set_xlabel("Nominal coverage 1 − α"); ax2.set_ylabel("Empirical coverage")
        ax2.legend(frameon=False, fontsize=5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.3), columnspacing=0.8, handlelength=1.6)
    letter(ax2, "b", x=-0.3)
    ax3 = fig.add_subplot(gs[0, 2]); cv = os.path.join(R, "d2_faithfulness_curves_seed0.json")
    if os.path.exists(cv):
        C = json.load(open(cv)); fr = np.linspace(0, 1, 11); hs = []
        for j, m in enumerate(["ANFL", "R2_attention", "R2_GNNExplainer", "R2_KernelSHAP", "R_random"]):
            if m not in C: continue
            c = [OI[3], OI[0], OI[2], OI[5], OI[7]][j]
            ax3.plot(fr, C[m]["deletion"], color=c, ls="-"); ax3.plot(fr, C[m]["insertion"], color=c, ls="--"); hs.append(Line2D([], [], color=c, label=short(m)))
        hs += [Line2D([], [], color="grey", ls="-", label="deletion"), Line2D([], [], color="grey", ls="--", label="insertion")]
        ax3.set_xlabel("Fraction of API windows\nremoved / inserted"); ax3.set_ylabel("p(predicted family)")
        ax3.legend(handles=hs, frameon=False, fontsize=5.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.36), columnspacing=0.8, handlelength=1.6)
    letter(ax3, "c", x=-0.3)
    ax4 = fig.add_subplot(gs[0, 3]); q = D[D.exp == "P-tamper"]
    if len(q):
        q = q[q.method == "ANFL-ledger"]; a = q.groupby("tamper")[["detection_rate", "localisation_rate"]].mean(); x = np.arange(len(a))
        ax4.bar(x - 0.2, a.detection_rate, 0.4, color=OI[3], hatch="///", edgecolor="black", lw=0.4, label="detected (simulated)")
        ax4.bar(x + 0.2, a.localisation_rate, 0.4, color=OI[1], hatch="\\\\\\", edgecolor="black", lw=0.4, label="first altered entry\nlocated (simulated)")
        ax4.set_xticks(x); ax4.set_xticklabels([t.replace("-", " ") for t in a.index], rotation=35, ha="right", fontsize=6); ax4.set_ylabel("Rate over trials"); ax4.set_ylim(0, 1.05)
        o = D[D.exp == "ledger-overhead"]; rp = D[D.exp == "ledger-replay"]
        txt = f"append {o.append_ms_mean.mean():.3f} ms,\n{o.bytes_per_entry.mean():.0f} B/entry (measured)"
        if len(rp): txt += f"\nreplay: {int(rp.n_entries.iloc[0])} entries,\nintact = {bool(rp.intact.iloc[0])}"
        ax4.legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.62), ncol=1, title=txt, title_fontsize=5.5)
    letter(ax4, "d", x=-0.3)
    save(fig, "Fig7_localization_coverage_ledger")

def fig8(D):
    fig = plt.figure(figsize=(W, 140 * MM)); gs = fig.add_gridspec(3, 3, hspace=0.8, wspace=0.4)
    q = D[D.exp == "sens-loss-weights"]
    for j, (p, other, fixed) in enumerate((("lam_var", "lam_nce", 0.05), ("lam_nce", "lam_var", 0.1))):
        ax = fig.add_subplot(gs[0, j])
        if len(q):
            g = q[q[other] == fixed].groupby(p)
            for met, c, ls in (("auroc", OI[3], "-"), ("attribution_macro_f1", OI[0], "--")):
                ax.errorbar(g[met].mean().index, g[met].mean(), yerr=g[met].std(ddof=1), color=c, ls=ls, marker="o", ms=2.5, capsize=1.5, label="detection AUROC" if met == "auroc" else "family macro-F1")
            ax.set_xlabel({"lam_var": "λ_var (variant contrast)", "lam_nce": "λ_nce (cross-view InfoNCE)"}[p]); ax.legend(frameon=False, fontsize=6)
        if j == 0: ax.set_ylabel("EMBER2024 test"); letter(ax, "a")
    q = D[D.exp == "sens-adaptation"]
    for j, (p, lab) in enumerate((("eta", "Adaptation rate η"), ("nref", "Drift-test reference size"), ("alpha", "Drift threshold α"))):
        ax = fig.add_subplot(gs[1, j])
        if len(q):
            g = q[q.param == p].groupby("value")
            ax.errorbar(g.clean_mean_macro_f1.mean().index, g.clean_mean_macro_f1.mean(), yerr=g.clean_mean_macro_f1.std(ddof=1), color=OI[3], marker="o", ms=2.5, capsize=1.5, label="clean stream (measured)")
            ax.errorbar(g.poisoned_final_clean_macro_f1.mean().index, g.poisoned_final_clean_macro_f1.mean(), yerr=g.poisoned_final_clean_macro_f1.std(ddof=1), color=OI[4], ls="--", marker="o", mfc="white", ms=2.5, capsize=1.5, label="after poisoned stream (simulated)")
            vals = sorted(g.groups.keys())
            if p != "nref":
                ax.set_xscale("log"); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xticks(vals); ax.set_xticklabels([f"{v:g}" for v in vals], rotation=30)
            ax.set_xlabel(lab)
            if j == 0: ax.legend(frameon=False, fontsize=5.5, loc="upper left")
        if j == 0: ax.set_ylabel("Macro-F1"); letter(ax, "b")
    ax = fig.add_subplot(gs[2, 0]); q = D[D.exp == "sens-graph-depth"]
    if len(q):
        g = q.groupby("layers")
        for met, c, ls, lab in (("link_auroc_pergraph_mean", OI[3], "-", "link AUROC"), ("chain_prec_at_5", OI[0], "--", "chain P@5"), ("attribution_macro_f1", OI[2], "-.", "family macro-F1")):
            ax.errorbar(g[met].mean().index, g[met].mean(), yerr=g[met].std(ddof=1), color=c, ls=ls, marker="o", ms=2.5, capsize=1.5, label=lab)
        ax.set_xlabel("Graph depth (layers)"); ax.set_xticks([1, 2, 3]); ax.legend(frameon=False, fontsize=6, loc="center", bbox_to_anchor=(0.5, 0.68)); ax.set_ylabel("WinMET test")
    letter(ax, "c")
    ax = fig.add_subplot(gs[2, 1]); q = D[D.exp == "sens-calibration"]
    if len(q):
        for a_, c, ls in ((0.05, OI[3], "-"), (0.1, OI[0], "--"), (0.2, OI[2], "-.")):
            g = q[q.alpha == a_].groupby("n_cal").coverage_mean; ax.errorbar(g.mean().index, g.mean(), yerr=g.std(ddof=1), color=c, ls=ls, marker="o", ms=2.5, capsize=1.5, label=f"α = {a_}")
            ax.axhline(1 - a_, color=c, lw=0.5, ls=":")
        ax.set_xscale("log"); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xticks([25, 50, 100, 200, 400]); ax.set_xticklabels(["25", "50", "100", "200", "400"])
        ax.set_xlabel("Calibration size n"); ax.set_ylabel("Coverage (any region)"); ax.legend(frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, "Fig8_sensitivity")

if __name__ == "__main__":
    D = df_all()
    for f in (fig5,):
        try: f(D); print(f.__name__, "ok")
        except Exception as e: print(f.__name__, "failed:", repr(e))
