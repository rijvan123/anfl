"""ANFL: An Adaptive Neuro-Forensic Learning Framework for Cross-Variant Malware Detection, Behavioural Evidence Correlation, and Intelligent Localization of Obfuscated Cyber Threats
Manuscript submitted to the International Journal of Machine Learning and Cybernetics (Springer).
Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP,
Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com; GitHub/Zenodo: rijvan123).
Copyright (c) 2026 Rijvan Beg. Licence: MIT (see LICENSE). Repository: https://github.com/rijvan123/anfl

ANFL diagrams (Figs. 1-4). Matplotlib only; output: vector PDF + 600 dpi PNG at 174 mm width."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # helpers next to this script
sys.path.insert(1, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments"))  # shared helpers
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import sys, os

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
MM = 1 / 25.4
W = 160 * MM
OI = dict(orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442",
          blue="#0072B2", verm="#D55E00", purple="#CC79A7", black="#000000", grey="#999999")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                     "svg.fonttype": "none", "lines.linewidth": 0.8, "hatch.linewidth": 0.5})

def light(c, a=0.25):
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(c); return (1 - a * (1 - r), 1 - a * (1 - g), 1 - a * (1 - b))

def box(ax, x, y, w, h, text, c=OI["blue"], ls="-", lw=0.8, fs=8, hatch=None, bold=False, fill=0.22, ha="center"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", linewidth=lw,
                       edgecolor=c, facecolor=light(c, fill), linestyle=ls, hatch=hatch)
    ax.add_patch(p)
    tx = x + w / 2 if ha == "center" else x + 0.008
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, fontweight="bold" if bold else "normal", wrap=True)
    return (x, y, w, h)

def arrow(ax, p, q, c="black", ls="-", lw=0.8, label=None, rad=0.0, fs=8, lpos=0.5, loff=(0, 0.012)):
    a = FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=c, linewidth=lw, linestyle=ls,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1)
    ax.add_patch(a)
    if label:
        mx = p[0] + (q[0] - p[0]) * lpos + loff[0]; my = p[1] + (q[1] - p[1]) * lpos + loff[1]
        ax.text(mx, my, label, fontsize=fs, ha="center", va="bottom", color=c,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))

def R(b): return (b[0] + b[2], b[1] + b[3] / 2)
def L(b): return (b[0], b[1] + b[3] / 2)
def T(b): return (b[0] + b[2] / 2, b[1] + b[3])
def B(b): return (b[0] + b[2] / 2, b[1])

def panel(ax, s, x=0.0, y=1.0):
    ax.text(x, y, s, fontsize=10, fontweight="bold", ha="left", va="top")

def new(hmm):
    fig = plt.figure(figsize=(W, hmm * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    return fig, ax

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf")); fig.savefig(os.path.join(OUT, name + ".png"), dpi=600); plt.close(fig)

# ---------------- Fig. 1 ----------------
def fig1():
    fig, ax = new(122)
    panel(ax, "a", 0.005, 0.995)
    ax.text(0.17, 0.955, "Variants over time", ha="center", fontweight="bold")
    for i, (l, h) in enumerate([("build t₁\noriginal", None), ("build t₂\nrepacked", "////"), ("build t₃\nobfuscated", "xxxx")]):
        box(ax, 0.015 + i * 0.11, 0.78, 0.10, 0.12, l, c=OI["verm"], hatch=h)
    arrow(ax, (0.02, 0.755), (0.30, 0.755), c=OI["grey"], lw=0.5); ax.text(0.305, 0.755, "time", va="center", color=OI["grey"])
    box(ax, 0.07, 0.60, 0.20, 0.09, "frozen detector\n(trained on t₁)", c=OI["grey"])
    ax.text(0.17, 0.712, "✓ t₁   ✗ t₂, t₃", ha="center", color=OI["verm"])
    ax.text(0.515, 0.955, "Scattered evidence", ha="center", fontweight="bold")
    box(ax, 0.37, 0.80, 0.14, 0.10, "static:\ncapability", c=OI["blue"])
    box(ax, 0.52, 0.80, 0.14, 0.10, "dynamic:\nAPI calls", c=OI["green"])
    box(ax, 0.37, 0.69, 0.14, 0.09, "signature", c=OI["purple"])
    box(ax, 0.52, 0.69, 0.14, 0.09, "memory\nartefact", c=OI["orange"])
    ax.text(0.515, 0.62, "analysed separately;\ncorroboration unknown", ha="center", va="center", style="italic")
    ax.text(0.845, 0.955, "No evidence location", ha="center", fontweight="bold")
    box(ax, 0.70, 0.78, 0.10, 0.12, "packed\nsample", c=OI["verm"], hatch="////")
    arrow(ax, (0.80, 0.84), (0.84, 0.84))
    box(ax, 0.84, 0.78, 0.145, 0.12, "“malicious”\nscore 0.97", c=OI["grey"])
    ax.text(0.845, 0.66, "where is the evidence?\nhow reliable is it?", ha="center", va="center", style="italic")
    ax.plot([0.01, 0.99], [0.565, 0.565], color=OI["grey"], lw=0.5, ls=(0, (2, 2)))
    panel(ax, "b", 0.005, 0.55)
    y = 0.27; h = 0.17
    steps = [("views\nV1–V4 (V5)", OI["blue"]), ("forensic\nreliability ρᵥ", OI["orange"]),
             ("invariant\nencoder +\nadaptive\nprototypes", OI["green"]), ("verdict and\nfamily", OI["grey"]),
             ("evidence\ngraph →\nranked ATT&CK\nchains", OI["purple"]), ("conformal\nevidence\nregions", OI["verm"])]
    bw = 0.14; gap = (0.98 - 0.02 - 6 * bw) / 5; boxes = []
    for i, (t, c) in enumerate(steps):
        boxes.append(box(ax, 0.02 + i * (bw + gap), y, bw, h, t, c=c))
    for p_, q_ in zip(boxes[:-1], boxes[1:]):
        arrow(ax, R(p_), L(q_))
    box(ax, 0.08, 0.02, 0.84, 0.11, "hash-chained ledger and forensic report\n(inputs · adaptation steps · model versions · chains · evidence sets)", c=OI["black"], fill=0.06)
    for b_ in boxes:
        x = min(max(B(b_)[0], 0.10), 0.90)
        arrow(ax, B(b_), (x, 0.13), c=OI["grey"], lw=0.5)
    arrow(ax, (boxes[3][0] + bw * 0.5, y + h), (boxes[2][0] + bw * 0.5, y + h), c=OI["green"], ls=(0, (1, 1.5)), rad=0.5)
    ax.text((boxes[2][0] + boxes[3][0] + bw) / 2, y + h + 0.085, "drift trigger: adapt or roll back", ha="center", color=OI["green"])
    ax.text(boxes[4][0] + bw / 2, y - 0.04, "variant links", ha="center", color=OI["purple"])
    ax.text(boxes[5][0] + bw / 2, y - 0.04, "coverage ≥ 1−α", ha="center", color=OI["verm"])
    save(fig, "Fig1_problems_and_ANFL_loop")

# ---------------- Fig. 2 ----------------

import json as _json
_NUM = _json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "citation_order.json")))["number"]

def _remap(cell):
    """Map provisional S1 numbers (r-keys) to final numbers in order of first citation; compress runs."""
    if not cell or not cell[0].isdigit():
        return cell
    suffix = ""
    if "(" in cell:
        cell, suffix = cell.split("(", 1)[0], " (" + cell.split("(", 1)[1]
    ns = []
    for tok in cell.split():
        if "–" in tok:
            a, b = tok.split("–"); ns += list(range(int(a), int(b) + 1))
        else:
            ns.append(int(tok))
    fin = sorted(_NUM[f"r{n}"] for n in ns)
    out, i = [], 0
    while i < len(fin):
        j = i
        while j + 1 < len(fin) and fin[j + 1] == fin[j] + 1:
            j += 1
        out.append(str(fin[i]) if j - i < 2 else f"{fin[i]}–{fin[j]}")
        if 0 < j - i < 2:
            out += [str(x) for x in fin[i + 1:j + 1]]
        i = j + 1
    return " ".join(out) + suffix

def fig2():
    fig, ax = new(92)
    dims = ["Views", "Variant\nhandling", "Adaptation", "Evidence\ncorrelation", "Localization", "Forensic\nsupport"]
    levels = [["single view", "several views, separate", "same-sample fused"],
              ["random split", "temporal split", "variant-disjoint + temporal"],
              ["none (frozen)", "labelled retraining", "label-free, gated, rollback"],
              ["none", "rules / co-occurrence", "learned graph + chains"],
              ["none", "post hoc, no guarantee", "ground-truth coverage"],
              ["none", "custody / reliability", "ledger + model versions"]]
    cells = {0: ["8 13 15 16 30 31 32 33", "9 10 25 26 29", "1 4 11 12"],
             1: ["8 9 12 29 32 33", "1 4 6 7 14 15 19–23", ""],
             2: ["4 9 26 30", "13 14 15 18 21 24", "16 17 44 (partial)"],
             3: ["4 9 15 16", "26 27 28 30", ""],
             4: ["14 15 16", "19 32–38", "39 40 (partial)"],
             5: ["most works", "41 42 43", ""]}
    cells = {i: [_remap(c) for c in row] for i, row in cells.items()}
    x0, cw0 = 0.01, 0.15; cw = (0.99 - x0 - cw0) / 3; top = 0.92; rh = 0.135
    ax.text(x0 + cw0 + cw * 0.5, 0.965, "weaker", ha="center", va="center", color=OI["grey"])
    ax.text(x0 + cw0 + cw * 2.5, 0.965, "stronger", ha="center", va="center", color=OI["grey"])
    arrow(ax, (x0 + cw0 + cw * 0.75, 0.965), (x0 + cw0 + cw * 2.25, 0.965), c=OI["grey"], lw=0.5)
    for i, dname in enumerate(dims):
        y = top - (i + 1) * rh
        ax.add_patch(Rectangle((x0, y), cw0, rh, fc="#EEEEEE", ec="black", lw=0.5))
        ax.text(x0 + 0.008, y + rh / 2, dname, va="center", fontweight="bold")
        for j in range(3):
            xx = x0 + cw0 + j * cw
            if j == 2:
                ax.add_patch(Rectangle((xx, y), cw, rh, fc=light(OI["orange"], 0.30), ec=light(OI["verm"], 0.45), lw=0, hatch="//"))
                ax.add_patch(Rectangle((xx, y), cw, rh, fc="none", ec=OI["verm"], lw=1.2))
                ax.text(xx + cw - 0.008, y + 0.02, "ANFL", fontweight="bold", ha="right", va="bottom", color=OI["verm"],
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
            else:
                ax.add_patch(Rectangle((xx, y), cw, rh, fc="white", ec="black", lw=0.5))
            ax.text(xx + 0.008, y + rh - 0.02, levels[i][j], va="top", style="italic", bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
            if cells[i][j]:
                ax.text(xx + 0.008, y + 0.02, cells[i][j], va="bottom", color=OI["blue"], bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    ax.text(x0, 0.03, "Numbers are reference numbers. Hatched column: ANFL; no prior work fills it in all six rows.", va="bottom")
    save(fig, "Fig2_taxonomy_and_gap")

# ---------------- Fig. 3 ----------------
def fig3():
    fig, ax = new(128)
    panel(ax, "a", 0.005, 0.995)
    # trust zones
    zones = [("acquisition", 0.02), ("evidence store", 0.27), ("model", 0.52), ("report", 0.77)]
    for name, x in zones:
        ax.add_patch(Rectangle((x, 0.60), 0.21, 0.30, fc="white", ec="black", lw=0.5))
        ax.text(x + 0.105, 0.875, name, ha="center", fontsize=8, fontweight="bold")
    for k, x in enumerate([0.25, 0.50, 0.75]):
        ax.plot([x, x], [0.58, 0.92], color=OI["verm"], lw=1.0, ls=(0, (4, 2)))
        ax.text(x, 0.93, f"TB{k+1}", ha="center", fontsize=8, color=OI["verm"], fontweight="bold")
    box(ax, 0.035, 0.66, 0.18, 0.16, "files → feature\nrecords, reports\n(no binaries kept)", c=OI["blue"], fs=8)
    box(ax, 0.285, 0.66, 0.18, 0.16, "hashed view records\n(SHA-256 at intake)", c=OI["blue"], fs=8)
    box(ax, 0.535, 0.66, 0.18, 0.16, "encoders,\nprototypes, graph\nnetwork, threshold", c=OI["green"], fs=8)
    box(ax, 0.785, 0.66, 0.18, 0.16, "verdict, chains,\nevidence set,\nledger head", c=OI["black"], fs=8, fill=0.06)
    adv = [("A1 variant producer,\nobfuscator: T1027,\nT1027.002, T1036,\nT1070.006, T1553.002", 0.02, "-", 0.125),
           ("A2 stream poisoner\n(adaptation input)", 0.53, (0, (3, 2)), 0.625),
           ("A3 evidence tamperer\n(after acquisition)", 0.30, (0, (3, 2)), 0.375),
           ("A4 disputing party\n(review / court)", 0.77, "-", 0.875)]
    for t, x, ls, tx in adv:
        b_ = box(ax, x, 0.415, 0.21, 0.155, t, c=OI["verm"], ls=ls, fs=8, fill=0.12)
        arrow(ax, T(b_), (tx, 0.66), c=OI["verm"], lw=0.7, ls=ls)
    ax.plot([0.02, 0.06], [0.39, 0.39], color=OI["verm"], lw=0.8); ax.text(0.065, 0.39, "observed in data", va="center", fontsize=8)
    ax.plot([0.22, 0.26], [0.39, 0.39], color=OI["verm"], lw=0.8, ls=(0, (3, 2))); ax.text(0.265, 0.39, "simulated in evaluation", va="center", fontsize=8)
    ax.plot([0.01, 0.99], [0.37, 0.37], color=OI["grey"], lw=0.5, ls=(0, (2, 2)))
    panel(ax, "b", 0.005, 0.355)
    layers = [("L1 evidence\nintake,\nhashing", OI["blue"]), ("L2 view\nencoders,\nreliability", OI["orange"]),
              ("L3 invariant\nlearning,\nadaptive\nprototypes", OI["green"]), ("L4 evidence\ngraph,\ncorrelation", OI["purple"]),
              ("L5 detection,\nchains,\nlocalization", OI["verm"]), ("L6 ledger,\nforensic\nreport", OI["black"])]
    bw = 0.145; gap = (0.98 - 0.02 - 6 * bw) / 5; bs = []
    for i, (t, c) in enumerate(layers):
        bs.append(box(ax, 0.02 + i * (bw + gap), 0.11, bw, 0.20, t, c=c, fs=8, fill=0.06 if c == OI["black"] else 0.22))
    for a, b_ in zip(bs[:-1], bs[1:]):
        arrow(ax, R(a), L(b_))
    arrow(ax, (bs[4][0] + bw / 2, 0.11), (bs[2][0] + bw / 2, 0.11), c=OI["green"], ls=(0, (1, 1.5)), rad=-0.25)
    ax.text(0.02, 0.03, "dotted: adaptation feedback (drift trigger, rollback)", ha="left", fontsize=8, color=OI["green"])
    save(fig, "Fig3_threat_model_and_architecture")

# ---------------- Fig. 4 ----------------
def fig4():
    fig, ax = new(150)
    panel(ax, "a", 0.005, 0.995)
    # row 1: views -> encoders -> fusion -> z -> prototypes
    yv = [0.88, 0.81, 0.74, 0.67]; cols = [OI["blue"], OI["sky"], OI["purple"], OI["green"]]
    names = ["x⁽¹⁾ static", "x⁽²⁾ bytes", "x⁽³⁾ capa", "x⁽⁴⁾ dynamic"]
    enc = []
    for y, c, n in zip(yv, cols, names):
        v = box(ax, 0.02, y, 0.11, 0.055, n, c=c, fs=8)
        e = box(ax, 0.17, y, 0.08, 0.055, "fᵥ → hᵥ", c=c, fs=8)
        arrow(ax, R(v), L(e)); enc.append(e)
    rel = box(ax, 0.16, 0.575, 0.10, 0.075, "ιᵥ → ρᵥ\nEq. (2)", c=OI["orange"], fs=8)
    fus = box(ax, 0.30, 0.72, 0.10, 0.12, "reliability-\nweighted\nfusion  z", c=OI["orange"], fs=8)
    for e in enc: arrow(ax, R(e), L(fus), lw=0.6)
    arrow(ax, R(rel), (0.35, 0.72), c=OI["orange"], ls=(0, (1, 1.2)))
    ax.text(0.35, 0.85, "Eq. (3)", fontsize=8, ha="center")
    loss = box(ax, 0.45, 0.80, 0.17, 0.10, "ℒcls + λ₁ℒcv + λ₂ℒvc\nEqs. (4)–(6)", c=OI["grey"], fs=8)
    proto = box(ax, 0.45, 0.64, 0.17, 0.11, "prototypes μ_c,\np(c | z)\nEq. (7)", c=OI["green"], fs=8)
    arrow(ax, R(fus), L(loss)); arrow(ax, R(fus), L(proto))
    adapt = box(ax, 0.66, 0.62, 0.17, 0.15, "drift MMD² →\nupdate μ_c or\nroll back\nEqs. (8)–(9)", c=OI["green"], fs=8)
    arrow(ax, R(proto), L(adapt))
    det = box(ax, 0.86, 0.64, 0.12, 0.11, "verdict,\nfamily", c=OI["grey"], fs=8)
    arrow(ax, R(adapt), L(det))
    # row 2: graph
    g = box(ax, 0.02, 0.47, 0.20, 0.09, "evidence graph G\n(≤ 512 nodes, 7 types)", c=OI["purple"], fs=8)
    mp = box(ax, 0.27, 0.47, 0.17, 0.09, "message passing\nEq. (10)", c=OI["purple"], fs=8)
    cs = box(ax, 0.49, 0.47, 0.17, 0.09, "corroboration s(u,w)\nEq. (11)", c=OI["purple"], fs=8)
    ch = box(ax, 0.71, 0.47, 0.27, 0.09, "top-k ATT&CK evidence chains,\nvariant links  Eq. (12)", c=OI["purple"], fs=8)
    arrow(ax, R(g), L(mp)); arrow(ax, R(mp), L(cs)); arrow(ax, R(cs), L(ch))
    # row 3: localization
    lm = box(ax, 0.27, 0.34, 0.22, 0.10, "relevance e(r) = IG × ρ\nEq. (13)", c=OI["verm"], fs=8)
    cf = box(ax, 0.54, 0.34, 0.22, 0.10, "Γ(x) = {r : e(r) ≥ q̂}\nEq. (14)", c=OI["verm"], fs=8)
    lg = box(ax, 0.80, 0.34, 0.18, 0.10, "ledger  Eq. (15)", c=OI["black"], fs=8, fill=0.06)
    arrow(ax, (0.155, 0.47), (0.27, 0.39), lw=0.6); arrow(ax, R(lm), L(cf)); arrow(ax, R(cf), L(lg))
    ax.plot([0.01, 0.99], [0.325, 0.325], color=OI["grey"], lw=0.5, ls=(0, (2, 2)))
    panel(ax, "b", 0.005, 0.315)
    seq = ["new\nsample", "hash →\nledger", "views,\nindicators", "reliability,\nverdict", "drift\ntest", "evidence\ngraph", "chains", "locali-\nzation", "report →\nledger"]
    cols2 = [OI["grey"], OI["black"], OI["blue"], OI["orange"], OI["green"], OI["purple"], OI["purple"], OI["verm"], OI["black"]]
    bw = 0.092; gap = (0.98 - 0.02 - 9 * bw) / 8; bs = []
    for i, (t, c) in enumerate(zip(seq, cols2)):
        bs.append(box(ax, 0.02 + i * (bw + gap), 0.17, bw, 0.09, t, c=c, fs=8, fill=0.06 if c == OI["black"] else 0.22))
    for a, b_ in zip(bs[:-1], bs[1:]): arrow(ax, R(a), L(b_), lw=0.7)
    ad = box(ax, bs[4][0] - 0.07, 0.02, 0.23, 0.10, "alarm: adapt, then\nrollback check (ledgered)", c=OI["green"], fs=8, ls=(0, (1, 1.2)))
    arrow(ax, B(bs[4]), T(ad), c=OI["green"])
    ax.text(0.02, 0.07, "every step writes\nto the ledger", fontsize=8, color=OI["black"], style="italic")
    save(fig, "Fig4_internal_working_and_flow")

for f in (fig2,): f()
print("done")
