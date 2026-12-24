"""Figure 1 - research flow (JUTIF revision, round 1).

Run:  python figure1_research_flow.py
Out:  figure1_research_flow.png (600 dpi, 6.3 in wide = JUTIF text width)
Needs only matplotlib.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ---------- style ----------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral"],  # STIXGeneral ships with matplotlib
    "mathtext.fontset": "stix",
    "font.size": 8,
})
W, H = 6.3, 5.2                      # final size in inches
FILL, EDGE = "#DCE8F5", "#4A6C93"    # main boxes
TOP_FILL, TOP_EDGE = "#FFF4CF", "#B8962E"
SUP_FILL, SUP_EDGE = "#EFEFEF", "#7A7A7A"
TXT = "#1A1A1A"

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, title, body="", fill=FILL, edge=EDGE, ls="-", size=8):
    """Rounded box; (x, y) = lower-left corner, in inches."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fill, ec=edge, lw=0.9, ls=ls))
    txt = r"$\bf{" + title.replace(" ", r"\ ") + "}$" if title else ""
    if body:
        txt = txt + "\n" + body if txt else body
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=size,
            color=TXT, linespacing=1.25)
    return dict(l=x, r=x + w, b=y, t=y + h, cx=x + w / 2, cy=y + h / 2)


def arrow(p, q, label=None, label_xy=None, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9,
                                 color="#333333", shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text(*label_xy, label, fontsize=7, style="italic", ha="center", va="center",
                color="#333333", bbox=dict(fc="white", ec="none", pad=0.6))


def elbow(points, label=None, label_xy=None):
    """Polyline with an arrow head on the last segment."""
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color="#333333", lw=0.9, solid_capstyle="butt")
    arrow(points[-2], points[-1])
    if label:
        ax.text(*label_xy, label, fontsize=7, style="italic", ha="center", va="center",
                color="#333333", bbox=dict(fc="white", ec="none", pad=0.6))


# ---------- top bar: experimental control ----------
top = box(0.05, 4.72, W - 0.10, 0.42, "",
          "Experimental control: one thread (OMP, MKL, OpenBLAS = 1; threadpoolctl); "
          "five repeats per configuration, seeds 42 + r (r = 0–4)",
          fill=TOP_FILL, edge=TOP_EDGE)

# ---------- column 1: data ----------
c1x, c1w = 0.05, 1.85
acq = box(c1x, 3.62, c1w, 0.80, "Data acquisition",
          "1,000,000 eligibility statements,\nbalanced (500,000 per class)")
pre = box(c1x, 2.37, c1w, 1.02, "Preprocessing",
          "lowercasing; operators and numbers\nas placeholder tokens; NLTK stop\nwords removed, negations and\nconnectives kept")
par = box(c1x, 1.30, c1w, 0.80, "Data partitioning",
          "stratified 95:5 hold-out\n(seed 42)")

# ---------- column 2: split + features ----------
c2x, c2w = 2.20, 1.75
trn = box(c2x, 3.72, c2w, 0.60, "Training set", "950,000 records")
fe = box(c2x, 2.05, c2w, 1.35, "Feature engineering",
         "TF-IDF, (1,2)-grams,\nfitted on the training set only;\n539,214 features,\n99.993% sparse (CSR)")
tst = box(c2x, 1.10, c2w, 0.60, "Test set", "50,000 records")

# ---------- column 3: solvers + evaluation ----------
c3x, c3w = 4.25, 2.00
sol = box(c3x, 2.95, c3w, 1.55, "", "")
ax.text(sol["cx"], sol["t"] - 0.10,
        r"$\bf{Solver\ benchmark}$" + "\nlogistic regression ($\\ell_2$, balanced),\n"
        r"C $\in$ {5, 50, 60}; iteration limit 2,000," + "\n"
        r"tolerance 5 $\times$ 10$^{-5}$; input float64, float32" + "\n"
        "scikit-learn 1.6.1",
        ha="center", va="top", fontsize=8, color=TXT, linespacing=1.25)
sw, sg = 0.44, 0.07
sx0 = sol["cx"] - (4 * sw + 3 * sg) / 2
for i, name in enumerate(["SAGA", "SAG", "L-BFGS", "liblinear"]):
    box(sx0 + i * (sw + sg), sol["b"] + 0.10, sw, 0.30, "", name, fill="white", size=7)

ev = box(c3x, 1.17, c3w, 1.58, "Evaluation",
         "test set: accuracy, precision,\nrecall, F1-score\n"
         "fit: training time, iterations,\nrelative objective gap\n"
         "statistics: mean $\\pm$ SD of five repeats;\n"
         "$\\hat{p}$ and exact Mann-Whitney (Holm);\n"
         "bootstrap CI and McNemar for F1")
sup = box(c3x, 0.02, c3w, 1.05, "Supplementary analyses",
          "L-BFGS tolerance ladder, uncapped and\ncontinued runs, step size, float32 handling,\n"
          "peak memory, threads, preprocessing,\nduplicates, grouped split, C grid (Section 2.8)",
          fill=SUP_FILL, edge=SUP_EDGE, ls="--", size=7)

# ---------- arrows ----------
arrow((acq["cx"], top["b"]), (acq["cx"], acq["t"]))                 # control -> acquisition
arrow((acq["cx"], acq["b"]), (acq["cx"], pre["t"]))
arrow((pre["cx"], pre["b"]), (pre["cx"], par["t"]))
mid = (par["r"] + trn["l"]) / 2
elbow([(par["r"], par["cy"] + 0.15), (mid, par["cy"] + 0.15), (mid, trn["cy"]), (trn["l"], trn["cy"])])
elbow([(par["r"], par["cy"] - 0.15), (mid, par["cy"] - 0.15), (mid, tst["cy"]), (tst["l"], tst["cy"])])
arrow((trn["cx"], trn["b"]), (trn["cx"], fe["t"]), "fit", (trn["cx"] + 0.17, (trn["b"] + fe["t"]) / 2))
arrow((tst["cx"], tst["t"]), (tst["cx"], fe["b"]), "transform", (tst["cx"] + 0.33, (tst["t"] + fe["b"]) / 2))
mid2 = (fe["r"] + sol["l"]) / 2
elbow([(fe["r"], fe["cy"] + 0.35), (mid2, fe["cy"] + 0.35), (mid2, sol["cy"]), (sol["l"], sol["cy"])])
elbow([(fe["r"], fe["cy"] - 0.35), (mid2, fe["cy"] - 0.35), (mid2, ev["cy"]), (ev["l"], ev["cy"])])
arrow((sol["cx"], sol["b"]), (sol["cx"], ev["t"]))

fig.savefig("figure1_research_flow.png", dpi=600)
print("saved figure1_research_flow.png")
