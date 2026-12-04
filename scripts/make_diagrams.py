"""Render the workflow, evaluation-protocol and system-context diagrams.\n\n    python scripts/make_diagrams.py\n\nWrites PNG (README) and PDF (paper) versions to docs/images/. Colours follow the notebook's\nfigure style (notebook section 1.4) so the diagrams sit naturally next to reports/figures/.\n"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREEN, PURPLE, AMBER = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#eda100"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "figure.facecolor": SURFACE,
                     "savefig.facecolor": SURFACE})


def tint(hex_colour: str, amount: float = 0.86) -> str:
    """Mix a colour with white (amount = share of white)."""
    r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
    mix = [round(c + (255 - c) * amount) for c in (r, g, b)]
    return "#" + "".join(f"{c:02x}" for c in mix)


def box(ax, x, y, w, h, text, colour, *, size=8.6, weight="normal", fill=None, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                linewidth=1.2, edgecolor=colour, facecolor=fill or tint(colour), linestyle=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, weight=weight,
            linespacing=1.35)


def arrow(ax, start, end, colour=INK_2, style="-|>", ls="-", rad=0.0, lw=1.2):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=11, color=colour, linewidth=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", (OUT / f"{name}.png").relative_to(OUT.parents[1]))


# ---------------------------------------------------------------------------------------------------------
# 1. Research workflow: the notebook's 20 sections grouped into six phases
# ---------------------------------------------------------------------------------------------------------
def workflow():
    phases = [
        ("Data", BLUE, ["§1  Environment & seed", "§2  Acquisition +\nSHA-256 provenance",
                        "§3  Cleaning &\nde-duplication", "§4  Exploratory\nanalysis"]),
        ("Features", PURPLE, ["§5  57 lexical features\non canonical URLs", "Univariate analysis\nCliff's δ · MI"]),
        ("Protocol", GREEN, ["§6  Domain-disjoint\n80/20 hold-out", "5-fold grouped CV\n(paired folds)"]),
        ("Modelling", AMBER, ["§7  8 learners +\n2 baselines", "§8  Randomised\ntuning",
                              "§9  Corrected t-tests +\npre-registered rule"]),
        ("Evaluation", ORANGE, ["§10  Test set, once\ncluster bootstrap CI", "§11  Thresholds &\ncalibration",
                                "§12  Leakage study", "§13  Robustness\n(www., case, slash)",
                                "§14  Out-of-source\nOpenPhish · Majestic"]),
        ("Analysis &\ndeployment", INK_2, ["§15  Interpretability", "§16  Ablation &\nlearning curve",
                                           "§17  Error analysis", "§18  Cost", "§19  Export + validate"]),
    ]
    col_w, gap, top, row_h, row_gap = 2.05, 0.38, 6.0, 0.78, 0.22
    width = len(phases) * col_w + (len(phases) - 1) * gap + 0.4
    fig, ax = canvas(width, 7.0)
    xs = []
    for i, (title, colour, steps) in enumerate(phases):
        x = 0.2 + i * (col_w + gap)
        xs.append(x)
        box(ax, x, top, col_w, 0.62, title, colour, size=9.6, weight="bold", fill=tint(colour, 0.7))
        for j, step in enumerate(steps):
            y = top - (j + 1) * (row_h + row_gap)
            box(ax, x + 0.08, y, col_w - 0.16, row_h, step, colour, size=7.9, fill="#ffffff")
            arrow(ax, (x + col_w / 2, y + row_h + row_gap), (x + col_w / 2, y + row_h), colour, lw=0.9)
        if i:
            arrow(ax, (xs[i - 1] + col_w, top + 0.31), (x, top + 0.31), INK_2, lw=1.4)
    ax.text(0.2, 6.82, "Research workflow of the study (notebook sections §1–§20)", fontsize=11, weight="bold",
            color=INK)
    ax.text(width - 0.2, 0.05, "§20  findings, limitations and threats to validity", ha="right", fontsize=8,
            color=INK_2, style="italic")
    save(fig, "workflow")


# ---------------------------------------------------------------------------------------------------------
# 2. Evaluation protocol: domain-disjoint split versus the leaky alternatives
# ---------------------------------------------------------------------------------------------------------
def protocol():
    fig, ax = canvas(11.6, 5.2)
    ax.text(0.2, 4.95, "Evaluation protocol: no registrable domain is shared between training and evaluation",
            fontsize=11, weight="bold", color=INK)

    box(ax, 0.2, 2.15, 2.0, 1.5, "Cleaned corpus\n11,203 URLs\n6,456 domains*\n49% phishing", BLUE, size=8.6)
    ax.text(1.2, 1.95, "*grouping key: registrable\ndomain (IP for IP hosts)", ha="center", va="top", fontsize=7,
            color=INK_2)

    box(ax, 3.2, 3.15, 2.6, 1.25, "Development set (80%)\n9,093 URLs · 5,168 domains", GREEN, size=8.6)
    box(ax, 3.2, 1.25, 2.6, 1.25, "Test set (20%)\n2,110 URLs · 1,288 domains\nused exactly once", ORANGE,
        size=8.6)
    arrow(ax, (2.2, 3.2), (3.2, 3.75), INK_2)
    arrow(ax, (2.2, 2.6), (3.2, 1.9), INK_2)
    ax.text(2.7, 2.9, "Stratified-\nGroupKFold\nby domain", ha="center", va="center", fontsize=6.8, color=INK_2)

    # five grouped folds
    for k in range(5):
        x = 6.5 + k * 0.62
        for r in range(5):
            colour = ORANGE if r == k else GREEN
            ax.add_patch(FancyBboxPatch((x, 3.95 - r * 0.2), 0.52, 0.14, boxstyle="round,pad=0,rounding_size=0.03",
                                        facecolor=tint(colour, 0.35 if r == k else 0.75), edgecolor="none"))
    ax.text(8.0, 4.25, "5-fold grouped CV · same folds for every model", ha="center", fontsize=8, color=INK)
    ax.text(8.0, 2.92, "comparison → tuning → 3×5 repeated CV\n→ corrected t-tests → selection rule",
            ha="center", va="top", fontsize=7.8, color=INK_2)
    arrow(ax, (5.8, 3.75), (6.45, 3.75), GREEN)

    box(ax, 6.5, 1.25, 3.0, 1.25, "Selected model, refit on the\ndevelopment set\n→ metrics + 95% cluster-bootstrap CI",
        ORANGE, size=8.2, fill="#ffffff")
    arrow(ax, (5.8, 1.87), (6.5, 1.87), ORANGE)
    arrow(ax, (8.0, 2.25), (8.0, 2.5), INK_2, style="<|-")

    box(ax, 10.0, 2.2, 1.45, 2.2, "Leakage study\n(§12)\n\nrandom 5-fold\nand official split\nshare ~49% of\ndomains →\nPR-AUC +0.03",
        PURPLE, size=7.5, ls="--")
    box(ax, 10.0, 0.35, 1.45, 1.45, "Out-of-source\nprobes (§14)\nOpenPhish ·\nMajestic", BLUE, size=7.5, ls="--")
    save(fig, "evaluation_protocol")


# ---------------------------------------------------------------------------------------------------------
# 3. System context: this repository and the ThreatLens AI application
# ---------------------------------------------------------------------------------------------------------
def system_context():
    fig, ax = canvas(11.0, 4.6)
    ax.set_ylim(-0.15, 4.6)
    ax.text(0.2, 4.35, "Where this repository fits: one feature extractor for training and serving", fontsize=11,
            weight="bold", color=INK)

    ax.add_patch(FancyBboxPatch((0.2, 0.3), 5.0, 3.7, boxstyle="round,pad=0,rounding_size=0.15", linewidth=1,
                                edgecolor=GRID, facecolor="#ffffff"))
    ax.text(0.4, 3.75, "Phishing-url-detection-ML  (this repository)", fontsize=9, weight="bold", color=INK)
    box(ax, 0.45, 2.55, 2.1, 0.95, "Public data\nHugging Face · OpenPhish\n· Majestic", BLUE, size=7.8)
    box(ax, 2.85, 2.55, 2.1, 0.95, "Research notebook\n§1–§20", AMBER, size=8.2)
    box(ax, 0.45, 0.6, 2.1, 1.3, "reports/  figures + tables\nartifacts/  model,\nmetadata, metrics, schema",
        ORANGE, size=7.6)
    box(ax, 2.85, 0.6, 2.1, 1.3, "threatlens_features/\nverbatim copy of the\nbackend modules", PURPLE, size=7.8)
    arrow(ax, (2.55, 3.02), (2.85, 3.02))
    arrow(ax, (3.9, 1.9), (3.9, 2.55), PURPLE)
    arrow(ax, (3.1, 2.55), (1.8, 1.9), ORANGE)

    ax.add_patch(FancyBboxPatch((6.3, 0.3), 4.5, 3.7, boxstyle="round,pad=0,rounding_size=0.15", linewidth=1,
                                edgecolor=GRID, facecolor="#ffffff"))
    ax.text(6.5, 3.75, "ThreatLens AI application", fontsize=9, weight="bold", color=INK)
    box(ax, 6.55, 2.55, 1.9, 0.95, "React SPA\n(user submits URL)", BLUE, size=7.8)
    box(ax, 8.7, 2.55, 1.9, 0.95, "FastAPI  /api/scan\nno network I/O\nto the URL", GREEN, size=7.6)
    box(ax, 6.55, 0.6, 1.9, 1.3, "app/services/\nfeature_extractor\nexplanation_service", PURPLE, size=7.6)
    box(ax, 8.7, 0.6, 1.9, 1.3, "backend/artifacts/\nvalidate_model.py\n(schema gate)", ORANGE, size=7.6)
    arrow(ax, (8.45, 3.02), (8.7, 3.02))
    arrow(ax, (7.5, 1.9), (8.85, 2.55), PURPLE, rad=-0.15)
    arrow(ax, (9.65, 1.9), (9.65, 2.55), ORANGE)

    # cross-repository links: vendored copy (between the panels) and export (routed below the panels)
    arrow(ax, (6.55, 1.25), (4.95, 1.25), PURPLE, ls="--")
    ax.text(5.75, 1.38, "verbatim copy", ha="center", va="bottom", fontsize=7, color=PURPLE)
    ax.text(5.75, 1.12, "byte-checked when\nTHREATLENS_BACKEND\nis set", ha="center", va="top", fontsize=6.3,
            color=PURPLE)
    ax.plot([1.5, 1.5, 9.65], [0.6, 0.05, 0.05], color=ORANGE, lw=1.2, ls="--")
    arrow(ax, (9.65, 0.05), (9.65, 0.6), ORANGE)
    ax.text(5.6, 0.1, "export + validate (§19)", ha="center", va="bottom", fontsize=7, color=ORANGE,
            bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none"))
    save(fig, "system_context")


if __name__ == "__main__":
    workflow()
    protocol()
    system_context()
