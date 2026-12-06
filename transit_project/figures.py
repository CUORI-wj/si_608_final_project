"""Midpoint figures (static PNG for the PDF report)."""
import json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.stats import spearmanr

PROC, OUT = Path("data/processed"), Path("runs/midpoint/figures")
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, MUTED = "#0b0b0b", "#52514e", "#e4e3df", "#b9b8b2"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def fig_schematic():
    """State-graph schematic: W0 / onboard / W1 nodes for a two-ride trip."""
    fig, ax = plt.subplots(figsize=(7.2, 2.6)); ax.axis("off"); ax.grid(False)
    nodes = {"W0(A)": (0, 1), "O(p,1)": (1.6, 2), "O(p,2)": (3.2, 2), "W1(B)": (3.2, 0.9), "W1(C)": (4.8, 0.9),
             "O(q,1)": (4.8, 2), "O(q,2)": (6.4, 2), "W1(D)": (6.4, 0.2), "W0(B)": (2.0, 0.0)}
    col = {"W0": BLUE, "O(": ORANGE, "W1": AQUA}
    for n, (x, y) in nodes.items():
        c = col[n[:2]]
        ax.add_patch(FancyBboxPatch((x - 0.45, y - 0.2), 0.9, 0.4, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=c, lw=1.6))
        ax.text(x, y, n, ha="center", va="center", fontsize=8, color=INK)
    E = [("W0(A)", "O(p,1)", "wait 5"), ("O(p,1)", "O(p,2)", "ride t1"), ("O(p,2)", "W1(B)", "alight 0"),
         ("W1(B)", "W1(C)", "walk"), ("W1(C)", "O(q,1)", "wait 5 + penalty 5"), ("O(q,1)", "O(q,2)", "ride t2"),
         ("O(q,2)", "W1(D)", "alight 0"), ("W0(B)", "W1(B)", "no edge W0→W1 except via a ride")]
    for u, v, lab in E[:-1]:
        (x1, y1), (x2, y2) = nodes[u], nodes[v]
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1,
                                                            shrinkA=14, shrinkB=14))
        if abs(x1 - x2) < 1e-9:
            ax.text(x1 + 0.08, (y1 + y2) / 2, lab, ha="left", va="center", fontsize=7, color=INK2)
        else:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, lab, ha="center", fontsize=7, color=INK2)
    ax.text(2.0, -0.35, "W0(B): walking state before any boarding (not reachable from W1)", ha="center", fontsize=7, color=INK2)
    for i, (k, lab) in enumerate([(BLUE, "W0: not yet boarded"), (ORANGE, "O: on board pattern p at position i"),
                                  (AQUA, "W1: has boarded ≥1 vehicle")]):
        ax.plot([], [], "s", mfc="white", mec=k, mew=1.6, label=lab)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.12), ncol=3, frameon=False, fontsize=7.5)
    ax.set_xlim(-0.6, 7.0); ax.set_ylim(-0.5, 2.4)
    fig.savefig(OUT / "fig1_state_graph_schematic.png"); plt.close(fig)


def fig_map():
    s = pd.read_parquet(PROC / "stops.parquet").set_index("stop_id")
    xy = pd.read_parquet(PROC / "stops_xy.parquet").set_index("stop_id")
    te = pd.read_parquet(PROC / "transit_edges.parquet")
    f = pd.read_parquet(PROC / "features.parquet")
    fig, ax = plt.subplots(figsize=(6.4, 6.4)); ax.grid(False); ax.set_aspect("equal")
    for mode, c, lw, z, lab in [("bus", MUTED, 0.35, 1, "Bus service edge (3 km buffer)"), ("subway", BLUE, 1.0, 2, "Subway service edge")]:
        e = te[te["mode"] == mode]
        u, v = xy.loc[e.u_stop_id], xy.loc[e.v_stop_id]
        segs = np.stack([u[["x", "y"]].values, v[["x", "y"]].values], axis=1) / 1000
        from matplotlib.collections import LineCollection
        ax.add_collection(LineCollection(segs, colors=c, linewidths=lw, zorder=z, label=lab))
    sx = s.loc[s.location_type == "1"]
    cx = xy.loc[sx.index].assign(complex_id=sx.complex_id.values).groupby("complex_id")[["x", "y"]].mean()
    f = f.join(cx, on="complex_id")
    sz = 6 + 120 * (f.mean_peak_entries / f.mean_peak_entries.max())
    ax.scatter(f.x / 1000, f.y / 1000, s=sz, c=ORANGE, edgecolors="white", linewidths=0.6, zorder=3,
               label="Brooklyn station complex (size = mean 7–10 am entries)")
    bk = f[["x", "y"]] / 1000
    ax.set_xlim(bk.x.min() - 4, bk.x.max() + 4); ax.set_ylim(bk.y.min() - 4, bk.y.max() + 4)
    ax.set_xlabel("UTM 18N easting (km)"); ax.set_ylabel("UTM 18N northing (km)")
    ax.legend(loc="upper left", frameon=True, fontsize=7, facecolor="white", edgecolor=GRID)
    fig.savefig(OUT / "fig2_brooklyn_network_map.png"); plt.close(fig)


def fig_degree_and_scatter():
    f = pd.read_parquet(PROC / "features.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    ax = axes[0]
    bins = np.arange(0, max(f.multilayer_degree.max(), f.subway_degree.max()) + 3, 2)
    ax.hist(f.subway_degree, bins=bins, color=BLUE, alpha=0.85, label="Subway-only graph", rwidth=0.9)
    ax.hist(f.multilayer_degree, bins=bins, color=ORANGE, alpha=0.6, label="Subway + bus graph", rwidth=0.9)
    ax.set_xlabel("Distinct-neighbor degree"); ax.set_ylabel("Number of complexes")
    ax.set_title("(a) Degree of 156 Brooklyn complexes", fontsize=9, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7.5)
    ax = axes[1]
    for col, c, lab in [("subway_harmonic", BLUE, "Subway-only"), ("multilayer_harmonic", ORANGE, "Subway + bus")]:
        z = (f[col] - f[col].mean()) / f[col].std()
        rho = spearmanr(f[col], f.mean_peak_entries)[0]
        ax.scatter(z, f.mean_peak_entries, s=12, color=c, alpha=0.75, edgecolors="white", linewidths=0.4,
                   label=f"{lab} (Spearman ρ = {rho:.2f})")
    ax.set_yscale("log"); ax.set_xlabel("Outward harmonic centrality (z-score)")
    ax.set_ylabel("Mean weekday 7–10 am entries")
    ax.set_title("(b) Centrality vs. observed peak entries", fontsize=9, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig3_degree_harmonic_vs_ridership.png"); plt.close(fig)


def fig_m1():
    m = pd.read_csv("runs/midpoint/m1_prelim_metrics.csv")
    fo = pd.read_csv("runs/midpoint/m1_prelim_folds.csv")
    order = ["baseline_mean", "subway_only", "subway_plus_bus_count", "multilayer", "hybrid"]
    labels = ["Training\nmean", "Subway\nonly", "Subway +\nbus count", "Multilayer", "Hybrid"]
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    y = m.set_index("model").loc[order, "pooled_rmse_log"].values
    ax.bar(range(5), y, color=[MUTED] + [BLUE] * 4, width=0.55)
    for i, mdl in enumerate(order):
        r = fo[fo.model == mdl].rmse_log.values
        ax.scatter(np.full(len(r), i) + np.linspace(-0.12, 0.12, len(r)), r, s=9, color=INK2, zorder=3,
                   label="Per-fold RMSE" if i == 0 else None)
        ax.text(i, 0.03, f"{y[i]:.3f}", ha="center", va="bottom", fontsize=7.5, color="white", fontweight="bold")
    ax.set_xticks(range(5), labels); ax.set_ylabel("Pooled out-of-fold RMSE (log entries)")
    ax.set_ylim(0, max(fo.rmse_log.max(), y.max()) * 1.15); ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.savefig(OUT / "fig4_m1_prelim_cv.png"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_schematic(); fig_map(); fig_degree_and_scatter(); fig_m1()
    print(sorted(p.name for p in OUT.iterdir()))
