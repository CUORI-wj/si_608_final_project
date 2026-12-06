"""Result figures (static PNG)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .figures import BLUE, ORANGE, AQUA, INK, INK2, GRID, MUTED  # shared style (also sets rcParams)

NAMES = {"baseline_mean": "Training mean", "subway_only": "Subway only", "subway_plus_bus_count": "Subway +\nbus count",
         "multilayer": "Multilayer", "hybrid": "Hybrid"}


def m1_pred_obs(oof, res, path):
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    lo, hi = oof.mean_peak_entries.min() * 0.8, oof.mean_peak_entries.max() * 1.25
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, zorder=1, label="Perfect prediction")
    for col, c, lab in [("pred_subway_only", BLUE, "Subway only"), ("pred_hybrid", ORANGE, "Hybrid")]:
        ax.scatter(oof.mean_peak_entries, oof[col], s=12, color=c, alpha=0.75, edgecolors="white", linewidths=0.4, label=lab, zorder=2)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Observed mean weekday 7–10 am entries"); ax.set_ylabel("Out-of-fold predicted entries")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.savefig(path); plt.close(fig)


def m1_bars(res, folds, path):
    order = list(NAMES)
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    y = res.set_index("model").loc[order, "pooled_rmse_log"].values
    ax.bar(range(5), y, color=[MUTED] + [BLUE] * 4, width=0.55)
    for i, mdl in enumerate(order):
        r = folds[folds.model == mdl].rmse_log.values
        ax.scatter(np.full(len(r), i) + np.linspace(-0.12, 0.12, len(r)), r, s=9, color=INK2, zorder=3, label="Per-fold RMSE" if i == 0 else None)
        ax.text(i, 0.03, f"{y[i]:.3f}", ha="center", va="bottom", fontsize=7.5, color="white", fontweight="bold")
    ax.set_xticks(range(5), [NAMES[o] for o in order]); ax.set_ylabel("Pooled OOF RMSE (log entries)")
    ax.set_ylim(0, max(folds.rmse_log.max(), y.max()) * 1.15); ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.savefig(path); plt.close(fig)


def m2_savings(sav, res, path):
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    ax.hist(sav, bins=np.arange(0, max(sav.max(), 1) + 2, 2), color=ORANGE, rwidth=0.9)
    ax.set_xlabel("Minutes saved by adding the bus layer (OD reachable in both)"); ax.set_ylabel("Number of OD pairs")
    fig.savefig(path); plt.close(fig)


def m2_map(res, ep, path):
    s, c = res["subway"].set_index("od_id"), res["combined"].set_index("od_id")
    e = ep.set_index("endpoint_id")
    o = s.origin_endpoint_id
    cat = np.select([~s.reachable & c.reachable, s.reachable & (s.total_cost_min - c.total_cost_min > 1e-9), s.reachable],
                    ["Newly reachable with bus", "Faster with bus", "No change"], "Unreachable in both")
    df = pd.DataFrame({"x": e.loc[o, "x"].values / 1000, "y": e.loc[o, "y"].values / 1000, "cat": cat, "w": s.demand.values})
    fig, ax = plt.subplots(figsize=(5.2, 5.2)); ax.set_aspect("equal"); ax.grid(False)
    for k, col in [("No change", MUTED), ("Unreachable in both", INK2), ("Faster with bus", BLUE), ("Newly reachable with bus", ORANGE)]:
        d = df[df.cat == k]
        ax.scatter(d.x, d.y, s=10 + 8 * d.w, color=col, edgecolors="white", linewidths=0.4, label=f"{k} ({len(d)})")
    ax.set_xlabel("UTM 18N easting (km)"); ax.set_ylabel("UTM 18N northing (km)")
    ax.legend(frameon=True, fontsize=7, loc="upper left", facecolor="white", edgecolor=GRID, title="Origin block of sampled OD", title_fontsize=7)
    fig.savefig(path); plt.close(fig)


def m3_bars(imp, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    x = np.arange(len(imp)); lab = [n.split(" / ")[0][:22] for n in imp.name]
    series = [("subway", BLUE, "Subway only"), ("walkaug", AQUA, "Subway + walk links"), ("combined", ORANGE, "Subway + bus")]
    for ax, (pre, t, k) in zip(axes, [("loss_share_", "(a) Reachable job weight lost", 100), ("added_cost_", "(b) Mean added minutes (survivors)", 1)]):
        for j, (n, c, l) in enumerate(series):
            ax.bar(x + (j - 1) * 0.26, imp[pre + n] * k, 0.24, color=c, label=l)
        ax.set_xticks(x, lab, fontsize=7); ax.set_title(t, fontsize=9, color=INK, loc="left"); ax.set_ylabel("%" if k == 100 else "minutes")
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def sensitivity(tab, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    y = np.arange(len(tab))
    axes[0].barh(y - 0.18, tab.reach_subway * 100, 0.34, color=BLUE, label="Subway only")
    axes[0].barh(y + 0.18, tab.reach_combined * 100, 0.34, color=ORANGE, label="Subway + bus")
    axes[0].set_yticks(y, tab.variant, fontsize=7); axes[0].set_xlabel("Reachable job weight (%)"); axes[0].invert_yaxis()
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    axes[1].barh(y, tab.mean_saving, color=ORANGE); axes[1].set_yticks(y, [""] * len(y)); axes[1].invert_yaxis()
    axes[1].set_xlabel("Mean minutes saved (paired OD)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
