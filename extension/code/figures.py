"""Paper-size vector figures. Source estimates are exact rows from tables/."""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from panels import emit

F = Path("paper")
F.mkdir(exist_ok=True)
navy = "#173352"
teal = "#00756E"
rust = "#AE451D"
gray = "#616E7B"
grid = "#DEE5EA"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": grid,
        "axes.labelcolor": navy,
        "xtick.color": gray,
        "ytick.color": navy,
        "axes.titlecolor": navy,
        "pdf.fonttype": 42,
        "pdf.compression": 9,
    }
)


def load(s):
    return pd.read_csv("tables/" + s + ".csv")


def write(fig, name):
    fig.savefig(
        F / (name + ".pdf"),
        metadata={"CreationDate": None, "ModDate": None},
        bbox_inches="tight",
        pad_inches=0.035,
    )
    fig.savefig(F / (name + ".png"), dpi=320, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def style(a, x):
    a.set_axisbelow(True)
    a.tick_params(length=0, pad=3)
    a.set_xlim(x)
    a.xaxis.grid(True, color=grid, lw=0.5)
    a.axvline(0, lw=0.75, color=gray)


def caption(a, s):
    a.set_title(s, loc="left", weight="bold", fontsize=8.6, pad=7)


def forest():
    names = [
        "deep",
        "hub_tb",
        "terminal",
        "live",
        "pair",
        "ht_swe",
        "ht_tb2",
        "ht_tb4",
        "ht_science",
        "greedy",
        "recommended",
    ]
    labels = [
        "DeepSWE",
        "Terminal 2.1",
        "Terminal 2.0",
        "Live MultiLang",
        "Zhao et al.",
        "HT SWE Lite",
        "HT Terminal 2",
        "HT Terminal 4",
        "HT Science",
        "ASSERT fixed",
        "ASSERT tuned*",
    ]
    labels[-1] = "ASSERT nonzero"
    v = load("intervals").query("metric=='primary'").set_index("panel").loc[names]
    w = load("transport").set_index("panel").loc[names]
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(6.85, 2.66),
        gridspec_kw={"wspace": 0.2, "left": 0.184, "right": 0.986, "top": 0.89, "bottom": 0.16},
    )
    source = []
    for ax, d, cols, limits, xt, title in [
        (
            a,
            v,
            ["mean", "low", "high"],
            (-3.5, 3.55),
            [-3, -2, -1, 0, 1, 2, 3],
            "A   Named minus Anonymous",
        ),
        (
            b,
            w,
            ["pair", "lo", "hi"],
            (-2.25, 3.85),
            [-2, -1, 0, 1, 2, 3],
            "B   Pair choice minus same usage",
        ),
    ]:
        style(ax, limits)
        ax.set_xticks(xt)
        caption(ax, title)
        ax.set_yticks(np.arange(len(labels)), labels if ax == a else [""] * len(labels))
        ax.set_ylim(len(names) - 0.5, -0.5)
        if ax == a:
            ax.axvline(2, color=rust, linestyle=(0, (3, 2)), lw=0.8)
        for y, (k, row) in enumerate(d.iterrows()):
            x, lo, hi = (row[cols] * 100).values
            color = teal if k in ["hub_tb", "terminal"] else (navy if k == "deep" else gray)
            ax.plot([lo, hi], [y, y], lw=1.5, color=color, solid_capstyle="round")
            ax.plot(
                [x],
                [y],
                marker="s" if k == "deep" else "o",
                color=color,
                ms=4.2,
                mec="white",
                mew=0.45,
            )
            source.append([title, k, x, lo, hi])
        for y in [2.5, 4.5, 8.5]:
            ax.axhline(y, color=grid, lw=0.55)
        ax.set_xlabel("Change in percentage points", labelpad=3)
    write(fig, "choice")
    emit(pd.DataFrame(source, columns="comparison panel mean low high".split()), "fig_choice.csv")


def replication():
    a = load("transport_targets")
    t = load("transport")
    m = (
        a[a.panel.isin(["deep", "hub_tb"])].pivot(index="model", columns="panel", values="pair")
        * 100
    )
    fig, (c, b) = plt.subplots(
        1,
        2,
        figsize=(6.84, 2.1),
        gridspec_kw={
            "left": 0.156,
            "right": 0.982,
            "wspace": 0.37,
            "bottom": 0.25,
            "top": 0.83,
            "width_ratios": [1.15, 1],
        },
    )
    for y, (model, r) in enumerate(m.iterrows()):
        c.plot([r.deep, r.hub_tb], [y, y], color="#9CAFB8", lw=1.2)
        c.plot(r.deep, y, "s", color=navy, ms=4.5)
        c.plot(r.hub_tb, y, "o", color=teal, ms=5)
    style(c, (-0.5, 2))
    c.set_ylim(5.65, -0.65)
    c.set_yticks(range(6), ["Qwen4", "Flint", "DeepSeek", "NemoChonk", "Inkling", "GLM"])
    c.set_xticks([-0.5, 0, 0.5, 1, 1.5, 2])
    c.set_xlabel("Pair targeting gain (pp)")
    caption(c, "A   Same 29 harnesses on both suites")
    c.legend(
        [
            Line2D([], [], marker=mk, ls="", ms=4, color=col)
            for mk, col in [("s", navy), ("o", teal)]
        ],
        ["DeepSWE", "Terminal 2.1"],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.61),
        ncol=2,
        fontsize=7.3,
        frameon=False,
        handletextpad=0.2,
        columnspacing=1,
    )
    r = load("null_draws")
    for k, color, yy, label in [("deep", navy, 1, "DeepSWE"), ("hub_tb", teal, 0, "Terminal 2.1")]:
        X = r.loc[r.panel == k, "pair"].values * 100
        counts, edges = np.histogram(X, np.arange(-0.36, 1.5, 0.03))
        mid = (edges[:-1] + edges[1:]) / 2
        b.fill_between(mid, yy, yy + 0.61 * counts / counts.max(), color=color, alpha=0.28, lw=0)
        obs = float(t.set_index("panel").loc[k, "pair"]) * 100
        b.plot([obs, obs], [yy, yy + 0.64], lw=1.7, color=color)
        b.text(
            0.44,
            yy + 0.39,
            label + "  " + format(obs, "+.2f"),
            ha="left",
            va="center",
            color=color,
            fontsize=7.05,
            transform=b.get_yaxis_transform(),
            bbox={"fc": "white", "ec": "none", "pad": 0.3},
        )
    style(b, (-0.35, 1.55))
    b.set_yticks([])
    b.set_ylim(-0.04, 1.76)
    b.set_xticks([0, 0.5, 1, 1.5])
    b.set_xlabel("Pair targeting gain (pp)")
    caption(b, "B   Fixed margins and observed gains")
    write(fig, "reassignment")
    emit(m.reset_index(), "fig_models.csv")


def agreement():
    v = load("quota_summary").query("panel=='greedy'")
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(6.83, 1.94),
        gridspec_kw={"left": 0.088, "right": 0.975, "bottom": 0.245, "top": 0.84, "wspace": 0.48},
    )
    for ax, keys, labels, title in [
        (
            a,
            ["named", "anonymous", "random"],
            ["Named", "Anonymous", "Random"],
            "A   Gain over leaving agreements alone",
        ),
        (
            b,
            ["increment", "ridge_increment"],
            ["Selected", "Fixed ridge"],
            "B   Gain from adding harness names",
        ),
    ]:
        ax.tick_params(length=0)
        ax.axhline(0, color=gray, lw=0.6)
        for j, k in enumerate(keys):
            z = v[v.metric == k].sort_values("quota")
            xx = np.arange(len(z)) + (j - (len(keys) - 1) / 2) * 0.16
            ax.errorbar(
                xx,
                z["mean"] * 100,
                yerr=np.array([z["mean"] - z.low, z.high - z["mean"]]) * 100,
                color=[teal, rust, navy][j],
                lw=1,
                label=labels[j],
                marker=["o", "s", "^"][j],
                ms=3.8,
                ls="none",
                capsize=2,
            )
        ax.set_xticks(range(3), ["5%", "10%", "20%"])
        ax.set_xlim(-0.48, 2.48)
        ax.set_xlabel("Share reassigned")
        ax.set_ylabel("Percentage points")
        ax.yaxis.grid(True, color=grid, lw=0.5)
        caption(ax, title)
        ax.legend(
            ncol=len(keys),
            loc="lower center",
            bbox_to_anchor=(0.48, -0.64),
            fontsize=7,
            frameon=False,
            handlelength=1,
            handletextpad=0.2,
            columnspacing=0.6,
        )
    write(fig, "agreements")


def run():
    forest()
    replication()
    agreement()


if __name__ == "__main__":
    run()
