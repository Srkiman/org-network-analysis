"""Figures for the README and notebook (static PNGs, light background)."""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# Colour roles (validated categorical palette, colour-blind safe for 3 slots)
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
MUTED = "#b5b5b5"
LEVEL_COLORS = {1: "#257de0", 2: "#f47230", 3: "#00b894"}  # CEO, VP, manager
ACCENT = "#257de0"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": BASELINE,
        "axes.linewidth": 1,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


def _style_axes(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def _level_legend(fig, attrs, y=0.0):
    """One legend for the whole figure, centred below the panels."""
    names = attrs.drop_duplicates("level").set_index("level")["level_name"].sort_index()
    handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=8,
               markerfacecolor=LEVEL_COLORS[level], markeredgecolor="white",
               label=name)
        for level, name in names.items()
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y),
               ncol=len(handles), frameon=False, labelcolor=INK_2)


def plot_networks(graphs: dict, attrs: pd.DataFrame, seed: int = 7):
    """Side-by-side network diagrams with one shared layout.

    Node size = in-degree (how many colleagues send a tie to the person),
    colour = hierarchical level.
    """
    union = nx.compose_all(list(graphs.values()))
    pos = nx.spring_layout(union.to_undirected(), seed=seed, k=0.9)
    colors = [LEVEL_COLORS[attrs.loc[node, "level"]] for node in union.nodes]

    fig, axes = plt.subplots(1, len(graphs), figsize=(6 * len(graphs), 5.6))
    for ax, (title, graph) in zip(np.atleast_1d(axes), graphs.items()):
        in_deg = dict(graph.in_degree())
        sizes = [120 + 45 * in_deg[node] for node in union.nodes]
        nx.draw_networkx_edges(
            graph, pos, ax=ax, edge_color=MUTED, width=0.6, alpha=0.7,
            arrowsize=7, node_size=sizes, connectionstyle="arc3,rad=0.08",
        )
        nx.draw_networkx_nodes(
            graph, pos, nodelist=list(union.nodes), ax=ax, node_color=colors,
            node_size=sizes, edgecolors="white", linewidths=2,
        )
        nx.draw_networkx_labels(graph, pos, ax=ax, font_size=8, font_color="white",
                                font_weight="bold")
        ax.set_title(f"{title}  ({graph.number_of_edges()} ties)", color=INK)
        ax.axis("off")
    _level_legend(fig, attrs, y=0.1)
    fig.text(0.5, 0.0, "Node size = number of incoming ties. Arrows point from the "
             "person who named a colleague to that colleague.",
             ha="center", color=INK_2, fontsize=9)
    return fig


def plot_in_vs_out(centrality: pd.DataFrame, attrs: pd.DataFrame, results: pd.DataFrame,
                   attribute: str = "tenure", attribute_label: str = "Tenure (years)"):
    """Advice in-degree vs out-degree against one attribute, two panels."""
    panels = [
        ("in_degree", "Sought out for advice (in-degree)"),
        ("out_degree", "Seeks advice (out-degree)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (measure, title) in zip(axes, panels):
        row = results[(results.network == "advice") & (results.measure == measure)
                      & (results.attribute == attribute)].iloc[0]
        for level, color in LEVEL_COLORS.items():
            mask = attrs["level"] == level
            ax.scatter(attrs.loc[mask, attribute], centrality.loc[mask, measure],
                       s=60, color=color, edgecolors="white", linewidths=2, zorder=3)
        verdict = "significant" if row.p_holm < 0.05 else "not significant"
        ax.set_title(title, color=INK, pad=24)
        ax.text(0, 1.03,
                f"Spearman ρ = {row.rho:.2f} · Holm-adjusted p = {row.p_holm:.3f} "
                f"({verdict})", transform=ax.transAxes, va="bottom", color=INK_2,
                fontsize=9)
        ax.set_xlabel(attribute_label)
        ax.set_ylim(0, 1.05)
        _style_axes(ax, "both")
    axes[0].set_ylabel("Share of colleagues")
    fig.tight_layout()
    _level_legend(fig, attrs, y=0.0)
    return fig


def plot_correlation_summary(results: pd.DataFrame):
    """Dot plot of every node-level test; Holm-significant ones highlighted."""
    labels = {
        "in_degree": "in-degree", "out_degree": "out-degree",
        "closeness": "closeness", "betweenness": "betweenness",
    }
    df = results.copy().iloc[::-1].reset_index(drop=True)
    df["label"] = (df.network.str.capitalize() + " · " + df.measure.map(labels)
                   + " × " + df.attribute)
    sig = df.p_holm < 0.05

    fig, ax = plt.subplots(figsize=(8, 0.28 * len(df) + 1.2))
    ax.axvline(0, color=BASELINE, linewidth=1)
    ax.hlines(df.index, 0, df.rho, color=GRID, linewidth=2, zorder=1)
    ax.scatter(df.rho[~sig], df.index[~sig], s=50, color=MUTED, edgecolors="white",
               linewidths=2, zorder=3, label="Not significant after Holm correction")
    ax.scatter(df.rho[sig], df.index[sig], s=60, color=ACCENT, edgecolors="white",
               linewidths=2, zorder=3, label="Significant after Holm correction")
    for idx in df.index[sig]:
        ax.text(df.rho[idx] + 0.04, idx, f"{df.rho[idx]:.2f}", va="center",
                color=INK, fontsize=8)
    ax.set_yticks(df.index, df.label, fontsize=8, color=INK_2)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Spearman correlation (ρ)")
    ax.set_title(f"All {len(df)} node-level tests", color=INK)
    _style_axes(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", frameon=False, fontsize=8, labelcolor=INK_2)
    return fig


def plot_qap(null: np.ndarray, observed: float, p_qap: float, p_naive: float,
             title: str):
    """QAP null distribution with the observed correlation marked."""
    fig, ax = plt.subplots(figsize=(8, 3.8))
    # Correlations between 0/1 matrices sit on a lattice (one value per possible
    # overlap count), so give every lattice point its own bar.
    values = np.unique(np.round(null, 10))
    step = np.min(np.diff(values)) if len(values) > 1 else 0.01
    bins = np.arange(values.min() - step / 2, values.max() + step, step)
    if len(bins) > 120:
        bins = 60
    ax.hist(null, bins=bins, color=ACCENT, alpha=0.85, edgecolor="white", linewidth=1)
    ax.axvline(observed, color=INK, linewidth=2)
    ax.text(observed, ax.get_ylim()[1] * 0.97,
            f"observed r = {observed:.3f}  \nQAP p = {p_qap:.3f}  \n"
            f"naive p = {p_naive:.4f}  ", va="top", ha="right", color=INK, fontsize=9)
    ax.set_xlabel("Correlation between the two networks after relabelling nodes")
    ax.set_ylabel("Permutations")
    ax.set_title(title, color=INK)
    _style_axes(ax, "y")
    return fig
