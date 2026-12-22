"""Figures. Every function returns the matplotlib figure: save it with fig.savefig(path)."""
import random

import igraph as ig
import kmapper as km
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .mapping import MappingTDA, populated_cubes, training_cover

COLORS = ["#2b4fd8", "#d7301f", "#4aa33b", "#8c6bb1", "#e6ab02", "#17becf"]
CASES = {   # Mapping_Case: (label, color, marker)
    "3a_unique_interior":   ("one community, interior node", "#1b7837", "o"),
    "3b_unique_frontier":   ("one community, frontier node", "#a6dba0", "o"),
    "4a_multiple_frontier": ("several communities, frontier node", "#e08214", "s"),
    "4b_multiple_interior": ("several communities, interior node", "#fdb863", "s"),
    "2_empty_cube":         ("hypercube without nodes", "#542788", "^"),
    "1_out_of_cover":       ("outside the cover", "#d73027", "X"),
    "5_no_candidate_COM":   ("node without community", "#636363", "D"),
}


def community_color(c):
    return COLORS[(int(c) - 1) % len(COLORS)]


def plot_tuning(table, title="", value="snr"):
    """Heatmap of the tuning grid."""
    grid = table.pivot(index="gain", columns="resolution", values=value)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(grid.to_numpy(dtype=float), cmap="viridis", origin="lower", aspect="auto")
    ax.set_xticks(range(len(grid.columns)), grid.columns)
    ax.set_yticks(range(len(grid.index)), grid.index)
    ax.set(xlabel="Resolution (n_cubes)", ylabel="Gain (perc_overlap)", title=title)
    fig.colorbar(im, ax=ax, label=value)
    return fig


def plot_graph(model, title="", seed_value=42):
    """Mapper graph, with nodes colored by community."""
    G = km.adapter.to_nx(model.graph)
    names = list(G.nodes())
    index = {n: i for i, n in enumerate(names)}
    edges = [(index[a], index[b]) for a, b in G.edges()]
    random.seed(seed_value)                               # igraph uses Python's generator
    xy = np.array(ig.Graph(n=len(names), edges=edges).layout("fr").coords)
    community = model.nodes.set_index("Node")["Community"]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.add_collection(LineCollection([xy[list(e)] for e in edges], colors="lightgray",
                                     linewidths=0.5, zorder=1))
    for c in sorted(community.dropna().unique()):
        sel = [index[n] for n in names if community.get(str(n)) == c]
        ax.scatter(xy[sel, 0], xy[sel, 1], s=18, color=community_color(c), label=f"COM{c}", zorder=2)
    ax.legend(title="Community", frameon=False)
    ax.set_title(title)
    ax.axis("off")
    return fig


def plot_profiles(model, features, columns, title=""):
    """Radar plot of community means, rescaled per feature from the lowest to the highest mean."""
    columns = list(columns)
    if len(columns) < 3:
        raise ValueError("A radar plot needs at least three features.")
    means = features.loc[model.core["Subject"], columns].groupby(
        model.core["Community"].to_numpy()).mean()
    scaled = (means - means.min()) / (means.max() - means.min())
    angles = np.linspace(0, 2 * np.pi, len(columns), endpoint=False)
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"projection": "polar"})
    for c, row in scaled.iterrows():
        ax.plot(np.append(angles, angles[0]), np.append(row, row.iloc[0]),
                color=community_color(c), label=f"COM{c}")
        ax.fill(angles, row, color=community_color(c), alpha=0.08)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(-0.07, 1)
    ax.set_yticks([])
    ax.set_xticks(angles, [f"{f}\n[{means[f].min():.3g}, {means[f].max():.3g}]" for f in columns], fontsize=7)
    ax.tick_params(axis="x", pad=24)
    ax.set_title(title, pad=62)
    ax.legend(loc="upper left", bbox_to_anchor=(1.15, 1.1), frameon=False)
    return fig


def plot_cover(model, mapping, title=""):
    """New subjects on the training cover, linked to the node they were assigned to."""
    _, lower, upper = training_cover(model)
    nodes = MappingTDA.add_frontier_info(model.nodes)
    populated = populated_cubes(nodes, model.lens, lower, upper)
    fig, ax = plt.subplots(figsize=(9, 8))
    for i, (lo, up) in enumerate(zip(lower, upper)):
        style = (dict(facecolor="#d9f0d3", alpha=0.25, edgecolor="#4d9221", linewidth=0.6)
                 if i in populated else
                 dict(facecolor="none", hatch="///", edgecolor="#bdbdbd", linewidth=0.4))
        ax.add_patch(Rectangle(lo, *(up - lo), **style))
    ax.scatter(model.lens[:, 0], model.lens[:, 1], s=10, c="#969696", alpha=0.6, zorder=2)

    cx, cy = "Node_Centroid_UMAP1", "Node_Centroid_UMAP2"
    communities = sorted(nodes["Community"].dropna().unique())
    for c in communities:
        sub = nodes[nodes["Community"] == c]
        ax.scatter(sub[cx], sub[cy], s=45 + 3 * sub["N_Training_Subjects_Node"],
                   color=community_color(c), linewidth=1.4, alpha=0.9, zorder=3,
                   edgecolor=np.where(sub["Is_Frontier"].astype(bool), "black", "none"))
    centroids = nodes.set_index("Node")[[cx, cy]]
    for _, s in mapping.dropna(subset=["Best_Node"]).iterrows():
        x, y = centroids.loc[s["Best_Node"]]
        ax.plot([s["UMAP1"], x], [s["UMAP2"], y], color="black", alpha=0.25, linewidth=0.8, zorder=4)

    handles = []
    for case, (label, color, marker) in CASES.items():
        sub = mapping[mapping["Mapping_Case"] == case]
        if sub.empty:
            continue
        ax.scatter(sub["UMAP1"], sub["UMAP2"], s=85, marker=marker, color=color,
                   edgecolor="black", linewidth=0.8, zorder=5)
        handles.append(Line2D([], [], marker=marker, linestyle="", markerfacecolor=color,
                              markeredgecolor="black", markersize=9, label=f"{label} (n={len(sub)})"))
    handles += [Line2D([], [], marker="o", linestyle="", markersize=9, markeredgecolor="none",
                       markerfacecolor=community_color(c), label=f"node COM{c}") for c in communities]
    handles += [
        Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor="black",
               markeredgewidth=1.4, markersize=9, label="black edge: frontier node"),
        Line2D([], [], marker="o", linestyle="", color="#969696", markersize=5, label="training subject"),
        Rectangle((0, 0), 1, 1, facecolor="#d9f0d3", edgecolor="#4d9221", label="hypercube with nodes"),
        Rectangle((0, 0), 1, 1, facecolor="none", hatch="///", edgecolor="#bdbdbd",
                  label="hypercube without nodes")]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)
    ax.set(xlabel="UMAP1", ylabel="UMAP2", title=title)
    ax.set_aspect("equal", adjustable="datalim")
    ax.autoscale_view()
    return fig


def plot_shift(comparison, title=""):
    """Training and mapped subjects side by side, one panel per trait. Green box: same rank."""
    groups = list(comparison.groupby("trait", sort=False))
    n_rows = int(np.ceil(len(groups) / 2))
    fig, axes = plt.subplots(n_rows, 2, figsize=(11, 4 * n_rows), squeeze=False)
    width = 0.36
    for ax, (trait, table) in zip(axes.flat, groups):
        binary = table["type"].iloc[0] == "binary"
        x = np.arange(len(table))
        for shift, column, color, label in ((-width / 2, "score_training", "steelblue", "Training"),
                                            (width / 2, "score_projected", "darkorange", "Mapped")):
            ax.bar(x + shift, table[column].fillna(0), width, color=color, edgecolor="black", label=label)
            for xi, v in zip(x, table[column]):
                if np.isfinite(v):
                    ax.text(xi + shift, v + 1, f"{v:.1f}", ha="center", fontsize=9)
        top = np.nanmax(table[["score_training", "score_projected"]].to_numpy(dtype=float))
        ax.set_xticks(x, [f"COM{c}" for c in table["Community"]])
        for tick, keep in zip(ax.get_xticklabels(), table["rank_preserved"]):
            if keep:
                tick.set(fontweight="bold", bbox=dict(boxstyle="round", fc="honeydew", ec="green"))
        ax.set(ylim=(0, top * 1.15 + 1), title=trait, ylabel="% with trait" if binary else "Mean rank")
    for ax in axes.flat[len(groups):]:
        ax.axis("off")
    fig.suptitle(title)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig
