"""Communities of the Mapper graph and core subjects."""
import re

import kmapper as km
import networkx as nx
import numpy as np
import pandas as pd


class Community:
    """Community detection: "asyn_fluidc" (k communities) or "louvain"."""

    def __init__(self, graph, algorithm="asyn_fluidc", seed_value=42):
        self.graph_nx = km.adapter.to_nx(graph)
        self.algorithm = algorithm
        self.seed_value = seed_value

    def community_detection(self, k=None, resolution=1.0, max_iter=100):
        if self.graph_nx.number_of_edges() == 0:
            self.comms = [{n} for n in self.graph_nx.nodes()]
        elif self.algorithm == "louvain":
            self.comms = nx.community.louvain_communities(self.graph_nx, resolution=resolution,
                                                          seed=self.seed_value)
        elif self.algorithm == "asyn_fluidc":
            if not nx.is_connected(self.graph_nx):
                raise nx.NetworkXError(
                    "Asynchronous Fluid Communities requires a connected graph: "
                    "try a higher gain, a lower resolution or algorithm='louvain'.")
            self.comms = [set(c) for c in nx.community.asyn_fluidc(
                self.graph_nx, k=k, max_iter=max_iter, seed=self.seed_value)]
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
        return self.comms

    def compute_modularity(self):
        if self.graph_nx.number_of_edges() == 0:
            return float("nan")
        return nx.community.modularity(self.graph_nx, self.comms)


def node_table(graph, communities, lens):
    """One row per node: hypercube, community, training subjects (row numbers), centroid."""
    node_community = {str(n): str(c) for c, nodes in enumerate(communities, 1) for n in nodes}
    rows = []
    for node, members in graph["nodes"].items():
        members = np.asarray(members, dtype=int)
        centroid = lens[members].mean(axis=0)
        rows.append({"Node": str(node),
                     "Cube_Index": int(re.search(r"cube(\d+)", str(node)).group(1)),
                     "Community": node_community.get(str(node), np.nan),
                     "N_Training_Subjects_Node": len(members),
                     "Training_Member_Indices": "|".join(map(str, members)),
                     "Node_Centroid_UMAP1": centroid[0],
                     "Node_Centroid_UMAP2": centroid[1]})
    return pd.DataFrame(rows).sort_values(["Cube_Index", "Node"]).reset_index(drop=True)


def core_subjects(nodes, subjects, min_size=5):
    """Subjects whose nodes all belong to one community (100% membership).

    Communities with fewer than min_size core subjects are excluded.
    """
    membership = {}
    for _, node in nodes.iterrows():
        for row in map(int, node["Training_Member_Indices"].split("|")):
            membership.setdefault(row, set()).add(node["Community"])
    core = pd.DataFrame([{"row": r, "Subject": subjects[r], "Community": next(iter(c))}
                         for r, c in sorted(membership.items()) if len(c) == 1],
                        columns=["row", "Subject", "Community"])
    sizes = core["Community"].value_counts()
    return core[core["Community"].map(sizes) >= min_size].reset_index(drop=True)


def find_communities(model, k=3, algorithm="asyn_fluidc", max_iter=100, min_size=5, seed_value=42):
    """Detect the communities of the final graph; fills model.nodes, model.core, model.modularity."""
    detector = Community(model.graph, algorithm, seed_value)
    communities = detector.community_detection(k=k, max_iter=max_iter)
    model.modularity = detector.compute_modularity()
    model.nodes = node_table(model.graph, communities, model.lens)
    model.core = core_subjects(model.nodes, model.subjects, min_size)
    model.info.update(nodes=detector.graph_nx.number_of_nodes(),
                      edges=detector.graph_nx.number_of_edges(), modularity=model.modularity)
    return model
