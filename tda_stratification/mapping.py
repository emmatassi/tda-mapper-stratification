"""Mapping of new subjects onto the training graph.

Modified from https://github.com/brainpolislab/TDA-Graph-Mapping-Framework (Stefano Vannoni):
that repository finds the hypercubes containing a new sample; the assignment to a node and a
community, the frontier nodes and the mapping cases are not in it.
"""
import numpy as np
import pandas as pd

from .graph import apply_scaler

UMAP_COLUMNS = ["UMAP1", "UMAP2"]


class MappingTDA:
    """Finds the hypercubes, the node and the community of new subjects.

    lens: training lens with the row index as first column; cover: km.Cover;
    bins: hypercube centres returned by cover.fit().
    """

    def __init__(self, lens, cover, bins):
        self.data = lens
        self.cover = cover
        self.bins = [tuple(center) for center in bins]
        self.hypercubes = self.cover.transform(self.data, self.bins)   # non-empty hypercubes only

    def mapping(self, sample):
        """Hypercubes containing the sample, numbered as in the KeplerMapper node names."""
        matches = set()
        for index in self.cover.find(sample):
            cube = self.cover.transform_single(self.data, self.bins[index])
            matches.update(j for j, other in enumerate(self.hypercubes) if np.array_equal(cube, other))
        return sorted(matches)

    @staticmethod
    def add_frontier_info(nodes):
        """Flag frontier nodes, i.e. nodes sharing training subjects with another community."""
        members = [set(m.split("|")) for m in nodes["Training_Member_Indices"].astype(str)]
        communities = nodes["Community"].astype(str).tolist()
        subject_communities = {}
        for subjects, community in zip(members, communities):
            for s in subjects:
                subject_communities.setdefault(s, set()).add(community)
        shared = [[s for s in subjects if len(subject_communities[s]) > 1] for subjects in members]
        return nodes.assign(
            N_Subjects_Redundant=[len(s) for s in shared],
            Frontier_Fraction=[len(s) / len(m) for s, m in zip(shared, members)],
            Other_COMs=["|".join(sorted(set().union(*(subject_communities[i] for i in s)) - {c}))
                        for s, c in zip(shared, communities)],
            Is_Frontier=[len(s) > 0 for s in shared])

    @staticmethod
    def mapping_case(n_cover_cubes, n_nodes, n_communities, frontier):
        if n_cover_cubes == 0:
            return "1_out_of_cover"
        if n_nodes == 0:
            return "2_empty_cube"
        if n_communities == 0:
            return "5_no_candidate_COM"
        if n_communities == 1:
            return "3b_unique_frontier" if frontier else "3a_unique_interior"
        return "4a_multiple_frontier" if frontier else "4b_multiple_interior"

    def map_test_subjects(self, new_lens, nodes):
        """Assign each subject to the candidate node with the nearest centroid (Best_Node) and
        to its community (Best_COM). Candidates are the nodes of the subject's hypercubes."""
        nodes = self.add_frontier_info(nodes)
        centroid_columns = ["Node_Centroid_UMAP1", "Node_Centroid_UMAP2"]
        rows = []
        for subject, values in new_lens.iterrows():
            point = values[UMAP_COLUMNS].to_numpy(dtype=float)
            cubes = self.mapping(point)
            candidates = nodes[nodes["Cube_Index"].isin(cubes)]
            distance = np.linalg.norm(candidates[centroid_columns].to_numpy(dtype=float) - point, axis=1)
            communities = sorted(candidates["Community"].dropna().astype(str).unique())
            best = candidates.iloc[distance.argmin()] if len(candidates) else None
            rows.append({
                "Subject": subject, **dict(zip(UMAP_COLUMNS, point)),
                "Candidate_Cubes": "|".join(map(str, cubes)),
                "N_Candidate_Nodes": len(candidates),
                "Candidate_COMs": "|".join(communities),
                "N_Candidate_COMs": len(communities),
                "Best_Node": np.nan if best is None else best["Node"],
                "Best_COM": np.nan if best is None else best["Community"],
                "Best_Node_Distance": np.nan if best is None else distance.min(),
                "Mapping_Case": self.mapping_case(
                    len(self.cover.find(point)), len(candidates), len(communities),
                    best is not None and bool(best["Is_Frontier"]))})
        return pd.DataFrame(rows)


def training_cover(model):
    """Cover fitted on the training lens: MappingTDA, lower and upper corners of the hypercubes."""
    # KeplerMapper covers expect the row index as first column of the lens
    lens = np.column_stack([np.arange(len(model.lens)), model.lens])
    bins = list(model.cover.fit(lens))
    centers, radius = np.asarray(bins, dtype=float), np.asarray(model.cover.radius_, dtype=float)
    return MappingTDA(lens, model.cover, bins), centers - radius, centers + radius


def populated_cubes(nodes, lens, lower, upper):
    """Position in the cover grid of the hypercubes that contain at least one node.

    KeplerMapper removes hypercubes without subjects before numbering them, so the number in a
    node name (Cube_Index) is not the position of the hypercube in the full grid.
    """
    inside = (lens[:, None, :] >= lower) & (lens[:, None, :] <= upper)
    non_empty = np.flatnonzero(inside.all(axis=2).any(axis=0))
    return sorted({int(non_empty[i]) for i in nodes["Cube_Index"]})


def map_new_subjects(model, features):
    """Project new subjects with the training scaler and UMAP, and assign them to communities.

    Nothing is refitted. Subjects outside the cover or in hypercubes without nodes are not
    assigned (Best_COM is empty). Distances are 0 for subjects inside a hypercube.
    """
    X = apply_scaler(model.scaler, features)
    new_lens = pd.DataFrame(model.umap.transform(X), columns=UMAP_COLUMNS, index=features.index)
    mapper, lower, upper = training_cover(model)
    mapping = mapper.map_test_subjects(new_lens, model.nodes)

    populated = populated_cubes(model.nodes, model.lens, lower, upper)
    xy = mapping[UMAP_COLUMNS].to_numpy(dtype=float)[:, None, :]
    distance = np.linalg.norm(np.maximum(lower - xy, 0) + np.maximum(xy - upper, 0), axis=2)
    mapping = mapping.assign(Dist_to_Cover=distance.min(axis=1),
                             Dist_to_Nearest_Mapped_Cube=distance[:, populated].min(axis=1))
    mapped = mapping["Best_COM"].notna()
    if (mapping.loc[mapped, "Dist_to_Nearest_Mapped_Cube"] > 1e-6).any():
        raise RuntimeError("Mapped subjects outside populated hypercubes: check cube numbering.")
    return mapping
