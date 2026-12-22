"""Mapper graph: scaling, filter (UMAP), cover, clustering (DBSCAN).

Based on the TDA package by Stefano Vannoni.
"""
import pickle
from dataclasses import dataclass, field

import kmapper as km
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KDTree
from sklearn.preprocessing import RobustScaler
from umap.umap_ import UMAP


@dataclass
class Model:
    """Everything computed on the training set and needed to map new subjects.

    subjects: training identifiers (index of the feature table); nodes and core are added by
    find_communities().
    """
    subjects: pd.Index
    scaler: RobustScaler
    umap: UMAP
    lens: np.ndarray
    cover: km.Cover
    graph: dict
    eps: float
    nodes: pd.DataFrame = None
    core: pd.DataFrame = None
    modularity: float = None
    info: dict = field(default_factory=dict)


# --- Scaling ----------------------------------------------------------------
def check_features(df):
    if not df.index.is_unique:
        raise ValueError("The index of the feature table must have one unique value per subject.")
    if df.isna().any().any():
        raise ValueError("Missing values are not allowed in the features.")


def fit_scaler(df):
    """Robust scaling (median and interquartile range), fitted on training subjects only."""
    check_features(df)
    scaler = RobustScaler().fit(df)
    return scaler, apply_scaler(scaler, df)


def apply_scaler(scaler, df):
    """Scale with an already fitted scaler, in the training feature order."""
    names = list(scaler.feature_names_in_)
    missing = [c for c in names if c not in df.columns]
    if missing:
        raise ValueError(f"Features missing with respect to training: {missing}")
    check_features(df[names])
    return pd.DataFrame(scaler.transform(df[names]), columns=names, index=df.index)


# --- Mapper -----------------------------------------------------------------
class Filter:
    """Filter (lens): 2D UMAP."""

    def __init__(self, filter_metric="chebyshev", n_neighbors=25, seed_value=42):
        self.filter_metric = filter_metric
        self.n_neighbors = n_neighbors
        self.seed_value = seed_value

    def projector(self):
        return UMAP(n_components=2, n_neighbors=self.n_neighbors, random_state=self.seed_value,
                    metric=self.filter_metric, n_jobs=1)


class Clusterer:
    """DBSCAN, applied to the subjects within each hypercube.

    eps is computed from the data: the largest distance between a subject and its third
    nearest neighbour.
    """

    def __init__(self, X, min_samples=3, distance_metric="chebyshev"):
        self.X = X
        self.min_samples = min_samples
        self.distance_metric = distance_metric

    def optimize_eps(self, k=3, p=100.0):
        distances, _ = KDTree(self.X, metric=self.distance_metric, leaf_size=15).query(self.X, k=k + 1)
        return np.percentile(distances[:, k], p)

    def cluster(self):
        eps = self.optimize_eps()
        return DBSCAN(eps=eps, min_samples=self.min_samples, metric=self.distance_metric,
                      p=2, leaf_size=15), eps


class TDAGraph:
    """Mapper graph built with KeplerMapper.

    n_cubes: resolution; perc_overlap: gain. The metric is used by both UMAP and DBSCAN.
    After create_graph(): lens_ (embedding), eps_ (DBSCAN eps), filter (fitted UMAP).
    """

    def __init__(self, X, n_cubes, perc_overlap, min_samples=3, metric="chebyshev",
                 n_neighbors=25, seed_value=42):
        self.X = np.asarray(X)
        self.filter = Filter(metric, n_neighbors, seed_value).projector()
        self.clusterer = Clusterer(self.X, min_samples, metric)
        self.n_cubes = n_cubes
        self.perc_overlap = perc_overlap

    def create_graph(self):
        self.lens_ = np.asarray(self.filter.fit_transform(self.X))
        algorithm, self.eps_ = self.clusterer.cluster()
        return km.KeplerMapper(verbose=0).map(
            lens=self.lens_, X=self.X, clusterer=algorithm,
            cover=km.Cover(n_cubes=self.n_cubes, perc_overlap=self.perc_overlap))


def fit_graph(features, n_cubes, perc_overlap, **graph_options):
    """Scale the training features and build the final graph. Returns a Model."""
    scaler, X = fit_scaler(features)
    mapper = TDAGraph(X, n_cubes, perc_overlap, **graph_options)
    graph = mapper.create_graph()
    return Model(subjects=features.index, scaler=scaler, umap=mapper.filter, lens=mapper.lens_,
                 cover=km.Cover(n_cubes=n_cubes, perc_overlap=perc_overlap), graph=graph,
                 eps=mapper.eps_, info={"n_cubes": n_cubes, "perc_overlap": perc_overlap})


# --- Save and reload --------------------------------------------------------
def save_model(model, path):
    """The file contains subject-level data: do not share it."""
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path):
    """Open only files that you created: pickle can run code."""
    with open(path, "rb") as f:
        return pickle.load(f)
