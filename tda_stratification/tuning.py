"""Selection of resolution (n_cubes) and gain (perc_overlap) of the cover.

Modified from https://github.com/brainpolislab/TDA-Tuning (Stefano Vannoni): same grid search
on subsamples, different criterion (SNR of modularity).
"""
import random

import numpy as np
import pandas as pd

from .communities import Community
from .graph import TDAGraph, fit_scaler


def get_bootstrap_samples(df, n_bootstrap=10, ratio=0.7, seed_value=42):
    """Random subsamples of the rows of df, drawn without replacement."""
    random.seed(seed_value)
    rows = range(len(df))
    return [df.iloc[random.sample(rows, round(len(rows) * ratio)), :].to_numpy()
            for _ in range(n_bootstrap)]


def tune_cover(features, resolutions, gains, n_bootstrap=10, ratio=0.7, min_modularity=0.3,
               algorithm="louvain", k=3, seed_value=42, verbose=False, **graph_options):
    """Grid search. One row per combination, with SNR = mean(modularity) / SD(modularity).

    The SNR is 0 when the mean modularity is not above min_modularity.
    """
    _, X = fit_scaler(features)
    subsamples = get_bootstrap_samples(X, n_bootstrap, ratio, seed_value)
    rows = []
    for gain in gains:
        for resolution in resolutions:
            q = []
            for sample in subsamples:
                graph = TDAGraph(sample, resolution, gain, seed_value=seed_value,
                                 **graph_options).create_graph()
                community = Community(graph, algorithm, seed_value)
                community.community_detection(k=k)
                q.append(community.compute_modularity())
            mean, sd = np.mean(q), np.std(q)
            snr = mean / sd if mean > min_modularity and sd > 0 else 0.0
            rows.append({"resolution": resolution, "gain": gain, "mean_modularity": mean,
                         "sd_modularity": sd, "snr": snr})
            if verbose:
                print(f"resolution={resolution}, gain={gain}: SNR={snr:.1f}")
    return pd.DataFrame(rows)


def best_cover(table):
    """Combination with the highest SNR, ready for fit_graph(features, **best_cover(table))."""
    if not (table["snr"] > 0).any():
        raise ValueError("No combination has a mean modularity above the threshold.")
    best = table.loc[table["snr"].idxmax()]
    return {"n_cubes": int(best["resolution"]), "perc_overlap": float(best["gain"])}
