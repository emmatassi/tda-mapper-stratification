"""Features that shape the graph and differ between communities."""
import math

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal, pearsonr
from statsmodels.stats.multitest import multipletests

from .graph import apply_scaler


def stage1(X, lens, top_fraction=0.10, max_top_features=10, alpha=0.05):
    """Features correlated with both UMAP components, and the top ones for each component.

    The top 10% of the correlated features is kept (rounded up), or max_top_features when more
    than 100 features are correlated.
    """
    rows = []
    for feature in X.columns:
        r1, p1 = pearsonr(X[feature], lens[:, 0])
        r2, p2 = pearsonr(X[feature], lens[:, 1])
        rows.append({"feature": feature, "r_UMAP1": r1, "p_UMAP1": p1, "r_UMAP2": r2, "p_UMAP2": p2})
    correlations = pd.DataFrame(rows)
    pool = correlations[(correlations["p_UMAP1"] < alpha) & (correlations["p_UMAP2"] < alpha)]
    n = max_top_features if len(pool) > 100 else math.ceil(top_fraction * len(pool))
    top = pd.concat([pool.sort_values(f"p_UMAP{i}").head(n).assign(selected_from=f"UMAP{i}")
                     for i in (1, 2)]).drop_duplicates("feature").reset_index(drop=True)
    return correlations, pool, top


def stage2(X, core, top):
    """Test the top features across communities, with FDR correction."""
    p = []
    for feature in top["feature"]:
        values = X[feature].to_numpy()[core["row"]]
        if len(np.unique(values)) == 2:
            p.append(chi2_contingency(pd.crosstab(core["Community"].to_numpy(), values))[1])
        else:
            p.append(kruskal(*[values[(core["Community"] == c).to_numpy()]
                               for c in sorted(core["Community"].unique())])[1])
    top = top.assign(p_community=p)
    top["p_community_fdr"] = multipletests(p, method="fdr_bh")[1]
    return top


def rank_features(model, features, **stage1_options):
    """Both stages on the training features. Returns the top features (possibly empty)."""
    X = apply_scaler(model.scaler, features.loc[model.subjects])
    _, _, top = stage1(X, model.lens, **stage1_options)
    return top if top.empty else stage2(X, model.core, top)


def community_profiles(model, features, columns):
    """Mean and SD of the chosen columns in each community, in original units."""
    values = features.loc[model.core["Subject"], list(dict.fromkeys(columns))]
    return values.groupby(model.core["Community"].to_numpy()).agg(["mean", "std"]).T
