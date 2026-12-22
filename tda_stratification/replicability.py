"""Are the community ranks of the training set preserved in the mapped subjects?"""
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from .traits import core_values, is_balanced, rank_descending


def insertion_rank(values, reference):
    """Mid-rank of each value once inserted in the sorted training distribution.

    Values outside the training range receive the lowest or highest rank.
    """
    reference = np.sort(reference)
    return (np.searchsorted(reference, values, "left")
            + np.searchsorted(reference, values, "right") + 2) / 2


def compare_ranks(model, ranks, train_traits, new_traits, mapping):
    """One row per significant training trait and community.

    ranks: second output of test_traits(); mapping: output of map_new_subjects().
    Ordinal traits: mean insertion rank. Binary traits: % with the highest code, and Fisher's
    exact test against training. shift = projected - training.
    """
    tables = []
    if len(ranks) == 0:
        return pd.DataFrame()
    for trait, train in ranks.groupby("trait", sort=False):
        if trait not in new_traits:
            continue
        new = pd.DataFrame({"Community": mapping["Best_COM"].to_numpy(),
                            "value": new_traits[trait].loc[mapping["Subject"]].to_numpy()}).dropna()
        reference = core_values(model, train_traits[trait])["value"].to_numpy()
        binary = train["type"].iloc[0] == "binary"
        new["score"] = (100.0 * (new["value"] == reference.max()) if binary
                        else insertion_rank(new["value"].to_numpy(), reference))
        projected = new.groupby("Community")["score"].agg(
            n_projected="size", score_projected="mean").reset_index()
        table = train[["trait", "type", "Community", "n", "score", "rank"]].rename(
            columns={"n": "n_training", "score": "score_training", "rank": "rank_training"}).merge(
            projected, on="Community", how="left")
        rankable = table["score_projected"]
        if binary:
            rankable = rankable.mask(is_balanced(rankable))
        table["rank_projected"] = rank_descending(rankable)
        if rankable.nunique() == 1 and rankable.notna().sum() > 1:
            table["rank_projected"] = np.nan                      # all communities tied
        table["shift"] = table["score_projected"] - table["score_training"]
        table["rank_preserved"] = table["rank_training"] == table["rank_projected"]
        table["fisher_p"] = np.nan
        if binary:
            for i, r in table.dropna(subset=["score_projected"]).iterrows():
                a = round(r["score_training"] * r["n_training"] / 100)
                b = round(r["score_projected"] * r["n_projected"] / 100)
                table.loc[i, "fisher_p"] = fisher_exact([[a, r["n_training"] - a],
                                                         [b, r["n_projected"] - b]])[1]
        tables.append(table)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
