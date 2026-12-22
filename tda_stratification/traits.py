"""Differences between communities in the traits, permutation test and community ranks."""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal, rankdata


def core_values(model, trait):
    """Trait values of the core subjects with available data, matched by subject identifier."""
    missing = model.core.loc[~model.core["Subject"].isin(trait.index), "Subject"]
    if len(missing):
        raise ValueError(f"{len(missing)} training subjects are not in the trait table.")
    df = model.core.assign(value=trait.reindex(model.core["Subject"]).to_numpy())
    return df.dropna(subset=["value"]).sort_values(["Community", "row"])


def rank_descending(values):
    """Rank 1 = highest prevalence or severity; ties share the same rank."""
    return values.round(10).rank(ascending=False, method="min")


def is_balanced(percent):
    """A 50/50 community is not assigned a rank."""
    return np.isclose(percent, 50.0)


def run_test(values, groups, binary):
    """Statistic, p-value, effect size (Cramer's V or epsilon squared)."""
    n, k = len(values), len(np.unique(groups))
    if binary:
        table = pd.crosstab(groups, values)
        chi2, p, _, _ = chi2_contingency(table, correction=False)
        return chi2, p, np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    H, p = kruskal(*[values[groups == g] for g in np.unique(groups)])
    return H, p, (H - k + 1) / (n - k)


def permutation_p(values, groups, binary, observed, rng, n_permutations=1000):
    """Permute trait values across core subjects, with the communities fixed."""
    hits = sum(run_test(rng.permutation(values), groups, binary)[0] >= observed - 1e-12
               for _ in range(n_permutations))
    return (hits + 1) / (n_permutations + 1)


def rank_communities(df, binary):
    """Rank by % of subjects with the highest code (binary) or by mean rank (ordinal)."""
    if binary:
        high = df["value"].max()
        table = df.groupby("Community")["value"].agg(
            n="size", n_high=lambda v: int((v == high).sum())).reset_index()
        table["score"] = 100 * table["n_high"] / table["n"]
        table["rank"] = rank_descending(table["score"].mask(is_balanced(table["score"])))
    else:
        df = df.assign(r=rankdata(df["value"]))
        table = df.groupby("Community").agg(n=("value", "size"), mean=("value", "mean"),
                                            sd=("value", "std"), score=("r", "mean")).reset_index()
        table["rank"] = rank_descending(table["score"])
    return table


def test_traits(model, traits, alpha=0.05, n_permutations=1000, seed_value=42):
    """Test every column of traits (index = subject identifiers).

    Returns (tests, ranks): one row per trait, and the community ranks of significant traits.
    Traits with two values are treated as binary. The p-values are not corrected for the
    number of traits. seed_value can also be a NumPy Generator.
    """
    rng = np.random.default_rng(seed_value)
    tests, ranks, significant = [], [], []
    for trait in traits.columns:
        df = core_values(model, traits[trait])
        values, groups = df["value"].to_numpy(), df["Community"].to_numpy()
        n_values = len(np.unique(values))
        if n_values < 2 or len(np.unique(groups)) < 2:
            continue
        binary = n_values == 2
        stat, p, effect = run_test(values, groups, binary)
        row = {"trait": trait, "type": "binary" if binary else "ordinal", "n": len(df),
               "test": "chi2" if binary else "kruskal", "statistic": stat, "p": p,
               "effect_size": effect, "p_permutation": np.nan}
        tests.append(row)
        if p < alpha:
            significant.append((row, values, groups, binary))
            ranks.append(rank_communities(df, binary).assign(trait=trait, type=row["type"]))
    for row, values, groups, binary in sorted(significant, key=lambda s: s[0]["p"]):
        row["p_permutation"] = permutation_p(values, groups, binary, row["statistic"], rng, n_permutations)
    tests = pd.DataFrame(tests, columns=["trait", "type", "n", "test", "statistic", "p",
                                         "effect_size", "p_permutation"]).sort_values("p")
    ranks = pd.concat(ranks, ignore_index=True) if ranks else pd.DataFrame()
    return tests.reset_index(drop=True), ranks


test_traits.__test__ = False        # not a pytest test
