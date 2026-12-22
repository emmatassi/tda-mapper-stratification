# TDA Mapper stratification

Python functions to stratify subjects with TDA Mapper graphs, find what characterizes each
group, and map new subjects onto the graph.

- **Tuning** of the cover parameters, without using clinical traits
- **Graph** creation and community detection
- **Traits**: differences between communities, permutation test, community ranks
- **Feature ranking**: features that shape the graph and differ between communities
- **Mapping** of new subjects onto the fixed training graph
- **Replicability** of the community ranks in the new subjects

Start from [`examples/tutorial.ipynb`](examples/tutorial.ipynb): the whole analysis, step by
step, on simulated data.

## Organization

```
tda_stratification/        the functions
├── tuning.py              grid search, subsamples, SNR
├── graph.py               scaling, UMAP, cover, DBSCAN, Mapper graph, save and reload
├── communities.py         Louvain, Asynchronous Fluid Communities, core subjects
├── traits.py              tests, permutations, community ranks
├── feature_ranking.py     top features and community profiles
├── mapping.py             new subjects on the training graph
├── replicability.py       ranks of new subjects compared with training
└── plots.py               tuning heatmap, graph, radar plot, cover, rank comparison
examples/
├── tutorial.ipynb         the analysis, from data to external validation
├── config_example.py      all settings
└── make_example_data.py   simulated data
```

## Installation

Python 3.12 is recommended.

```bash
pip install -r requirements.txt
pip install --no-deps -e .
```

Then open `examples/tutorial.ipynb`.

## Data

- **Features:** one table per feature set, one row per subject, numeric columns, no missing values.
- **Traits:** one table, one column per trait. Missing values are allowed. Traits with two values
  are treated as binary, the others as ordinal; the higher code means trait present or more severe.
- The index of both tables is the subject identifier, which links them.

## Quick start

```python
import tda_stratification as tda

# Training
table = tda.tune_cover(features, resolutions=range(10, 61, 5), gains=[0.6, 0.7, 0.8])
model = tda.fit_graph(features, **tda.best_cover(table))
model = tda.find_communities(model, k=3)
tests, ranks = tda.test_traits(model, traits)
top = tda.rank_features(model, features)

# New subjects
mapping = tda.map_new_subjects(model, new_features)
comparison = tda.compare_ranks(model, ranks, traits, new_traits, mapping)
```

## Functions

| Function | What it does |
|---|---|
| `tune_cover()` | builds graphs on subsamples for each resolution and gain; SNR = mean / SD of the modularity |
| `best_cover()` | combination with the highest SNR |
| `fit_graph()` | robust scaling, 2D UMAP, overlapping hypercubes, DBSCAN in each hypercube. DBSCAN `eps` is computed from the data |
| `find_communities()` | communities of nodes, and core subjects (all their nodes in one community) |
| `test_traits()` | chi-square or Kruskal-Wallis between communities, effect size, permutations, ranks |
| `rank_features()` | features correlated with both UMAP components, then tested between communities with FDR correction |
| `community_profiles()` | mean and SD of the chosen features in each community |
| `map_new_subjects()` | projects new subjects with the training scaler and UMAP, and assigns them to the nearest node among those of their hypercubes, and to its community |
| `compare_ranks()` | checks whether each community keeps the rank it had in training |
| `save_model()`, `load_model()` | save and reload the trained model |

The classes `TDAGraph`, `Community` and `MappingTDA` can also be used directly.

## Good to know

- New subjects outside the cover, or in a hypercube without nodes, are not assigned to any
  community. With UMAP, new subjects can fall at the edge of the embedding: always check how many
  are mapped, with `Mapping_Case` and `plots.plot_cover()`.
- Asynchronous Fluid Communities needs a connected graph. Otherwise use a higher gain, a lower
  resolution or `algorithm="louvain"`.
- For binary traits, a community at exactly 50% receives no rank, and the others are ranked
  without it. Read the ranks together with the percentages (`score`).
- P-values of the traits are not corrected for the number of traits.
- UMAP can give slightly different results on different machines, even with the same seed.
- Saved models and result tables contain subject-level data. `data/`, `results/` and all
  notebooks except the tutorial are ignored by git.

## Origin of the code and citation

The code is based on the TDA package by Stefano Vannoni:

- tuning, modified from [TDA-Tuning](https://github.com/brainpolislab/TDA-Tuning) [1]. The
  selection criterion is different: SNR of the modularity instead of NetSimile distance and
  clustering coefficient.
- mapping, modified from [TDA-Graph-Mapping-Framework](https://github.com/brainpolislab/TDA-Graph-Mapping-Framework)
  [2]. That repository finds the hypercubes of a new sample; the assignment to a node and a
  community, the frontier nodes and the mapping cases are not in it.

The pipeline was developed for: Tassi E, et al. *Clinical stratification of Bipolar Disorder based
on multimodal MRI: a topological data analysis with external validation.* medRxiv, doi: [to be added]

1. Vannoni S, Tassi E, Sampaio IW, Bianchi AM, Maggioni E (2024): A Systematic Approach to Tuning
   Cover Parameters in Mapper for Improved TDA Representation. *IEEE MetroXRAINE 2024*, 377-382.
2. Vannoni S, Tassi E, Sampaio IW, Maggioni E (2025): Exploitation of Mapper Algorithm in
   Neuroimaging Applications: A Novel Framework for Outcomes Prediction. *Topology- and
   Graph-Informed Imaging Informatics*, vol. 15239, Springer, 76-87.

Graphs are built with [KeplerMapper](https://kepler-mapper.scikit-tda.org/).

## Licence

[to be agreed with Stefano Vannoni before publication]

## Contact

Emma Tassi - [emma.tassi@policlinico.mi.it]
