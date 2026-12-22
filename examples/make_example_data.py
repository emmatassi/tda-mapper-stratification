"""Write simulated tables, to run the tutorial without real data.

Features follow a two-dimensional gradient plus noise. trait_1 (binary) and trait_2 (ordinal)
are linked to the gradient, trait_3 and trait_4 are random. Results have no meaning.
"""
import numpy as np
import pandas as pd

import config_example as cfg

rng = np.random.default_rng(cfg.SEED)
A = [f"A_{i:02d}" for i in range(1, 81)]
B = [f"B_{i:02d}" for i in range(1, 81)]
loadings = rng.normal(0, 0.8, size=(2, len(A) + len(B)))
cfg.DATA_DIR.mkdir(exist_ok=True)

for split, n in (("train", 130), ("test", 45), ("validation", 40)):
    subjects = pd.Index([f"{split}_{i:03d}" for i in range(1, n + 1)], name="subject")
    latent = rng.uniform(-1, 1, size=(n, 2))
    X = pd.DataFrame(latent @ loadings + rng.normal(size=(n, loadings.shape[1])),
                     columns=A + B, index=subjects)
    covariates = pd.DataFrame({"age": rng.normal(45, 11, n).round(), "sex": rng.integers(0, 2, n)},
                              index=subjects)
    for name, columns in (("set_A", A), ("set_B", B), ("set_AB", A + B)):
        X[columns].join(covariates).to_csv(cfg.DATA_DIR / f"{name}_{split}.csv")
    level = np.digitize(latent[:, 0], [-0.33, 0.33])
    pd.DataFrame({"trait_1": rng.binomial(1, 0.15 + 0.3 * level),
                  "trait_2": np.clip(level + rng.integers(0, 3, n), 0, 4),
                  "trait_3": rng.integers(0, 2, n),
                  "trait_4": rng.integers(0, 4, n)}, index=subjects).to_csv(
        cfg.DATA_DIR / f"traits_{split}.csv")
print(f"Simulated tables written to {cfg.DATA_DIR.name}/")
