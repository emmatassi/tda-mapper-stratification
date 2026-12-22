"""Settings of the tutorial. For your own analysis, copy this file and change the values."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"            # input tables (ignored by git)
RESULTS_DIR = HERE / "results"      # outputs, some with subject-level data (ignored by git)
SEED = 42

# One analysis for each feature set
FEATURE_SETS = ["set_A", "set_B", "set_AB"]

# --- Graph ------------------------------------------------------------------
# DBSCAN eps is not here: it is computed from the data
GRAPH = dict(metric="chebyshev", min_samples=3, n_neighbors=25)

# --- STEP 1: tuning of the cover ---------------------------------------------
# Small grid, to run the tutorial in a few minutes
RESOLUTIONS = [10, 15, 20]          # n_cubes
GAINS = [0.60, 0.70, 0.80]          # perc_overlap
N_BOOTSTRAP = 5
# Full grid, for a real analysis:
# RESOLUTIONS = list(range(10, 61, 5))
# GAINS = [round(0.30 + 0.05 * i, 2) for i in range(11)]
# N_BOOTSTRAP = 10
BOOTSTRAP_RATIO = 0.70
MIN_MODULARITY = 0.3                # SNR is 0 at or below this mean modularity

# --- STEP 2: communities ------------------------------------------------------
N_COMMUNITIES = 3
MIN_COMMUNITY_SIZE = 5              # minimum number of core subjects

# --- STEP 4: traits -----------------------------------------------------------
ALPHA = 0.05
N_PERMUTATIONS = 1000

# --- STEP 5: feature ranking --------------------------------------------------
TOP_FRACTION = 0.10
COVARIATES = ["age", "sex"]         # added to the description of the communities
