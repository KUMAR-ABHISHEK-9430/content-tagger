"""Seeded train / val / catalogue_holdout split."""

from __future__ import annotations

import numpy as np
import pandas as pd


def split_films(
    df: pd.DataFrame, exclude_ids: set[str], train: float = 0.8, val: float = 0.1, seed: int = 42
) -> pd.Series:
    """Assign each film to a split; films in ``exclude_ids`` (the gold set) get ``gold``."""
    out = pd.Series("gold", index=df.index, name="split")
    pool = df.index[~df["film_id"].isin(exclude_ids)].to_numpy()
    # sort by film_id first so the split doesn't depend on input row order
    pool = pool[np.argsort(df.loc[pool, "film_id"].to_numpy())]
    rng = np.random.default_rng(seed)
    pool = rng.permutation(pool)
    n_train = int(round(len(pool) * train))
    n_val = int(round(len(pool) * val))
    out[pool[:n_train]] = "train"
    out[pool[n_train : n_train + n_val]] = "val"
    out[pool[n_train + n_val :]] = "catalogue_holdout"
    return out
