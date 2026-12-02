"""Run once on your own computer to turn the large rating.csv (~110 MB, too big
for GitHub) into a small file of each anime's most similar titles by user ratings.

    python build_cf.py                      # reads data/rating.csv, writes data/cf_neighbors.csv.gz
    python build_cf.py path/to/rating.csv   # if your file is elsewhere
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

TOP_K = 50          # neighbours kept per anime
MIN_RATERS = 5      # ignore anime with fewer ratings than this
CHUNK = 500         # anime processed per batch (lower it if you run out of memory)

HERE = Path(__file__).parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data" / "rating.csv"
out = HERE / "data" / "cf_neighbors.csv.gz"

t0 = time.time()
print(f"Reading {src} ...")
r = pd.read_csv(src, usecols=["user_id", "anime_id", "rating"],
                dtype={"user_id": "int32", "anime_id": "int32", "rating": "int8"})
r = r[r["rating"] > 0]                      # -1 = watched but not rated
r["centred"] = (r["rating"] - r.groupby("user_id")["rating"].transform("mean")).astype("float32")

u_codes, _ = pd.factorize(r["user_id"])
a_codes, anime_ids = pd.factorize(r["anime_id"])
R = sp.csc_matrix((r["centred"].values, (u_codes, a_codes)),
                  shape=(u_codes.max() + 1, len(anime_ids)))
R.eliminate_zeros()
raters = np.diff(R.indptr)
norm = np.sqrt(np.asarray(R.multiply(R).sum(axis=0)).ravel())
norm[norm == 0] = 1
Rn = (R @ sp.diags(1 / norm)).tocsc().astype(np.float32)
RnT = Rn.T.tocsr()
print(f"{len(r):,} ratings, {R.shape[0]:,} users, {R.shape[1]:,} anime")

eligible = raters >= MIN_RATERS
parts = []
for start in range(0, R.shape[1], CHUNK):
    cols = np.arange(start, min(start + CHUNK, R.shape[1]))
    S = (RnT @ Rn[:, cols]).toarray()       # all anime x this chunk (cosine)
    S[~eligible, :] = -np.inf
    S[cols, np.arange(len(cols))] = -np.inf  # not its own neighbour
    k = min(TOP_K, S.shape[0] - 1)
    top = np.argpartition(-S, k, axis=0)[:k]
    for j, c in enumerate(cols):
        if not eligible[c]:
            continue
        nb = top[:, j]
        sims = S[nb, j]
        keep = np.isfinite(sims) & (sims > 0)
        parts.append(pd.DataFrame({"anime_id": anime_ids[c], "neighbor_id": anime_ids[nb[keep]],
                                   "cf_sim": sims[keep].round(4), "raters": raters[c]}))
    print(f"  {cols[-1] + 1:,}/{R.shape[1]:,} anime done")

res = pd.concat(parts, ignore_index=True)
out.parent.mkdir(exist_ok=True)
res.to_csv(out, index=False, compression="gzip")
print(f"Wrote {len(res):,} rows to {out} ({out.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")
