"""Anime recommender: content-based (genres + type) with an optional
collaborative-filtering layer from precomputed neighbours (see build_cf.py)."""
from __future__ import annotations

import difflib
import html
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

TYPE_WEIGHT = 0.3


def _normalise_title(x: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(x).lower())


def _l2_normalise(M):
    n = np.sqrt(np.asarray(M.multiply(M).sum(axis=1)).ravel())
    n[n == 0] = 1
    return sp.diags(1 / n) @ M


@dataclass
class Recommender:
    anime: pd.DataFrame
    genre_list: list
    genre_idx: dict
    G: sp.csr_matrix
    X: sp.csr_matrix
    cf: sp.csr_matrix | None = None        # item x item, top-K CF similarities
    n_raters: np.ndarray | None = None

    # ------------------------------------------------------------------ build
    @classmethod
    def from_files(cls, anime_csv: str | Path, cf_csv: str | Path | None = None) -> "Recommender":
        anime = pd.read_csv(anime_csv)
        anime["name"] = anime["name"].astype(str).map(html.unescape).str.strip()
        anime["genre"] = anime["genre"].fillna("").str.strip()
        anime["type"] = anime["type"].fillna("").str.strip().replace("", "Unknown")
        for col in ["rating", "episodes", "members"]:
            anime[col] = pd.to_numeric(anime[col], errors="coerce")
        anime = anime[anime["genre"] != ""].reset_index(drop=True)

        genre_list = [[g.strip().lower() for g in s.split(",") if g.strip()] for s in anime["genre"]]
        all_genres = sorted({g for gs in genre_list for g in gs})
        genre_idx = {g: j for j, g in enumerate(all_genres)}

        rows = [i for i, gs in enumerate(genre_list) for _ in set(gs)]
        cols = [genre_idx[g] for gs in genre_list for g in set(gs)]
        G = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(anime), len(all_genres)))

        idf = np.log(G.shape[0] / np.asarray(G.sum(axis=0)).ravel())
        type_levels = sorted(anime["type"].unique())
        t_idx = anime["type"].map({t: j for j, t in enumerate(type_levels)}).values
        Tm = sp.csr_matrix((np.ones(len(anime)), (np.arange(len(anime)), t_idx)),
                           shape=(len(anime), len(type_levels)))
        X = _l2_normalise(sp.hstack([_l2_normalise(G @ sp.diags(idf)),
                                     TYPE_WEIGHT * _l2_normalise(Tm)]).tocsr()).tocsr()

        # Bayesian weighted rating -> 0-1 quality score
        C, m = anime["rating"].mean(), anime["members"].median()
        v, R = anime["members"].fillna(0), anime["rating"].fillna(C)
        wr = v / (v + m) * R + m / (v + m) * C
        anime["weighted_rating"] = wr
        anime["quality"] = (wr - wr.min()) / (wr.max() - wr.min())
        anime["name_key"] = anime["name"].map(_normalise_title)

        rec = cls(anime, genre_list, genre_idx, G, X)
        if cf_csv is not None and Path(cf_csv).exists():
            rec._load_cf(cf_csv)
        return rec

    def _load_cf(self, cf_csv):
        nb = pd.read_csv(cf_csv)
        id_to_row = pd.Series(self.anime.index.values, index=self.anime["anime_id"])
        id_to_row = id_to_row[~id_to_row.index.duplicated()]
        nb = nb[nb["anime_id"].isin(id_to_row.index) & nb["neighbor_id"].isin(id_to_row.index)]
        n = len(self.anime)
        self.cf = sp.csr_matrix((nb["cf_sim"].values,
                                 (id_to_row.loc[nb["anime_id"]].values,
                                  id_to_row.loc[nb["neighbor_id"]].values)), shape=(n, n))
        raters = nb.drop_duplicates("anime_id").set_index("anime_id")["raters"]
        self.n_raters = (self.anime["anime_id"].map(raters).fillna(0).astype(int).values)

    @property
    def has_cf(self) -> bool:
        return self.cf is not None

    # ----------------------------------------------------------------- lookup
    def find(self, title) -> int:
        if isinstance(title, (int, np.integer)):
            return int(title)
        key = _normalise_title(title)
        a = self.anime
        hits = np.flatnonzero(a["name_key"].values == key)
        if not len(hits):
            hits = np.flatnonzero(a["name_key"].str.contains(key, regex=False).values)
        if not len(hits):
            close = difflib.get_close_matches(key, a["name_key"].tolist(), n=5, cutoff=0.8)
            hits = np.flatnonzero(a["name_key"].isin(close).values)
        if not len(hits):
            raise KeyError(f"No anime found matching '{title}'.")
        hits = hits[np.argsort(-a["members"].fillna(0).values[hits], kind="stable")]
        return int(hits[0])

    # -------------------------------------------------------------- recommend
    def recommend(self, titles, n=10, alpha=0.85, exclude_genres=("hentai",), types=None,
                  min_members=0, min_rating=None, diversity=0.2, w_cf=0.0, min_raters=30):
        """w_cf > 0 blends in collaborative filtering (needs cf neighbours loaded)."""
        if isinstance(titles, (str, int, np.integer)):
            titles = [titles]
        idx = [self.find(t) for t in titles]
        a = self.anime

        q = np.asarray(self.X[idx].mean(axis=0)).ravel()
        content_sim = self.X @ (q / np.linalg.norm(q))

        ok = np.ones(len(a), dtype=bool)
        ok[idx] = False
        bad = [self.genre_idx[g.lower()] for g in (exclude_genres or []) if g.lower() in self.genre_idx]
        if bad:
            ok &= np.asarray(self.G[:, bad].sum(axis=1)).ravel() == 0
        if types:
            ok &= a["type"].isin(types).values
        if min_members > 0:
            ok &= a["members"].fillna(0).values >= min_members
        if min_rating is not None:
            ok &= a["rating"].fillna(-1).values >= min_rating
        if not ok.any():
            return a.iloc[0:0]

        cf_sim = np.zeros(len(a))
        if w_cf > 0 and self.has_cf:
            cf_sim = np.asarray(self.cf[idx].mean(axis=0)).ravel()

            def scale01(x, ref):
                x = np.maximum(x, 0)
                mx = x[ref].max() if ref.any() else 0
                return x / mx if mx > 0 else x
            content_s = scale01(content_sim, ok)
            cf_s = scale01(cf_sim, ok & (self.n_raters >= 1))
            cf_shrunk = cf_s * self.n_raters / (self.n_raters + min_raters)
            w = w_cf if self.n_raters[idx].min() >= min_raters else 0.0
            sim = w * cf_shrunk + (1 - w) * content_s
        else:
            sim = content_sim

        score = alpha * sim + (1 - alpha) * a["quality"].values
        score[~ok] = -np.inf

        pool_size = min(int(ok.sum()), max(n * 5, 50))
        pool = np.argsort(-score, kind="stable")[:pool_size]
        if diversity > 0 and n > 1:
            P = self.X[pool]
            pool_sim = (P @ P.T).toarray()
            chosen, max_red = [0], pool_sim[:, 0].copy()
            while len(chosen) < min(n, pool_size):
                mmr = (1 - diversity) * score[pool] - diversity * max_red
                mmr[chosen] = -np.inf
                nxt = int(np.argmax(mmr))
                chosen.append(nxt)
                max_red = np.maximum(max_red, pool_sim[:, nxt])
            picks = pool[chosen]
        else:
            picks = pool[:n]

        query_genres = {g for i in idx for g in self.genre_list[i]}
        out = a.loc[picks, ["anime_id", "name", "type", "episodes", "rating", "members", "genre"]].copy()
        out["similarity"] = content_sim[picks].round(3)
        out["cf_similarity"] = cf_sim[picks].round(3)
        out["score"] = score[picks].round(3)
        out["shared_genres"] = [", ".join(g.title() for g in self.genre_list[i] if g in query_genres)
                                for i in picks]
        return out.reset_index(drop=True)
