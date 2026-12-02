from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from recommender import Recommender

DATA = Path(__file__).parent / "data"

st.set_page_config(page_title="Anime Recommender", page_icon="🎌", layout="wide")


@st.cache_resource(show_spinner="Loading anime data…")
def load():
    return Recommender.from_files(DATA / "anime.csv", DATA / "cf_neighbors.csv.gz")


rec = load()
anime = rec.anime

# Options are row numbers so duplicate titles stay distinct; most popular first
by_popularity = anime["members"].fillna(0).sort_values(ascending=False).index.tolist()


def label(i):
    row = anime.loc[i]
    return f"{row['name']}  ·  {row['type']}"


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Filters")
    n = st.slider("Number of recommendations", 5, 30, 10)
    all_types = sorted(anime["type"].unique())
    types = st.multiselect("Type", all_types, placeholder="Any type")
    min_rating = st.slider("Minimum rating", 0.0, 10.0, 0.0, 0.5)
    min_members = st.select_slider("Minimum members (popularity)",
                                   options=[0, 1_000, 5_000, 10_000, 50_000, 100_000, 250_000],
                                   value=1_000, format_func=lambda x: f"{x:,}")
    hide_adult = st.toggle("Hide adult titles", value=True)

    st.header("Ranking")
    diversity = st.slider("Variety", 0.0, 0.6, 0.2, 0.05,
                          help="Higher = fewer near-duplicates (e.g. sequels of the same show).")
    alpha = st.slider("Similarity vs. quality", 0.5, 1.0, 0.85, 0.05,
                      help="1.0 = rank purely by similarity; lower values favour well-rated, popular titles.")
    if rec.has_cf:
        w_cf = st.slider("Use viewer ratings (collaborative filtering)", 0.0, 1.0, 0.6, 0.1,
                         help="0 = genres and type only. Higher = more weight on what people who liked "
                              "your picks also rated highly.")
    else:
        w_cf = 0.0
        st.caption("Viewer-rating mode is off: `data/cf_neighbors.csv.gz` not found.")

# ------------------------------------------------------------------- header
st.title("🎌 Anime Recommender")
st.write("Pick one or more anime you like, and get recommendations based on genres, type, "
         + ("viewer ratings " if rec.has_cf else "")
         + "and overall quality.")

tab_rec, tab_top, tab_about = st.tabs(["Recommendations", "Top rated", "How it works"])

# ---------------------------------------------------------- recommendations
with tab_rec:
    picks = st.multiselect("Anime you like", options=by_popularity, format_func=label,
                           max_selections=5, placeholder="Start typing a title, e.g. Death Note")

    if not picks:
        st.info("Choose at least one anime to get started.")
    else:
        res = rec.recommend(picks, n=n, alpha=alpha, diversity=diversity,
                            exclude_genres=("hentai",) if hide_adult else (),
                            types=types or None, min_members=min_members,
                            min_rating=min_rating or None, w_cf=w_cf)
        if res.empty:
            st.warning("No titles match these filters. Try loosening them in the sidebar.")
        else:
            st.subheader(f"Because you like {', '.join(anime.loc[i, 'name'] for i in picks)}")
            for start in range(0, len(res), 2):
                cols = st.columns(2)
                for k, (col, (_, r)) in enumerate(zip(cols, res.iloc[start:start + 2].iterrows())):
                    with col.container(border=True):
                        st.markdown(f"**{start + k + 1}. {r['name']}**")
                        eps = "?" if pd.isna(r["episodes"]) else int(r["episodes"])
                        rating = "–" if pd.isna(r["rating"]) else f"{r['rating']:.2f}"
                        members = "–" if pd.isna(r["members"]) else f"{int(r['members']):,}"
                        st.caption(f"{r['type']} · {eps} episodes · ⭐ {rating} · 👥 {members}")
                        if r["shared_genres"]:
                            st.markdown("Shares: " + " ".join(f"`{g}`" for g in r["shared_genres"].split(", ")))
                        st.progress(float(max(0.0, min(1.0, r["similarity"]))),
                                    text=f"Genre match {r['similarity']:.0%}"
                                    + (f" · viewer match {r['cf_similarity']:.2f}" if w_cf > 0 else ""))
                        with st.expander("All genres"):
                            st.write(r["genre"])

            with st.expander("Show as table / download"):
                st.dataframe(res, hide_index=True, width="stretch")
                st.download_button("Download CSV", res.to_csv(index=False).encode(),
                                   "recommendations.csv", "text/csv")

# ---------------------------------------------------------------- top rated
with tab_top:
    st.write("Ranked by a weighted rating that balances average score with number of members, "
             "so titles with only a handful of votes don't top the list.")
    genres = sorted(g.title() for g in rec.genre_idx)
    pick_genre = st.selectbox("Genre", ["All"] + genres)
    mask = pd.Series(True, index=anime.index)
    if pick_genre != "All":
        mask &= np.array([pick_genre.lower() in gs for gs in rec.genre_list])
    if hide_adult:
        mask &= np.array(["hentai" not in gs for gs in rec.genre_list])
    if types:
        mask &= anime["type"].isin(types)
    top = anime[mask]
    st.dataframe(top.nlargest(25, "weighted_rating")[["name", "type", "episodes", "rating", "members", "genre"]],
                 hide_index=True, width="stretch")

# -------------------------------------------------------------------- about
with tab_about:
    st.markdown(f"""
**Data:** {len(anime):,} anime from the Kaggle *Anime Recommendations Database*.

**1. Content similarity.** Each anime is a vector of its genres (TF-IDF weighted, so rare genres
like *Josei* count more than common ones like *Comedy*) plus its type (TV, Movie, OVA…). Similarity
is the cosine between your picks' average vector and every other title.

**2. Viewer ratings (collaborative filtering).** {"Two anime are similar when the same users rate both above their own average. Neighbours are precomputed from ~7.8M ratings. Titles with few ratings are trusted less." if rec.has_cf else "Not loaded in this deployment."}

**3. Quality re-rank.** Scores are blended with a Bayesian weighted rating (the IMDb formula) using
member counts, so obscure titles with very few votes don't dominate.

**4. Variety.** Maximal marginal relevance (MMR) stops the list from filling up with sequels of one show.
""")
