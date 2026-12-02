# Anime Recommender (Streamlit)

Pick anime you like and get recommendations based on genres, type, viewer ratings and overall quality.

- **Content-based:** TF-IDF-weighted genres and type, cosine similarity
- **Collaborative filtering:** item-item similarity from ~7.8M user ratings (precomputed)
- **Quality re-rank:** Bayesian weighted rating, so titles with very few votes don't dominate
- **Variety:** MMR re-ranking so the list isn't all sequels of one show
- Filters for type, rating, popularity and adult content

Data: [Anime Recommendations Database (Kaggle)](https://www.kaggle.com/datasets/CooperUnion/anime-recommendations-database)

## Project layout

```
app.py                  Streamlit page
recommender.py          recommendation logic
build_cf.py             one-time script: rating.csv -> data/cf_neighbors.csv.gz
requirements.txt
data/
  anime.csv             from Kaggle
  cf_neighbors.csv.gz   made by build_cf.py (small enough for GitHub)
  rating.csv            from Kaggle, NOT uploaded (too big; ignored by .gitignore)
```

## Run it on your own computer

```bash
pip install -r requirements.txt
python build_cf.py            # once; takes a few minutes; skip it to run without viewer ratings
streamlit run app.py
```

It opens at http://localhost:8501.

## Put it online (Streamlit Community Cloud, free)

1. Create a new **public** repository on GitHub, e.g. `anime-recommender`.
2. Upload everything in this folder **except `data/rating.csv`**. Make sure `data/anime.csv` and
   `data/cf_neighbors.csv.gz` are included.
3. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**, then
   **Deploy a public app from GitHub**.
4. Choose your repository, branch `main`, main file path `app.py`, and click **Deploy**.

After a minute or two you get a link like `https://<your-app>.streamlit.app` to share or put on your CV.
Every time you push a change to GitHub, the app updates itself.
