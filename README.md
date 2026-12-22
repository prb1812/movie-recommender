# Movie Recommendation System

A content-based movie recommender built with TF-IDF and cosine similarity, with a Streamlit interface.

## Dataset
TMDB 5000 Movie Dataset: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

Only `tmdb_5000_movies.csv` is needed.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Render
- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

## Live app
Add the URL here
