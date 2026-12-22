import json
import re

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def get_names(value):
    return " ".join(item["name"] for item in json.loads(value))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    words = [w for w in text.split() if w not in ENGLISH_STOP_WORDS]
    return " ".join(words)

@st.cache_resource
def load_data():
    movies = pd.read_csv("tmdb_5000_movies.csv")
    movies["overview"] = movies["overview"].fillna("")
    movies["genres"] = movies["genres"].fillna("[]").apply(get_names)
    movies["keywords"] = movies["keywords"].fillna("[]").apply(get_names)
    movies = movies.drop_duplicates(subset="title").reset_index(drop=True)

    movies["text"] = movies["overview"] + " " + movies["genres"] + " " + movies["keywords"]
    movies["clean_text"] = movies["text"].apply(clean_text)
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    tfidf_matrix = tfidf.fit_transform(movies["clean_text"])
    similarity = cosine_similarity(tfidf_matrix.astype("float32"))
    return movies, similarity

def recommend(item_name, top_n=5):
    matches = movies[movies["title"].str.lower() == item_name.lower()]
    if matches.empty:
        return pd.DataFrame(columns=["title", "genres", "score"])

    index = matches.index[0]
    scores = pd.Series(similarity[index]).drop(index)
    top = scores.sort_values(ascending=False).head(top_n)

    result = movies.loc[top.index, ["title", "genres"]].copy()
    result["score"] = top.values.round(3)
    return result.reset_index(drop=True)

st.title("Movie Recommendation System")
st.write("Pick a movie you like and get similar ones.")

movies, similarity = load_data()

selected = st.selectbox("Select a movie", sorted(movies["title"]))

if st.button("Recommend"):
    st.subheader("Movies similar to " + selected)
    for number, row in enumerate(recommend(selected).itertuples(), start=1):
        st.write(f"**{number}. {row.title}**")
        st.caption(f"{row.genres} | similarity: {row.score:.3f}")
