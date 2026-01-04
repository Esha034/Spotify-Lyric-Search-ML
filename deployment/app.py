import streamlit as st
import pandas as pd
import joblib
import re
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords

import nltk
import os

nltk_data_path = os.path.join(os.path.dirname(__file__), "..", "nltk_data")
nltk.data.path.append(nltk_data_path)

try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", download_dir=nltk_data_path)
    stop_words = set(stopwords.words("english"))


def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

# Load data and model
df = pd.read_csv("data/Spotify Million Song Dataset_exported.csv")
vectorizer = joblib.load("model/vectorizer.pkl")
tfidf_matrix = joblib.load("model/tfidf_matrix.pkl")

st.title("🎵 Spotify Lyric Search Engine")
st.markdown(
    " **Enter a short lyrics snippet to identify the most relevant song and artist.**"
)

query = st.text_area("Enter lyrics snippet")

if st.button("Search"):
    if query.strip() == "":
        st.warning("Please enter lyrics")
    else:
        query_clean = clean_text(query)
        query_vec = vectorizer.transform([query_clean])
        similarity = cosine_similarity(query_vec, tfidf_matrix).flatten()
        top_indices = similarity.argsort()[-5:][::-1]
        results = df.iloc[top_indices][['artist', 'song']]
        st.subheader("Top Matching Songs")
        st.table(results.reset_index(drop=True))

