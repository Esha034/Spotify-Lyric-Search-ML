# Spotify Lyric Search Engine (ML + NLP)

An NLP-based Machine Learning application that identifies the Song Title and Artist from a small snippet of song lyrics.
The system uses TF-IDF vectorization and cosine similarity to find the most relevant matches and is deployed using Streamlit.

## Problem Statement

Music platforms often allow users to search songs using partial lyrics.
This project aims to replicate that functionality by building a text-identification model that predicts the most relevant song and artist when a user provides a short lyrics snippet.

## Technologies Used

Python

Natural Language Processing (NLP)

TF-IDF Vectorization

Cosine Similarity

scikit-learn

NLTK

Streamlit

Git & GitHub

## Dataset

Spotify Songs Lyrics Dataset (50k+ songs)
Link:- https://www.kaggle.com/datasets/joebeachcapital/57651-spotify-songs
### Columns used:

artist

song

text (lyrics)

The dataset is included in the repository for reproducibility.

## Approach & Methodology
1️ Text Preprocessing

Converted text to lowercase

Removed punctuation and special characters

Tokenized lyrics

Removed English stopwords using NLTK

2️ Feature Engineering

Applied TF-IDF Vectorization to convert lyrics into numerical features

Limited features to improve performance and efficiency

3️ Similarity Modeling

Used Cosine Similarity to compare user input with existing song lyrics

Ranked songs based on similarity score

Returned top matching results

4️ Deployment

Built an interactive UI using Streamlit

Users can enter lyrics and instantly get predictions

## 📁 Project Structure
Spotify-Lyric-Search-ML/
│
├── data/
│   └── Spotify Million Song Dataset_exported.csv
│
├── notebooks/
│   └── lyric_model_training.ipynb
│
├── model/
│   ├── vectorizer.pkl
│   └── tfidf_matrix.pkl
│
├── deployment/
│   └── app.py
│
├── requirements.txt
├── README.md
└── .gitignore

## Installation & Execution (IMPORTANT)
🔹 Step 1: Clone the Repository
git clone https://github.com/Esha034/Spotify-Lyric-Search-ML.git
cd Spotify-Lyric-Search-ML

🔹 Step 2: Create Virtual Environment
python -m venv venv

🔹 Step 3: Activate Virtual Environment

Windows

venv\Scripts\activate

🔹 Step 4: Install Dependencies
pip install -r requirements.txt

🔹 Step 5: Run Streamlit Application
streamlit run deployment/app.py


The app will open in your browser at:

http://localhost:8501

## Results

Successfully identifies correct songs for partial lyric inputs

Efficient and fast retrieval using vector similarity

Clean and user-friendly interface

## Future Improvements

Replace TF-IDF with word embeddings (Word2Vec / FastText)

Use transformer-based embeddings (BERT)

Add fuzzy search and typo handling

Host large datasets externally (Git LFS / cloud storage)

## Author

Eshani Banik
BTech(CSE-AIML)
