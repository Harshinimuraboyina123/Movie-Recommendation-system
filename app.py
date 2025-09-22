import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# --- Load datasets ---
@st.cache_data
def load_data():
    movies = pd.read_csv("/home/harshini/Desktop/movie_recommender_project/movies.csv")  # updated filename
    movies['year'] = movies['title'].str.extract(r'\((\d{4})\)', expand=False)
    movies['clean_title'] = movies['title'].str.replace(r'\(\d{4}\)', '', regex=True).str.strip()
    movies['genres'] = movies['genres'].fillna('').str.replace('|', ' ')
    movies['tags'] = movies['clean_title'] + ' ' + movies['genres']
    return movies

movies = load_data()

# --- Compute TF-IDF matrix ---
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['tags'])
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
indices = pd.Series(movies.index, index=movies['clean_title']).drop_duplicates()

# --- Recommendation function ---
def get_recommendations(title, topn=5):
    title = title.strip()
    if title not in indices:
        matches = [t for t in indices.index if title.lower() in t.lower()]
        if len(matches) == 1:
            title = matches[0]
        else:
            st.error(f"Movie '{title}' not found. Try one of: {list(indices.index)[:20]}")
            return pd.DataFrame()
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:topn+1]
    movie_indices = [i[0] for i in sim_scores]
    results = movies.iloc[movie_indices][['clean_title','year','genres']].copy()
    results['score'] = [s for (_,s) in sim_scores]
    return results

# --- Streamlit UI ---
st.title("🎬 Movie Recommender System")
st.write("Type a movie name to get top recommendations!")

movie_input = st.text_input("Enter movie title:", "")

if st.button("Recommend"):
    if movie_input:
        recommendations = get_recommendations(movie_input, topn=5)
        if not recommendations.empty:
            st.table(recommendations)
    else:
        st.warning("Please enter a movie title!")
