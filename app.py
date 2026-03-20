import streamlit as st
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

# ─────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide"
)

# ─────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Sans:wght@300;400;500&display=swap');

/* Background */
.stApp {
    background-color: #0a0a0f;
    color: #f0ece4;
}

/* Hide default header */
header { visibility: hidden; }

/* Hero title */
.hero-title {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 5rem;
    letter-spacing: 4px;
    color: #f0ece4;
    line-height: 1;
    margin-bottom: 0;
}

.hero-sub {
    font-family: 'DM Sans', sans-serif;
    font-weight: 300;
    font-size: 1rem;
    color: #888;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-top: 0.3rem;
    margin-bottom: 2.5rem;
}

.accent {
    color: #e8c547;
}

/* Section label */
.section-label {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.7rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #555;
    margin-bottom: 0.4rem;
}

/* Movie card */
.movie-card {
    background: #13131a;
    border: 1px solid #1e1e2a;
    border-radius: 8px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.7rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    transition: border-color 0.2s;
}

.movie-card:hover {
    border-color: #e8c547;
}

.movie-rank {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.8rem;
    color: #2a2a35;
    min-width: 2.5rem;
}

.movie-title {
    font-family: 'DM Sans', sans-serif;
    font-size: 1rem;
    font-weight: 500;
    color: #f0ece4;
    flex: 1;
    padding: 0 1rem;
}

.movie-genre {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.75rem;
    color: #555;
    flex: 1;
    padding: 0 1rem;
}

.score-bar-wrap {
    min-width: 120px;
    text-align: right;
}

.score-label {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.1rem;
    color: #e8c547;
}

.score-bar {
    height: 3px;
    background: #1e1e2a;
    border-radius: 2px;
    margin-top: 4px;
}

.score-fill {
    height: 3px;
    background: #e8c547;
    border-radius: 2px;
}

/* Divider */
.divider {
    border: none;
    border-top: 1px solid #1e1e2a;
    margin: 2rem 0;
}

/* Weight label */
.weight-row {
    display: flex;
    justify-content: space-between;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.75rem;
    color: #555;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-top: 0.3rem;
}

/* Streamlit widget overrides */
.stSelectbox > div > div {
    background-color: #13131a !important;
    border: 1px solid #1e1e2a !important;
    color: #f0ece4 !important;
    border-radius: 6px !important;
}

div[data-baseweb="select"] {
    background-color: #13131a !important;
}

.stSlider > div > div > div > div {
    background-color: #e8c547 !important;
}

</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
#  LOAD DATA & MODELS (cached)
# ─────────────────────────────────────────
@st.cache_resource
def load_everything():
    movies  = pd.read_csv("data/movies.csv")
    ratings = pd.read_csv("data/ratings.csv")

    # Content-Based
    movies["genre_text"] = movies["genres"].str.replace("|", " ")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(movies["genre_text"], show_progress_bar=False)
    cosine_sim = cosine_similarity(embeddings)

    # Collaborative
    user_item_matrix = (
        ratings.pivot_table(index="userId", columns="movieId", values="rating")
               .fillna(0)
    )
    svd = TruncatedSVD(n_components=50, random_state=42)
    matrix_svd = svd.fit_transform(user_item_matrix)
    collab_sim = cosine_similarity(matrix_svd)

    return movies, ratings, cosine_sim, user_item_matrix, collab_sim


movies, ratings, cosine_sim, user_item_matrix, collab_sim = load_everything()

# Genre list for filter
all_genres = sorted(set(
    g for genres in movies["genres"].dropna()
    for g in genres.split("|")
))


# ─────────────────────────────────────────
#  HYBRID RECOMMENDER
# ─────────────────────────────────────────
def get_hybrid_recommendations(title, weight=0.5, genre_filter=None):
    # Content scores
    idx = movies[movies["title"] == title].index[0]
    content_scores = cosine_sim[idx]

    # Collab scores
    movie_id = movies[movies["title"] == title]["movieId"].values[0]
    liked_by = ratings[
        (ratings["movieId"] == movie_id) & (ratings["rating"] >= 4)
    ]["userId"].values

    user_indices = [
        user_item_matrix.index.get_loc(u)
        for u in liked_by if u in user_item_matrix.index
    ]

    if len(user_indices) == 0:
        collab_scores = np.zeros(len(movies))
    else:
        sim_users    = collab_sim[user_indices].mean(axis=0)
        top_users    = sim_users.argsort()[::-1][:50]
        user_ratings = user_item_matrix.iloc[top_users].mean(axis=0)
        collab_scores = movies["movieId"].map(user_ratings).fillna(0).values

    # Normalize
    def normalize(s):
        mn, mx = s.min(), s.max()
        return s if mx == mn else (s - mn) / (mx - mn)

    content_norm = normalize(content_scores)
    collab_norm  = normalize(collab_scores)

    # Hybrid
    hybrid_scores = weight * content_norm + (1 - weight) * collab_norm

    result = movies.copy()
    result["hybrid_score"] = hybrid_scores
    result = result[result["title"] != title]

    # Genre filter
    if genre_filter and genre_filter != "All":
        result = result[result["genres"].str.contains(genre_filter, na=False)]

    top10 = result.sort_values("hybrid_score", ascending=False).head(10)
    return top10[["title", "genres", "hybrid_score"]].reset_index(drop=True)


# ─────────────────────────────────────────
#  UI
# ─────────────────────────────────────────

# Hero
st.markdown('<p class="hero-title">CINE<span class="accent">MATCH</span></p>', unsafe_allow_html=True)
st.markdown('<p class="hero-sub">AI-Powered Movie Recommendation System</p>', unsafe_allow_html=True)

# Controls row
col1, col2, col3 = st.columns([3, 2, 2])

with col1:
    st.markdown('<p class="section-label">Enter a movie you like</p>', unsafe_allow_html=True)
    movie_list = sorted(movies["title"].tolist())
    selected_movie = st.selectbox("", movie_list, label_visibility="collapsed")

with col2:
    st.markdown('<p class="section-label">Filter by genre</p>', unsafe_allow_html=True)
    genre_options = ["All"] + all_genres
    selected_genre = st.selectbox("", genre_options, label_visibility="collapsed")

with col3:
    st.markdown('<p class="section-label">Recommendation weight</p>', unsafe_allow_html=True)
    weight = st.slider("", 0.0, 1.0, 0.5, 0.05, label_visibility="collapsed")
    st.markdown(f"""
    <div class="weight-row">
        <span>← Collaborative</span>
        <span>Content →</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# Results
if selected_movie:
    results = get_hybrid_recommendations(selected_movie, weight=weight, genre_filter=selected_genre)

    if results.empty:
        st.markdown('<p style="color:#555; font-family: DM Sans;">No results found for the selected genre filter.</p>', unsafe_allow_html=True)
    else:
        st.markdown(f'<p class="section-label">Top recommendations based on &nbsp;<span style="color:#e8c547">{selected_movie}</span></p>', unsafe_allow_html=True)

        for i, row in results.iterrows():
            score_pct = int(row["hybrid_score"] * 100)
            genre_display = row["genres"].replace("|", " · ")
            st.markdown(f"""
            <div class="movie-card">
                <div class="movie-rank">0{i+1}</div>
                <div>
                    <div class="movie-title">{row['title']}</div>
                    <div class="movie-genre">{genre_display}</div>
                </div>
                <div class="score-bar-wrap">
                    <div class="score-label">{score_pct}%</div>
                    <div class="score-bar">
                        <div class="score-fill" style="width:{score_pct}%"></div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
