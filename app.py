import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="CineMatch — Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 700;
        color: #E50914;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #6c757d;
        margin-bottom: 1.5rem;
    }
    .movie-card {
        background-color: #1c1f26;
        border: 1px solid #2d333b;
        border-radius: 10px;
        padding: 12px;
        margin-bottom: 16px;
        color: #f0f6fc;
        height: 100%;
    }
    .movie-title {
        font-size: 1.05rem;
        font-weight: 600;
        margin-top: 8px;
        margin-bottom: 4px;
        color: #ffffff;
    }
    .movie-meta {
        font-size: 0.85rem;
        color: #9ba3b0;
        margin-bottom: 6px;
    }
    .match-badge {
        display: inline-block;
        background-color: #E50914;
        color: white;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 6px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# Data Loading & Preprocessing (Cached)
# ---------------------------------------------------------
@st.cache_data
def load_and_prepare_data(csv_path: str = "mymoviedb.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path, lineterminator="\n")
    df["Release_Date"] = pd.to_datetime(df["Release_Date"], errors="coerce")
    df["Year"] = df["Release_Date"].dt.year.fillna(0).astype(int)
    df["Overview"] = df["Overview"].fillna("")
    df["Genre"] = df["Genre"].fillna("Unknown")
    df["Original_Language"] = df["Original_Language"].fillna("en")
    df["Poster_Url"] = df["Poster_Url"].fillna("")

    # Build combined text feature for TF-IDF content similarity
    df["content"] = (
        df["Title"].astype(str)
        + " "
        + df["Genre"].astype(str).str.replace(",", " ", regex=False)
        + " "
        + df["Genre"].astype(str).str.replace(",", " ", regex=False)
        + " "
        + df["Overview"].astype(str)
    )
    df = df.reset_index(drop=True)
    return df


@st.cache_resource
def build_tfidf_model(content_series: pd.Series):
    vectorizer = TfidfVectorizer(stop_words="english", max_features=10000, ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(content_series)
    return vectorizer, tfidf_matrix


def get_recommendations(
    selected_title: str,
    df: pd.DataFrame,
    tfidf_matrix,
    top_n: int = 8,
    min_rating: float = 0.0,
    language_filter: str = "All",
) -> pd.DataFrame:
    matches = df[df["Title"] == selected_title]
    if matches.empty:
        return pd.DataFrame()

    # Use the highest-popularity entry if duplicate titles exist
    idx = matches["Popularity"].idxmax()

    # Compute cosine similarity scores against all movies (memory efficient)
    cosine_scores = linear_kernel(tfidf_matrix[idx : idx + 1], tfidf_matrix).flatten()

    # Exclude the selected movie itself
    sim_df = df.copy()
    sim_df["Similarity"] = cosine_scores
    sim_df = sim_df[sim_df.index != idx]

    # Drop duplicate titles keeping the highest similarity
    sim_df = sim_df.sort_values(by="Similarity", ascending=False).drop_duplicates(subset=["Title"])

    # Apply sidebar filters
    if min_rating > 0:
        sim_df = sim_df[sim_df["Vote_Average"] >= min_rating]
    if language_filter != "All":
        sim_df = sim_df[sim_df["Original_Language"] == language_filter]

    return sim_df.head(top_n)


# ---------------------------------------------------------
# Load Dataset & Model
# ---------------------------------------------------------
df = load_and_prepare_data("mymoviedb.csv")
_, tfidf_matrix = build_tfidf_model(df["content"])

# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
st.sidebar.header("🎛️ Recommendation Controls")

unique_titles = sorted(df["Title"].unique().tolist())
default_idx = unique_titles.index("Spider-Man: No Way Home") if "Spider-Man: No Way Home" in unique_titles else 0

selected_movie = st.sidebar.selectbox(
    "Select a movie you like:",
    options=unique_titles,
    index=default_idx,
)

top_n = st.sidebar.slider("Number of recommendations:", min_value=4, max_value=16, value=8, step=4)
min_rating = st.sidebar.slider("Minimum TMDB rating:", min_value=0.0, max_value=9.0, value=5.5, step=0.5)

languages = ["All"] + sorted(df["Original_Language"].unique().tolist())
selected_lang = st.sidebar.selectbox("Filter by original language:", options=languages, index=0)

all_genres = sorted(
    set(g.strip() for genres in df["Genre"].dropna() for g in genres.split(",") if g.strip())
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Dataset Snapshot")
st.sidebar.write(f"**Total Movies:** {len(df):,}")
st.sidebar.write(f"**Unique Titles:** {df['Title'].nunique():,}")
st.sidebar.write(f"**Languages:** {df['Original_Language'].nunique()}")
st.sidebar.write(f"**Genres:** {len(all_genres)}")
st.sidebar.write(f"**Year Range:** {df[df['Year'] > 0]['Year'].min()} – {df['Year'].max()}")

# ---------------------------------------------------------
# Main Header & Navigation Tabs
# ---------------------------------------------------------
st.markdown('<div class="main-title">🎬 CineMatch — Movie Recommendation System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Content-based movie discovery powered by TF-IDF vectorization & cosine similarity across 9,827 TMDB movies.</div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["🍿 Recommendations", "🔍 Browse & Filter Catalog", "📈 Dataset Insights"])

# ---------------------------------------------------------
# Tab 1: Content-Based Recommendations
# ---------------------------------------------------------
with tab1:
    movie_row = df[df["Title"] == selected_movie].sort_values(by="Popularity", ascending=False).iloc[0]

    # Selected Movie Spotlight
    st.subheader("Selected Movie")
    col_poster, col_info = st.columns([1, 3.5])
    with col_poster:
        if movie_row["Poster_Url"]:
            st.image(movie_row["Poster_Url"], use_container_width=True)
    with col_info:
        st.markdown(f"### {movie_row['Title']} ({movie_row['Year'] if movie_row['Year'] > 0 else 'N/A'})")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rating", f"{movie_row['Vote_Average']:.1f} / 10")
        c2.metric("Votes", f"{int(movie_row['Vote_Count']):,}")
        c3.metric("Popularity", f"{movie_row['Popularity']:.1f}")
        c4.metric("Language", movie_row["Original_Language"].upper())
        st.markdown(f"**Genres:** {movie_row['Genre']}")
        st.write(movie_row["Overview"])

    st.markdown("---")
    st.subheader(f"Top {top_n} Similar Movies")

    recs = get_recommendations(
        selected_title=selected_movie,
        df=df,
        tfidf_matrix=tfidf_matrix,
        top_n=top_n,
        min_rating=min_rating,
        language_filter=selected_lang,
    )

    if recs.empty:
        st.warning("No matching movies found with the current filters. Try lowering the minimum rating or setting language to 'All'.")
    else:
        cols_per_row = 4
        rows = [recs.iloc[i : i + cols_per_row] for i in range(0, len(recs), cols_per_row)]
        for row_df in rows:
            cols = st.columns(cols_per_row)
            for col, (_, item) in zip(cols, row_df.iterrows()):
                with col:
                    if item["Poster_Url"]:
                        st.image(item["Poster_Url"], use_container_width=True)
                    st.markdown(
                        f'<span class="match-badge">Match: {item["Similarity"] * 100:.1f}%</span>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"**{item['Title']}**")
                    year_str = str(item["Year"]) if item["Year"] > 0 else "N/A"
                    st.caption(f"⭐ {item['Vote_Average']:.1f} | 📅 {year_str} | 🌐 {item['Original_Language'].upper()}")
                    with st.expander("Overview & Genres"):
                        st.write(f"**Genres:** {item['Genre']}")
                        st.write(item["Overview"])

# ---------------------------------------------------------
# Tab 2: Browse & Filter Catalog
# ---------------------------------------------------------
with tab2:
    st.subheader("Browse & Filter Movie Catalog")
    f1, f2, f3 = st.columns([2, 2, 1])
    with f1:
        search_query = st.text_input("Search by title or keyword:", placeholder="e.g., Batman, space, heist...")
    with f2:
        selected_genres = st.multiselect("Filter by genre(s):", options=all_genres, default=[])
    with f3:
        sort_by = st.selectbox("Sort by:", options=["Popularity", "Vote_Average", "Vote_Count", "Year"])

    filtered_df = df.copy()
    if search_query:
        mask = (
            filtered_df["Title"].str.contains(search_query, case=False, na=False)
            | filtered_df["Overview"].str.contains(search_query, case=False, na=False)
        )
        filtered_df = filtered_df[mask]
    if selected_genres:
        for g in selected_genres:
            filtered_df = filtered_df[filtered_df["Genre"].str.contains(g, case=False, na=False)]
    if selected_lang != "All":
        filtered_df = filtered_df[filtered_df["Original_Language"] == selected_lang]
    if min_rating > 0:
        filtered_df = filtered_df[filtered_df["Vote_Average"] >= min_rating]

    filtered_df = filtered_df.sort_values(by=sort_by, ascending=False).head(50)
    st.write(f"Showing **{len(filtered_df)}** movies (top 50 by {sort_by}):")
    st.dataframe(
        filtered_df[["Title", "Year", "Genre", "Vote_Average", "Vote_Count", "Popularity", "Original_Language"]],
        use_container_width=True,
        hide_index=True,
    )

# ---------------------------------------------------------
# Tab 3: Dataset Insights
# ---------------------------------------------------------
with tab3:
    st.subheader("Dataset Insights & Distributions")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Top 10 Genres")
        genre_counts = df["Genre"].str.split(", ").explode().value_counts().head(10)
        st.bar_chart(genre_counts)
    with col_b:
        st.markdown("#### Top 10 Languages")
        lang_counts = df["Original_Language"].value_counts().head(10)
        st.bar_chart(lang_counts)

    st.markdown("#### Movies Released Per Year (1990–2024)")
    year_counts = df[(df["Year"] >= 1990) & (df["Year"] <= 2024)]["Year"].value_counts().sort_index()
    st.line_chart(year_counts)
```[cite: 1]
