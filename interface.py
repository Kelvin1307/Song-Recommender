import streamlit as st
import os
import joblib
import pandas as pd
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_DIR = "models"
SPOTIFY_CSV = "spotify.csv"

# Page Configuration
st.set_page_config(
    page_title="Spotify Song Recommender",
    page_icon="🎵",
    layout="centered"
)

# App Title & Styling
st.title("🎵 Spotify Song Recommender")
st.markdown("Type in a song you love, and our Machine Learning model will find matches based on lyrics, artist, and style!")

@st.cache_data(show_spinner=False)
def load_local_models():
    os.makedirs(MODEL_DIR, exist_ok=True)
    spotify_pkl = os.path.join(MODEL_DIR, "spotify_data.pkl")
    vectorizer_pkl = os.path.join(MODEL_DIR, "vectorizer.pkl")
    feature_vectors_pkl = os.path.join(MODEL_DIR, "feature_vectors.pkl")

    if os.path.exists(spotify_pkl) and os.path.exists(vectorizer_pkl) and os.path.exists(feature_vectors_pkl):
        spotify_data = joblib.load(spotify_pkl)
        vectorizer = joblib.load(vectorizer_pkl)
        feature_vectors = joblib.load(feature_vectors_pkl)
    else:
        spotify_data = pd.read_csv(SPOTIFY_CSV)
        selected_features = ["artist", "song", "text"]
        for feature in selected_features:
            spotify_data[feature] = spotify_data[feature].fillna("")

        combined_features = spotify_data["artist"] + " " + spotify_data["song"] + " " + spotify_data["text"]
        vectorizer = TfidfVectorizer()
        feature_vectors = vectorizer.fit_transform(combined_features)

        joblib.dump(spotify_data, spotify_pkl)
        joblib.dump(vectorizer, vectorizer_pkl)
        joblib.dump(feature_vectors, feature_vectors_pkl)

    return spotify_data, vectorizer, feature_vectors


def recommend_songs_local(song_title, spotify_data, feature_vectors):
    find_similar = difflib.get_close_matches(song_title, spotify_data["song"].values, n=1)
    if not find_similar:
        return None, None

    close_match = find_similar[0]
    song_index = spotify_data[spotify_data.song == close_match].index[0]
    target_song_vector = feature_vectors[song_index]
    similarity_scores = cosine_similarity(target_song_vector, feature_vectors).flatten()

    similar_songs = sorted(
        enumerate(similarity_scores),
        key=lambda x: x[1],
        reverse=True,
    )

    recommended_songs = []
    for element in similar_songs[1:11]:
        actual_data_index = element[0]
        match_score = round(float(element[1]) * 100, 1)
        recommended_songs.append(
            {
                "song": spotify_data.iloc[actual_data_index]["song"],
                "artist": spotify_data.iloc[actual_data_index]["artist"],
                "match": f"{match_score}%",
            }
        )

    return close_match, recommended_songs


song_input = st.text_input("Enter a Song Title:", placeholder="e.g., Yesterday, Stay, Halo...")

if st.button("Get Recommendations", type="primary"):
    if song_input.strip() == "":
        st.warning("Please enter a valid song title.")
    else:
        with st.spinner("Analyzing audio and lyrical signatures..."):
            try:
                spotify_data, vectorizer, feature_vectors = load_local_models()
                matched_song, recs = recommend_songs_local(song_input, spotify_data, feature_vectors)

                if matched_song is None:
                    st.error("Could not find a close match for that song. Try checking the spelling!")
                else:
                    st.success(f"System Matched: **{matched_song}**")
                    st.subheader("Top 10 Recommendations for You:")
                    for idx, item in enumerate(recs, 1):
                        with st.container():
                            col1, col2, col3 = st.columns([1, 4, 2])
                            with col1:
                                st.markdown(f"### #{idx}")
                            with col2:
                                st.markdown(f"**{item['song']}** \n*by {item['artist']}*")
                            with col3:
                                st.metric(label="Match Confidence", value=item["match"])
                            st.divider()
            except FileNotFoundError:
                st.error("Local data is missing. Make sure spotify.csv is available alongside this app.")
            except Exception as exc:
                st.error("Something went wrong while generating recommendations locally.")
                st.exception(exc)