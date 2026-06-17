from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity  # Kept here
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware
import difflib
import os
import joblib

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Load data and fillna (Runs once at startup - lightweight)
spotify_data = pd.read_csv('spotify.csv')

selected_features = ['artist', 'song', 'text']
for feature in selected_features:
    spotify_data[feature] = spotify_data[feature].fillna("")

combined_features = spotify_data['artist'] + " " + spotify_data['song'] + " " + spotify_data['text']

# 2. Vectorize the text (Runs once at startup - lightweight sparse matrix)
vectorizer = TfidfVectorizer()
feature_vectors = vectorizer.fit_transform(combined_features)

# Save trained artifacts so they can be reused without retraining
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump(spotify_data, os.path.join(MODEL_DIR, "spotify_data.pkl"))
joblib.dump(vectorizer, os.path.join(MODEL_DIR, "vectorizer.pkl"))
joblib.dump(feature_vectors, os.path.join(MODEL_DIR, "feature_vectors.pkl"))

# --- REMOVED THE GLOBAL similarity = cosine_similarity(feature_vectors) LINE ---

class SongRequest(BaseModel):
    song_title: str

@app.get("/")
def root():
    return {"message": "Welcome to the Song Recommender API!"}

@app.post("/recommend_songs/")
def recommend_songs(request: SongRequest):
    song_title = request.song_title
    find_similar = difflib.get_close_matches(song_title, spotify_data['song'].values, n=1)
    
    if not find_similar:
        raise HTTPException(status_code=404, detail="Song not found. Try another title!")
        
    close_match = find_similar[0] 
    song_index = spotify_data[spotify_data.song == close_match].index[0]
    
    # 3. COMPUTE ON THE FLY: Get the vector just for our target song
    target_song_vector = feature_vectors[song_index]
    
    # Compare 1 song against all 57,650 songs (Lightning fast, uses zero memory)
    similarity_scores = cosine_similarity(target_song_vector, feature_vectors).flatten()
    
    # 4. Sort and get top recommendations
    similar_songs = list(enumerate(similarity_scores))
    sorted_similar_songs = sorted(similar_songs, key=lambda x: x[1], reverse=True)
    
    recommended_songs = []
    for element in sorted_similar_songs[1:11]: 
        actual_data_index = element[0]
        match_score = round(float(element[1]) * 100, 1)
        
        recommended_songs.append({
            "song": spotify_data.iloc[actual_data_index]['song'],
            "artist": spotify_data.iloc[actual_data_index]['artist'],
            "match": f"{match_score}%"
        })
    
    return {
        "matched_song": close_match,
        "recommended_songs": recommended_songs
    }