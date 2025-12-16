from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware
import difflib

app = FastAPI()
app.add_middleware(
    
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

spotify_data = pd.read_csv('spotify.csv')

selected_features = ['artist', 'song', 'text']
for feature in selected_features:
    spotify_data[feature] = spotify_data[feature].fillna("")

combined_features = spotify_data['artist'] + " " + spotify_data['song'] + " " + spotify_data['text']
vectorizer = TfidfVectorizer()
feature_vectors = vectorizer.fit_transform(combined_features)
similarity = cosine_similarity(feature_vectors)
class SongRequest(BaseModel):
    song_title: str

@app.get("/")
def root():
    return {"message": "Welcome to the Song Recommender API!"}
@app.post("/recommend_songs/")
def recommend_songs(request: SongRequest):
    song_title = request.song_title
    find_similar = difflib.get_close_matches(song_title, spotify_data['song'].values)
    close_match = find_similar[0] 
    song_index = spotify_data[spotify_data.song==close_match].index[0]
    similar_songs = list(enumerate(similarity[song_index]))
    sorted_similar_songs = sorted(similar_songs, key=lambda x: x[1], reverse=True)
    
    recommended_songs = []
    for i in enumerate(sorted_similar_songs[1:21]):
        recommended_songs.append(spotify_data.iloc[i[0]]['song'])
    
    return {
        "matched_song": close_match,
        "recommended_songs": recommended_songs
        }