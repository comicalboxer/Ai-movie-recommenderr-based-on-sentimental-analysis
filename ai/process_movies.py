import pandas as pd
import ast
import os
import pickle
import numpy as np

# Configuration
METADATA_PATH = "d:/Synapse/v2 movie/movies_metadata.csv/movies_metadata.csv"
KEYWORDS_PATH = "d:/Synapse/v2 movie/keywords.csv/keywords.csv"
RATINGS_PATH = "d:/Synapse/v2 movie/ratings.csv/ratings.csv"
MODELS_DIR = "d:/Synapse/v2 movie/backend/models"
OUTPUT_PATH = os.path.join(MODELS_DIR, "processed_movies.pkl")
MODEL_PATH = os.path.join(MODELS_DIR, "sentiment_model.pkl")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")

def parse_keywords(keywords_str):
    try:
        # keywords are in [{'id': 123, 'name': 'keyword'}, ...] format
        keywords = ast.literal_eval(keywords_str)
        return " ".join([k['name'] for k in keywords])
    except:
        return ""

def load_and_merge_data():
    print("Loading Metadata...")
    meta_df = pd.read_csv(METADATA_PATH, low_memory=False)
    
    # Filter for valid IDs
    meta_df = meta_df[pd.to_numeric(meta_df['id'], errors='coerce').notnull()]
    meta_df['id'] = meta_df['id'].astype(int)
    
    print("Loading Keywords...")
    keywords_df = pd.read_csv(KEYWORDS_PATH)
    keywords_df['id'] = keywords_df['id'].astype(int)
    
    print("Merging Metadata and Keywords...")
    df = meta_df.merge(keywords_df, on='id', how='left')
    
    # Keep essential columns
    cols_to_keep = ['id', 'title', 'overview', 'tagline', 'poster_path', 'keywords', 'vote_average', 'vote_count']
    if 'poster_path' not in df.columns:
        df['poster_path'] = "" # Handle missing column if necessary
        
    df = df[cols_to_keep]
    
    print("Loading Ratings (this might take a while)...")
    # Ratings is huge (26M rows), load chunks or just a subset for now if memory is an issue.
    # For now, let's try loading it but aggregating immediately.
    # OPTIMIZATION: Read only needed columns
    try:
        ratings_df = pd.read_csv(RATINGS_PATH, usecols=['movieId', 'rating'])
        print("Aggregating Ratings...")
        # Group by movieId -> average rating
        ratings_agg = ratings_df.groupby('movieId')['rating'].agg(['mean', 'count']).reset_index()
        ratings_agg.rename(columns={'mean': 'avg_rating', 'count': 'rating_count', 'movieId': 'id'}, inplace=True)
        
        print("Merging Ratings...")
        df = df.merge(ratings_agg, on='id', how='left')
        
        # Fill NaN ratings with 0 or metadata vote_average
        df['avg_rating'] = df['avg_rating'].fillna(df['vote_average'])
        df['rating_count'] = df['rating_count'].fillna(df['vote_count'])
        
    except Exception as e:
        print(f"Warning: Could not process ratings: {e}")
        # Fallback to metadata columns
        df['avg_rating'] = df['vote_average']
        df['rating_count'] = df['vote_count']

    return df

def generate_profiles(df):
    print("Loading Sentiment Model...")
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, 'rb') as f:
        vectorizer = pickle.load(f)
        
    print("Creating Text Features...")
    df['keywords_parsed'] = df['keywords'].apply(parse_keywords)
    df['combined_text'] = df['title'].fillna('') + " " + \
                          df['overview'].fillna('') + " " + \
                          df['tagline'].fillna('') + " " + \
                          df['keywords_parsed']
                          
    df['combined_text'] = df['combined_text'].str.lower()

    # Predict Emotion/Sentiment
    print("Predicting Emotional Profiles...")
    # This might be memory intensive. Process in batches if needed.
    # For simplicity, we'll try full batch.
    
    # Check if we have valid text
    df = df[df['combined_text'].str.strip() != ""]
    
    X = vectorizer.transform(df['combined_text'])
    
    # Get probabilities: [prob_negative, prob_positive] typically
    # We want to store this vector.
    train_probs = model.predict_proba(X)
    
    # We will store the 'positive' probability as a simple 'sentiment_score'
    # 0 = very negative, 1 = very positive
    # If the model is multi-class, this needs adjustment. 
    # Current train_model.py uses LogisticRegression on IMDb (binary: pos/neg).
    # Model classes are likely ['negative', 'positive'] alphabetically.
    
    classes = model.classes_
    print(f"Model classes: {classes}")
    
    # Assume index 1 is 'positive'
    pos_index = 1 if len(classes) > 1 else 0
    df['sentiment_score'] = train_probs[:, pos_index]
    
    print("Saving Processed Data...")
    with open(OUTPUT_PATH, 'wb') as f:
        pickle.dump(df, f)
        
    print(f"Saved {len(df)} profiles to {OUTPUT_PATH}")

if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        print("Error: Sentiment model not found. Run train_model.py first.")
    else:
        df = load_and_merge_data()
        generate_profiles(df)
