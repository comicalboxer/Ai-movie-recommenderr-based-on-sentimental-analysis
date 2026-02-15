import pickle
import os
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

# Configuration
MODELS_DIR = "d:/Synapse/v2 movie/backend/models"
PROCESSED_DATA_PATH = os.path.join(MODELS_DIR, "processed_movies.pkl")
MODEL_PATH = os.path.join(MODELS_DIR, "sentiment_model.pkl")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
#rere
class RecommendationEngine:
    def __init__(self):
        self.df = None
        self.model = None
        self.vectorizer = None
        self.load_resources()

    def load_resources(self):
        print("Loading resources for Recommendation Engine...")
        try:
            with open(PROCESSED_DATA_PATH, 'rb') as f:
                self.df = pickle.load(f)
            with open(MODEL_PATH, 'rb') as f:
                self.model = pickle.load(f)
            with open(VECTORIZER_PATH, 'rb') as f:
                self.vectorizer = pickle.load(f)
            
            # Load random reviews for UI
            print("Loading random reviews...")
            imdb_path = "d:/Synapse/v2 movie/IMDB Dataset.csv/IMDB Dataset.csv"
            if os.path.exists(imdb_path):
                # efficient read of random rows? simple read_csv is fine for 50k once
                reviews_df = pd.read_csv(imdb_path)
                self.reviews = reviews_df['review'].sample(100).tolist()
            else:
                self.reviews = ["No reviews found in database system."]
                
            print("Resources loaded successfully.")
        except Exception as e:
            print(f"Error loading resources: {e}")
            self.reviews = ["System Error: Could not load reviews."]

    def get_random_reviews(self, n=3):
        import random
        if not self.reviews:
            return []
        return random.sample(self.reviews, min(n, len(self.reviews)))

    def detect_negation(self, text):
        """
        Detect if the text contains negation words that might flip sentiment.
        Returns True if negation is detected.
        """
        negation_words = ['not', 'no', 'never', 'neither', 'nobody', 'nothing', 
                         'nowhere', 'none', "n't", 'dont', "don't", 'wont', "won't",
                         'cant', "can't", 'shouldnt', "shouldn't", 'wouldnt', "wouldn't"]
        
        words = text.lower().split()
        return any(neg_word in words for neg_word in negation_words)
    
    def get_recommendations(self, user_text, top_n=5):
        if self.df is None or self.model is None:
            return {"error": "Model or data not loaded."}
            
        # 1. Predict user emotion
        # Clean text (basic)
        user_text_clean = user_text.lower().strip()
        
        # Detect negation
        has_negation = self.detect_negation(user_text_clean)
        
        user_vec = self.vectorizer.transform([user_text_clean])
        user_probs = self.model.predict_proba(user_vec)
        
        # Get the predicted label (positive or negative)
        predicted_label = self.model.classes_[np.argmax(user_probs)]
        
        # If negation is detected, flip the sentiment
        if has_negation:
            # Flip the label
            if predicted_label == 'positive':
                user_label = 'negative'
                print(f"[NEGATION DETECTED] Flipping sentiment from positive to negative")
            else:
                user_label = 'positive'
                print(f"[NEGATION DETECTED] Flipping sentiment from negative to positive")
        else:
            user_label = predicted_label
        
        # Determine sentiment score based on the FINAL label (after negation flip)
        # If negative sentiment is detected, we want LOW sentiment scores (closer to 0)
        # If positive sentiment is detected, we want HIGH sentiment scores (closer to 1)
        if user_label == 'negative':
            # For negative sentiment, use a low score
            # Get the negative probability
            neg_index = 0 if self.model.classes_[0] == 'negative' else 1
            if has_negation and predicted_label == 'positive':
                # If we flipped from positive to negative, use inverted positive probability
                pos_index = 1 if self.model.classes_[1] == 'positive' else 0
                user_sentiment = 1 - user_probs[0, pos_index]
            else:
                user_sentiment = 1 - user_probs[0, neg_index]
        else:
            # For positive sentiment, use a high score
            pos_index = 1 if self.model.classes_[1] == 'positive' else 0
            if has_negation and predicted_label == 'negative':
                # If we flipped from negative to positive, use inverted negative probability
                neg_index = 0 if self.model.classes_[0] == 'negative' else 1
                user_sentiment = user_probs[0, neg_index]
            else:
                user_sentiment = user_probs[0, pos_index]
        
        # Prepare probabilities for graph (swap if negation detected)
        if has_negation:
            probs = {
                'positive': float(user_probs[0][0] if self.model.classes_[0] == 'negative' else user_probs[0][1]),
                'negative': float(user_probs[0][1] if self.model.classes_[1] == 'positive' else user_probs[0][0])
            }
        else:
            probs = {
                class_label: float(prob) 
                for class_label, prob in zip(self.model.classes_, user_probs[0])
            }
        
        print(f"User Input: '{user_text_clean}' -> Sentiment: {user_label} (score: {user_sentiment:.4f})")
        
        # 2. Calculate Similarity
        # Match movies with similar sentiment scores
        # For "not happy" (negative), this will recommend movies with low sentiment scores
        # For "happy" (positive), this will recommend movies with high sentiment scores
        
        # Calculate absolute difference in sentiment score
        self.df['similarity'] = 1 - abs(self.df['sentiment_score'] - user_sentiment)
        
        # Filter (optional)
        # e.g. only popular movies
        candidates = self.df[self.df['rating_count'] > 50].copy()
        
        # Sort by similarity (descending)
        recommendations = candidates.sort_values(by='similarity', ascending=False).head(top_n)
        
        results = []
        for _, row in recommendations.iterrows():
            results.append({
                "title": row['title'],
                "overview": row['overview'] if pd.notna(row['overview']) else "",
                "tagline": row['tagline'] if pd.notna(row['tagline']) else "",
                "keywords": row['keywords'] if pd.notna(row['keywords']) else "",
                "vote_count": int(row['rating_count']) if pd.notna(row['rating_count']) else 0,
                "sentiment_match": f"{row['similarity']:.2f}",
                "rating": row['vote_average'] if pd.notna(row['vote_average']) else 0,
                "poster_path": (
                    f"https://image.tmdb.org/t/p/w500{row['poster_path']}" 
                    if isinstance(row['poster_path'], str) and row['poster_path'].startswith('/') 
                    else "https://via.placeholder.com/500x750?text=No+Poster"
                ),
                # MOCK DATA: Simulating multi-emotion analysis since model is binary
                "emotions": {
                    "Joy": round(row['similarity'] * 0.8 + 0.1, 2),
                    "Thrill": round(row['similarity'] * 0.6 + 0.2, 2),
                    "Melancholy": round(1 - row['similarity'], 2)
                }
            })
            
        return {
            "detected_sentiment": user_label,
            "confidence": f"{user_sentiment:.2f}",
            "probabilities": probs,
            "recommendations": results
        }

if __name__ == "__main__":
    # Test
    engine = RecommendationEngine()
    print(engine.get_recommendations("I feel so happy and excited today!"))
