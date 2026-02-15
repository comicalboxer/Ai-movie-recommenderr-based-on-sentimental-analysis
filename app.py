from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from ai.recommend_engine import RecommendationEngine
import os

app = Flask(__name__, template_folder='templates')
CORS(app)

# Initialize Recommendation Engine
engine = None

def get_engine():
    global engine
    if engine is None:
        try:
            print("Initializing Recommendation Engine...")
            engine = RecommendationEngine()
        except Exception as e:
            print(f"Failed to initialize engine: {e}")
            return None
    return engine

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "healthy"}), 200

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/analyze-emotion', methods=['POST'])
def analyze_emotion():
    data = request.json
    if not data or 'text' not in data:
        return jsonify({"error": "Missing 'text' field"}), 400
    
    user_text = data['text']
    
    eng = get_engine()
    if not eng:
        return jsonify({"error": "Recommendation engine not ready (models not loaded)"}), 503
        
    try:
        results = eng.get_recommendations(user_text)
        return jsonify(results), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/random-reviews', methods=['GET'])
def random_reviews():
    eng = get_engine()
    if not eng:
        return jsonify([])
    try:
        reviews = eng.get_random_reviews(3)
        return jsonify(reviews)
    except Exception as e:
        print(f"Error serving reviews: {e}")
        return jsonify([])

if __name__ == '__main__':
    # Ensure models directory exists
    if not os.path.exists("backend/models"):
        print("Warning: backend/models does not exist. Run training scripts first.")
        
    app.run(debug=True, port=8000)
