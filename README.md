# MOVIE THERAPY | AI-Powered Emotional Recalibration

## Overview

**MOVIE THERAPY** is a cyberpunk-themed AI-powered movie recommender system that analyzes your emotional state and suggests movies with matching emotional resonance. Using advanced sentiment analysis and NLP, it transforms how you discover films based on your feelings.

## ✨ Features

- **🧠 Emotional Intelligence**: Advanced NLP sentiment analysis to detect complex emotional states
- **🎬 Smart Recommendations**: AI-powered movie suggestions based on emotional matching
- **🌈 Emotional Resonance Tracking**: Visual representation of Joy, Melancholy, and Thrill levels for each movie
- **💜 Purple Cyberpunk Aesthetic**: Immersive neon-themed UI with glitch effects and dynamic animations
- **👥 Community Echoes**: Live-feed of random community reviews updating in real-time
- **📊 Sentiment Analysis Visualization**: Interactive charts showing emotional distribution
- **🎨 Responsive Design**: Fully optimized for desktop and mobile experiences

## 🛠 Technology Stack

- **Backend**: Python, Flask
- **AI/ML**: Scikit-learn, Pandas, NumPy, NLTK
- **Frontend**: HTML5, TailwindCSS, Chart.js, Vanilla JavaScript
- **Data Sources**: IMDB Dataset, TMDb API
- **Styling**: Orbitron Font, Custom Cyberpunk Design System

## 🚀 Setup & Running

### Prerequisites
- Python 3.8+
- Virtual Environment (recommended)

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/comicalboxer/Ai-movie-recommenderr-based-on-sentiment-analysis.git
   cd "v2 movie"
   ```

2. **Create and activate virtual environment**:
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r backend/requirements.txt
   ```

4. **Run the Flask server**:
   
   **Option 1 - Direct Python execution** (Development):
   ```bash
   python backend/app.py
   ```
   
   **Option 2 - Using Flask CLI** (Development):
   ```bash
   cd backend
   flask run
   # With custom host/port:
   flask run --host=0.0.0.0 --port=5000
   ```
   
   **Option 3 - Using Gunicorn** (Production):
   ```bash
   pip install gunicorn
   gunicorn -w 4 -b 0.0.0.0:5000 backend.app:app
   ```

5. **Access the app**:
   - Open your browser and navigate to `http://localhost:5000`
   - The Flask development server will run with hot-reload enabled

### Stopping the Server

- **Keyboard Interrupt**: Press `Ctrl + C` in your terminal to stop the Flask server
- **Process Management** (Windows PowerShell):
  ```powershell
  Get-Process | Where-Object {$_.ProcessName -like "*python*"} | Stop-Process -Force
  ```
- **Process Management** (macOS/Linux):
  ```bash
  pkill -f "python backend/app.py"
  ```

### Environment Variables (Optional)

Create a `.env` file in the `backend/` directory for custom configuration:
```env
FLASK_ENV=development
FLASK_DEBUG=True
PORT=5000
```

Then load it before running:
```bash
# Windows
set FLASK_ENV=development && python backend/app.py

# macOS/Linux
export FLASK_ENV=development && python backend/app.py
```

## 🔌 API Endpoints

- `GET /` - Home page with landing screen
- `POST /analyze-emotion` - Analyzes user emotion and returns movie recommendations
  - Request: `{"text": "your emotional state"}`
  - Response: `{"detected_sentiment": "...", "confidence": "...", "recommendations": [...]}`
- `GET /random-reviews` - Returns random community movie reviews
- `GET /health` - Health check endpoint

## 📁 Project Structure

```
backend/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── ai/
│   ├── process_movies.py
│   ├── recommend_engine.py
│   └── train_model.py
├── models/               # Trained ML models
└── templates/
    └── index.html        # Main UI (Cyberpunk themed)

datasets/
├── IMDB Dataset.csv      # Movie reviews and ratings
├── keywords.csv          # Movie keywords
├── movies_metadata.csv   # Comprehensive movie data
└── ratings.csv           # User ratings
```

## 🎨 UI/UX Features

- **Glitch Effect**: Landing page title with authentic glitch animation
- **Neon Glow**: Purple, cyan, and pink neon color scheme with box-shadow effects
- **Interactive Cards**: Movie recommendation cards with hover effects and animations
- **Modal System**: Detailed movie information with emotional resonance visualization
- **Real-time Updates**: Live review feed refreshing every 30 seconds
- **Responsive Scrollbar**: Custom styled scrollbars matching the cyberpunk theme

## 🔧 Configuration

Edit settings in `backend/app.py`:
- Port: Default `5000`
- Debug mode: Configurable
- Recommendation limit: Adjustable per request

## 📊 How It Works

1. User enters their emotional state in natural language
2. NLP sentiment analyzer processes the text
3. System detects primary emotion and confidence level
4. AI engine matches user emotion with movie sentiment scores
5. Top recommendations displayed with:
   - Emotional match percentage
   - Sentiment analysis charts
   - Emotional resonance levels
   - Community reviews

## 🎯 Emotions Tracked

- **Joy** - Happy, uplifting feelings
- **Melancholy** - Sad, introspective moods
- **Thrill** - Exciting, adrenaline-pumping emotions

## 📝 License

This project is open source and available under the MIT License.

## 👤 Author

**comicalboxer** - AI Movie Recommender Project

---

**INITIALIZE_SYSTEM** → Start your emotional recalibration journey with MOVIE THERAPY 💜⚡
