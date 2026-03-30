from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pickle
import numpy as np

app = FastAPI()

# ✅ CORS (Frontend connect ke liye)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Load Model
model = pickle.load(open("model.pkl", "rb"))

# ✅ Load Metrics (safe way)
try:
    metrics = pickle.load(open("metrics.pkl", "rb"))
except:
    metrics = {
        "accuracy": 0,
        "precision": 0,
        "recall": 0
    }

@app.get("/")
def home():
    return {"message": "Mental Health API Running 🚀"}

# ===============================
# 🔥 PREDICT API (FINAL)
# ===============================
@app.post("/predict")
def predict(data: dict):

    try:
        # Convert input to list
        values = list(data.values())
        values = np.array(values).reshape(1, -1)

        prediction = model.predict(values)[0]

        # ✅ Prediction mapping
        if prediction == 0:
            result = "Low Risk"
            score = 30
        elif prediction == 1:
            result = "Medium Risk"
            score = 60
        else:
            result = "High Risk"
            score = 90

        # ===============================
        # 🤖 SMART SUGGESTIONS
        # ===============================
        suggestions = []

        if data.get("sleep_hours", 8) < 6:
            suggestions.append("😴 Improve your sleep (at least 7-8 hours)")

        if data.get("anxiety_freq", 0) > 7:
            suggestions.append("🧘 Try meditation or breathing exercises")

        if data.get("social_interaction", 5) < 3:
            suggestions.append("👥 Talk to friends or family")

        if data.get("screen_time", 0) > 8:
            suggestions.append("📵 Reduce screen time")

        if data.get("exercise", 0) == 0:
            suggestions.append("🏃 Start light exercise daily")

        # Default message
        if len(suggestions) == 0:
            suggestions.append("✅ You are doing well, keep maintaining balance!")

        return {
            "prediction": result,
            "score": score,
            "suggestions": suggestions
        }

    except Exception as e:
        return {
            "error": str(e)
        }

# ===============================
# 📊 METRICS API
# ===============================
@app.get("/metrics")
def get_metrics():
    return metrics