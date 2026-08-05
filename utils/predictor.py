"""Model loading, inference, and crop reference information."""
from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "model" / "crop_model.pkl"
ENCODER_PATH = BASE_DIR / "model" / "label_encoder.pkl"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

CROP_INFO = {
    "rice": {"temperature": "20–35 °C", "ph": "5.5–7.0", "water": "High; standing water during early growth", "season": "Kharif / monsoon", "harvest": "110–150 days"},
    "maize": {"temperature": "18–27 °C", "ph": "5.8–7.0", "water": "Moderate, evenly distributed", "season": "Kharif or Rabi", "harvest": "90–120 days"},
    "chickpea": {"temperature": "15–25 °C", "ph": "6.0–8.0", "water": "Low to moderate", "season": "Rabi", "harvest": "100–120 days"},
    "kidneybeans": {"temperature": "15–25 °C", "ph": "6.0–7.5", "water": "Moderate", "season": "Cool, dry season", "harvest": "90–120 days"},
    "pigeonpeas": {"temperature": "20–30 °C", "ph": "6.0–7.5", "water": "Moderate", "season": "Kharif", "harvest": "150–180 days"},
    "mothbeans": {"temperature": "25–35 °C", "ph": "6.0–8.0", "water": "Low; drought tolerant", "season": "Kharif", "harvest": "75–90 days"},
    "mungbean": {"temperature": "25–35 °C", "ph": "6.2–7.2", "water": "Low to moderate", "season": "Summer / Kharif", "harvest": "60–75 days"},
    "blackgram": {"temperature": "25–35 °C", "ph": "6.0–7.5", "water": "Moderate", "season": "Kharif", "harvest": "70–90 days"},
    "lentil": {"temperature": "18–25 °C", "ph": "6.0–8.0", "water": "Low to moderate", "season": "Rabi", "harvest": "100–120 days"},
    "pomegranate": {"temperature": "25–35 °C", "ph": "5.5–7.5", "water": "Low to moderate", "season": "Warm, dry", "harvest": "150–180 days"},
    "banana": {"temperature": "26–30 °C", "ph": "5.5–7.0", "water": "High and regular", "season": "Year-round", "harvest": "9–12 months"},
    "mango": {"temperature": "24–30 °C", "ph": "5.5–7.5", "water": "Moderate", "season": "Tropical summer", "harvest": "4–5 months after flowering"},
    "grapes": {"temperature": "15–35 °C", "ph": "5.5–7.5", "water": "Moderate; avoid waterlogging", "season": "Dry, warm", "harvest": "140–160 days"},
    "watermelon": {"temperature": "25–35 °C", "ph": "6.0–7.5", "water": "Moderate and consistent", "season": "Summer", "harvest": "80–100 days"},
    "muskmelon": {"temperature": "25–35 °C", "ph": "6.0–7.5", "water": "Moderate", "season": "Summer", "harvest": "75–90 days"},
    "apple": {"temperature": "15–24 °C", "ph": "5.5–6.5", "water": "Moderate", "season": "Temperate", "harvest": "4–5 months after bloom"},
    "orange": {"temperature": "15–30 °C", "ph": "5.5–7.0", "water": "Moderate", "season": "Subtropical", "harvest": "6–8 months"},
    "papaya": {"temperature": "22–33 °C", "ph": "6.0–7.0", "water": "Regular, good drainage", "season": "Year-round warm", "harvest": "8–10 months"},
    "coconut": {"temperature": "25–32 °C", "ph": "5.2–8.0", "water": "Moderate to high", "season": "Tropical", "harvest": "6–7 years to first yield"},
    "cotton": {"temperature": "21–30 °C", "ph": "5.8–8.0", "water": "Moderate", "season": "Kharif", "harvest": "150–180 days"},
    "jute": {"temperature": "24–37 °C", "ph": "6.0–7.5", "water": "High", "season": "Kharif / monsoon", "harvest": "120–150 days"},
    "coffee": {"temperature": "15–28 °C", "ph": "5.0–6.5", "water": "Moderate; well distributed", "season": "Tropical highland", "harvest": "3–4 years to first yield"},
}


class ModelUnavailableError(RuntimeError):
    pass


def predict_crop(values: dict) -> dict:
    if not MODEL_PATH.exists():
        raise ModelUnavailableError("Model files are missing. Run: python train_model.py")
    model = joblib.load(MODEL_PATH)
    row = np.array([[values[name] for name in FEATURES]])
    encoded_crop = model.predict(row)[0]
    # The training script stores a label encoder, keeping model classes numeric.
    crop = str(joblib.load(ENCODER_PATH).inverse_transform([encoded_crop])[0]) if ENCODER_PATH.exists() else str(encoded_crop)
    confidence = float(model.predict_proba(row).max() * 100) if hasattr(model, "predict_proba") else None
    profile = CROP_INFO.get(crop.lower(), {"temperature": "Varies by local variety", "ph": "6.0–7.5", "water": "Consult local extension service", "season": "Local growing season", "harvest": "Varies by variety"})
    explanation = f"The model matched your soil nutrients and local conditions most closely with {crop.title()}."
    return {"crop": crop, "confidence": confidence, "profile": profile, "explanation": explanation}
