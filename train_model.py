"""Train and save the Random Forest crop classifier."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

BASE = Path(__file__).resolve().parent
DATA = BASE / "dataset" / "Crop_recommendation.csv"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

if not DATA.exists():
    raise FileNotFoundError(f"Dataset not found at {DATA}. See README.md for its download link.")
df = pd.read_csv(DATA)
if not set(FEATURES + ["label"]).issubset(df.columns):
    raise ValueError("CSV must include N, P, K, temperature, humidity, ph, rainfall, and label columns.")
encoder = LabelEncoder()
y = encoder.fit_transform(df["label"])
X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], y, test_size=0.2, random_state=42, stratify=y)
model = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced", n_jobs=-1)
model.fit(X_train, y_train)
(BASE / "model").mkdir(exist_ok=True)
joblib.dump(model, BASE / "model" / "crop_model.pkl")
joblib.dump(encoder, BASE / "model" / "label_encoder.pkl")
print(f"Validation accuracy: {accuracy_score(y_test, model.predict(X_test)):.2%}")
