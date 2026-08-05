# CropWise: Crop Recommendation System

A Flask minor-project application that predicts a suitable crop from soil and climate conditions. It uses a Random Forest classifier and, when a Gemini API key is configured, generates concise farming guidance.

## File guide

| Path | Purpose |
|---|---|
| `app.py` | Flask routes, form validation, flash messages, and error handling. |
| `train_model.py` | Trains the classifier and saves the `.pkl` artifacts. |
| `utils/predictor.py` | Loads the model, predicts the crop, and supplies baseline crop profiles. |
| `utils/ai_helper.py` | Calls the Gemini API securely; returns fallback advice if unavailable. |
| `templates/` | Jinja HTML templates for the home, result, and About pages. |
| `static/` | Responsive CSS and small loading-state JavaScript. |
| `dataset/` | Location for the standard training CSV. |
| `model/` | Generated `crop_model.pkl` and `label_encoder.pkl` files. |

## Setup

1. Install Python 3.10 or later.
2. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

4. Download the standard Crop Recommendation dataset from [Kaggle](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset). Place its CSV at `dataset/Crop_recommendation.csv`; its header must be `N,P,K,temperature,humidity,ph,rainfall,label`.
5. Train the model:

   ```powershell
   python train_model.py
   ```

6. Open `.env`, set a long `FLASK_SECRET_KEY`, and add your Gemini key to `GEMINI_API_KEY`. Create a key in [Google AI Studio](https://aistudio.google.com/app/apikey). Do not commit this file. The project remains usable without the key, using local advice instead.
7. Start the server:

   ```powershell
   python app.py
   ```

Open `http://127.0.0.1:5000`.

## Sample test case

| N | P | K | Temperature | Humidity | pH | Rainfall | Expected crop |
|---:|---:|---:|---:|---:|---:|---:|---|
| 90 | 42 | 43 | 20.88 | 82.00 | 6.50 | 202.94 | rice |

Expected crop labels can differ slightly if you change the dataset or model settings. Confidence is the classifier's probability for its selected class, not a guarantee of yield.

## Notes for presentation

- The model is trained with a stratified 80/20 split and reports validation accuracy in the terminal.
- All API calls happen on the Flask server. The browser never sees the API key.
- Consult local agricultural experts before applying fertilizer or pesticides; the AI content is educational guidance.
