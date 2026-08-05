"""Flask entry point for the Crop Recommendation System."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, flash, redirect, render_template, request, url_for

from utils.ai_helper import get_ai_advice
from utils.predictor import FEATURES, ModelUnavailableError, predict_crop

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("FLASK_SECRET_KEY", "change-this-in-your-env-file")


def read_inputs(form):
    """Validate and convert all form fields to floats."""
    values = {}
    for field in FEATURES:
        raw = form.get(field, "").strip()
        if not raw:
            raise ValueError(f"{field.upper()} is required.")
        try:
            values[field] = float(raw)
        except ValueError as exc:
            raise ValueError(f"{field.upper()} must be a number.") from exc
    limits = {"N": (0, 200), "P": (0, 200), "K": (0, 250), "temperature": (0, 60),
              "humidity": (0, 100), "ph": (0, 14), "rainfall": (0, 500)}
    for key, value in values.items():
        low, high = limits[key]
        if not low <= value <= high:
            raise ValueError(f"{key.upper()} must be between {low} and {high}.")
    return values


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        inputs = read_inputs(request.form)
        result = predict_crop(inputs)
        advice = get_ai_advice(result["crop"], inputs, result["profile"])
        return render_template("result.html", inputs=inputs, prediction=result, advice=advice)
    except ValueError as exc:
        flash(str(exc), "error")
    except ModelUnavailableError as exc:
        flash(str(exc), "error")
    except Exception:
        app.logger.exception("Unexpected prediction error")
        flash("Something went wrong while preparing your recommendation. Please try again.", "error")
    return redirect(url_for("index"))


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG", "true").lower() == "true")
