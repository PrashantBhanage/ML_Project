"""Flask REST API for the trained satellite-detection type classifier.

Run from the project root after installing requirements and generating:
    output/best_classifier.joblib

    python app.py

POST /predict with either one observation or {"records": [...]}.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "output" / "best_classifier.joblib"))
REQUIRED_RAW_FIELDS = {
    "latitude", "longitude", "brightness", "scan", "track",
    "acq_date", "acq_time", "confidence", "bright_t31", "daynight",
}


def engineer_api_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the date/time feature engineering used during model training."""
    features = frame.copy()
    features = features.drop(columns=["type", "frp"], errors="ignore")

    if "acq_date" in features.columns:
        dates = pd.to_datetime(features.pop("acq_date"), errors="coerce")
        day_of_year = dates.dt.dayofyear.astype(float)
        features["acq_month"] = dates.dt.month
        features["acq_weekday"] = dates.dt.dayofweek
        features["acq_dayofyear_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
        features["acq_dayofyear_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    if "acq_time" in features.columns:
        raw_time = pd.to_numeric(features.pop("acq_time"), errors="coerce")
        hour = np.floor(raw_time / 100)
        minute = raw_time % 100
        minute_of_day = (hour * 60 + minute).where(
            hour.between(0, 23) & minute.between(0, 59)
        )
        features["acq_time_sin"] = np.sin(2 * np.pi * minute_of_day / 1440)
        features["acq_time_cos"] = np.cos(2 * np.pi * minute_of_day / 1440)

    return features


def load_model(model_path: Path = MODEL_PATH):
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run the training notebook/script first."
        )
    model = joblib.load(model_path)
    if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
        raise TypeError("The selected model must support predict() and predict_proba().")
    return model


def predict_records(records: list[dict[str, Any]], model=None) -> list[dict[str, Any]]:
    """Pure prediction helper; can be tested without starting a Flask server."""
    if not isinstance(records, list) or not records:
        raise ValueError("Provide at least one observation in a list.")
    if any(not isinstance(record, dict) for record in records):
        raise ValueError("Every observation must be a JSON object.")

    for index, record in enumerate(records):
        missing = sorted(REQUIRED_RAW_FIELDS - set(record.keys()))
        if missing:
            raise ValueError(f"Record {index} is missing required fields: {', '.join(missing)}")

    model = model or load_model()
    expected_columns = list(model.feature_names_in_)
    frame = pd.DataFrame(records)
    features = engineer_api_features(frame).reindex(columns=expected_columns)

    predictions = model.predict(features)
    probabilities = model.predict_proba(features)
    classes = (
        list(model.classes_)
        if hasattr(model, "classes_")
        else list(model.named_steps["model"].classes_)
    )

    results = []
    for predicted, probability_row in zip(predictions, probabilities):
        results.append({
            "predicted_type": int(predicted),
            "class_probabilities": {
                str(label): round(float(probability), 6)
                for label, probability in zip(classes, probability_row)
            },
        })
    return results


def create_app(model_path: Path = MODEL_PATH):
    app = Flask(__name__)
    model = load_model(model_path)

    @app.get("/health")
    def health():
        model_classes = model.named_steps["model"].classes_.tolist()
        return jsonify({
            "status": "ok",
            "model": model.named_steps["model"].__class__.__name__,
            "classes": model_classes,
        })

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Request body must contain valid JSON."}), 400

        if isinstance(payload, dict) and "records" in payload:
            records = payload["records"]
        elif isinstance(payload, dict):
            records = [payload]
        else:
            return jsonify({
                "error": "Send one observation object or an object with a 'records' array."
            }), 400

        try:
            results = predict_records(records, model=model)
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"count": len(results), "predictions": results})

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=5000, debug=False)
