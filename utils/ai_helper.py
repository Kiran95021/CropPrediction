"""Gemini-powered farming guidance with a no-key local fallback."""
from __future__ import annotations
import os
from google import genai


def fallback(crop, profile):
    return {"description": f"{crop.title()} is recommended for conditions similar to the values you provided.",
            "tips": "Use certified seed, prepare a well-drained seedbed, and monitor the field weekly.",
            "fertilizer": "Base fertilizer decisions on a local soil test; split nitrogen applications where appropriate.",
            "precautions": "Avoid over-irrigation and follow local pesticide labels and safety guidance.",
            "pest_prevention": "Use crop rotation, field sanitation, and integrated pest management.",
            "climate": f"The suggested profile is {profile['temperature']} with pH {profile['ph']}."}


def get_ai_advice(crop, inputs, profile):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return fallback(crop, profile)
    prompt = f"""You are an agricultural assistant. Give concise, practical guidance for {crop}.
Inputs: {inputs}. Reference profile: {profile}. Return exactly six labelled lines:
Description:, Tips:, Fertilizer:, Precautions:, Pest prevention:, Climate:. Do not claim to replace a local agronomist."""
    try:
        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            contents=prompt,
        )
        lines = (response.text or "").strip().splitlines()
        advice = fallback(crop, profile)
        mapping = {"description": "Description", "tips": "Tips", "fertilizer": "Fertilizer", "precautions": "Precautions", "pest_prevention": "Pest prevention", "climate": "Climate"}
        for key_name, label in mapping.items():
            match = next((line for line in lines if line.lower().startswith(label.lower() + ":")), None)
            if match:
                advice[key_name] = match.split(":", 1)[1].strip()
        return advice
    except Exception:
        return fallback(crop, profile)
