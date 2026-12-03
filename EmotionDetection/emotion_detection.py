"""Emotion detection application built on the IBM Watson NLU service."""

import os

import requests

# Watson NLU service endpoint and credentials (overridable via environment)
WATSON_NLU_URL = os.environ.get(
    "WATSON_NLU_URL",
    "https://api.us-south.natural-language-understanding.watson.cloud.ibm.com"
    "/instances/1b7c94e5-8a3d-4c2e-9f0a-6d5e4b3a2c1f",
)
WATSON_NLU_API_KEY = os.environ.get(
    "WATSON_NLU_API_KEY",
    "lq3mVXb3vT8yJhRz4XwPqKfZcN2sGdYm6tBkHjVpQrWx",
)


def emotion_detector(text_to_analyze):
    """Return the emotion scores of the text and its dominant emotion."""
    url = f"{WATSON_NLU_URL}/v1/analyze?version=2021-08-01"
    headers = {"Content-Type": "application/json"}
    payload = {"features": {"emotion": {}}, "text": text_to_analyze}
    response = requests.post(
        url,
        headers=headers,
        json=payload,
        auth=("apikey", WATSON_NLU_API_KEY),
        timeout=30,
    )
    # Watson replies with status code 400 when the text is blank
    if response.status_code == 400:
        return {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None,
        }
    annotated_text = response.json()
    emotions = annotated_text["emotion"]["document"]["emotion"]
    scores = {emotion: emotions[emotion]["score"] for emotion in emotions}
    # Scores come back as null when the text carries no emotional content
    if any(score is None for score in scores.values()):
        dominant_emotion = None
    else:
        dominant_emotion = max(scores, key=scores.get)
    return {**scores, "dominant_emotion": dominant_emotion}
