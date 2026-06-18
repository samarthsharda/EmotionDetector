import json

import requests

WATSON_NLP_URL = (
    "https://sn-watson-emotion.labs.skills.network/"
    "v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
)

WATSON_NLP_HEADERS = {
    "Content-Type": "application/json",
    "grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock",
}

EMOTIONS = ("anger", "disgust", "fear", "joy", "sadness")


def _empty_response():
    """Return the assignment's required response for invalid text."""
    return {
        "anger": None,
        "disgust": None,
        "fear": None,
        "joy": None,
        "sadness": None,
        "dominant_emotion": None,
    }


def emotion_detector(text_to_analyze):
    """Analyze text and return emotion scores with the dominant emotion."""
    input_json = {"raw_document": {"text": text_to_analyze}}
    response = requests.post(
        WATSON_NLP_URL,
        json=input_json,
        headers=WATSON_NLP_HEADERS,
        timeout=20,
    )

    if response.status_code == 400:
        return _empty_response()

    response_data = json.loads(response.text)
    emotion_scores = response_data["emotionPredictions"][0]["emotion"]
    formatted_response = {emotion: emotion_scores[emotion] for emotion in EMOTIONS}
    formatted_response["dominant_emotion"] = max(
        formatted_response,
        key=formatted_response.get,
    )

    return formatted_response
