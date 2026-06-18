"""Watson NLP based emotion detection service wrapper."""

from __future__ import annotations

import json
from urllib import error, request

WATSON_NLP_URL = (
    "https://sn-watson-emotion.labs.skills.network/"
    "v1/watson.runtime.nlp.v1/NlpService/EmotionPredict"
)

WATSON_NLP_HEADERS = {
    "Content-Type": "application/json",
    "grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock",
}

EMOTIONS = ("anger", "disgust", "fear", "joy", "sadness")


def _empty_response() -> dict[str, float | None | str | None]:
    """Return the assignment's required response for invalid text."""
    return {
        "anger": None,
        "disgust": None,
        "fear": None,
        "joy": None,
        "sadness": None,
        "dominant_emotion": None,
    }


def _call_watson(text_to_analyze: str) -> tuple[int, dict]:
    """Call the Watson NLP endpoint and return status code plus JSON body."""
    payload = json.dumps({"raw_document": {"text": text_to_analyze}}).encode("utf-8")
    watson_request = request.Request(
        WATSON_NLP_URL,
        data=payload,
        headers=WATSON_NLP_HEADERS,
        method="POST",
    )

    try:
        with request.urlopen(watson_request, timeout=20) as response:
            response_body = response.read().decode("utf-8")
            return response.status, json.loads(response_body)
    except error.HTTPError as err:
        response_body = err.read().decode("utf-8") if err.fp else "{}"
        try:
            return err.code, json.loads(response_body)
        except json.JSONDecodeError:
            return err.code, {}


def emotion_detector(text_to_analyze: str) -> dict[str, float | None | str | None]:
    """Analyze text and return emotion scores with the dominant emotion."""
    if not text_to_analyze or not text_to_analyze.strip():
        return _empty_response()

    status_code, response_data = _call_watson(text_to_analyze)
    if status_code == 400:
        return _empty_response()

    emotion_scores = response_data["emotionPredictions"][0]["emotion"]
    formatted_response = {emotion: emotion_scores[emotion] for emotion in EMOTIONS}
    formatted_response["dominant_emotion"] = max(
        formatted_response,
        key=formatted_response.get,
    )

    return formatted_response
