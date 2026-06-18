"""Unit tests for the EmotionDetection package."""

import json
import unittest
from unittest.mock import patch

from EmotionDetection.emotion_detection import emotion_detector


class MockResponse:
    """Simple mock response that matches the fields used by emotion_detector."""

    def __init__(self, status_code, response_data):
        self.status_code = status_code
        self.text = json.dumps(response_data)


class TestEmotionDetector(unittest.TestCase):
    """Validate all required dominant emotions and error handling."""

    @staticmethod
    def _mock_watson_response(scores):
        return MockResponse(200, {"emotionPredictions": [{"emotion": scores}]})

    def _assert_dominant_emotion(self, sentence, expected_emotion, scores):
        with patch("EmotionDetection.emotion_detection.requests.post") as mock_post:
            mock_post.return_value = self._mock_watson_response(scores)
            result = emotion_detector(sentence)

        self.assertEqual(result["dominant_emotion"], expected_emotion)
        self.assertEqual(result[expected_emotion], scores[expected_emotion])

    def test_anger(self):
        """Validate anger as dominant emotion."""
        self._assert_dominant_emotion(
            "I am really angry about the delay",
            "anger",
            {"anger": 0.90, "disgust": 0.02, "fear": 0.03, "joy": 0.01, "sadness": 0.04},
        )

    def test_disgust(self):
        """Validate disgust as dominant emotion."""
        self._assert_dominant_emotion(
            "I am disgusted by this behavior",
            "disgust",
            {"anger": 0.02, "disgust": 0.90, "fear": 0.03, "joy": 0.01, "sadness": 0.04},
        )

    def test_fear(self):
        """Validate fear as dominant emotion."""
        self._assert_dominant_emotion(
            "I am afraid this will fail",
            "fear",
            {"anger": 0.02, "disgust": 0.03, "fear": 0.90, "joy": 0.01, "sadness": 0.04},
        )

    def test_joy(self):
        """Validate joy as dominant emotion."""
        self._assert_dominant_emotion(
            "I am happy this worked",
            "joy",
            {"anger": 0.01, "disgust": 0.02, "fear": 0.03, "joy": 0.90, "sadness": 0.04},
        )

    def test_sadness(self):
        """Validate sadness as dominant emotion."""
        self._assert_dominant_emotion(
            "I am sad about the result",
            "sadness",
            {"anger": 0.01, "disgust": 0.02, "fear": 0.03, "joy": 0.04, "sadness": 0.90},
        )

    def test_status_code_400_returns_none_values(self):
        """Watson status code 400 should be handled gracefully."""
        with patch("EmotionDetection.emotion_detection.requests.post") as mock_post:
            mock_post.return_value = MockResponse(400, {})
            result = emotion_detector("")

        expected = {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None,
        }
        self.assertEqual(result, expected)


if __name__ == "__main__":
    unittest.main()
