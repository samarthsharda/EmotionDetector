"""Unit tests for the EmotionDetection package."""

import unittest
from unittest.mock import patch

from EmotionDetection import emotion_detector


class TestEmotionDetector(unittest.TestCase):
    """Validate dominant emotion mapping and invalid input handling."""

    @staticmethod
    def _watson_response(emotion_scores):
        return 200, [{"emotionPredictions": [{"emotion": emotion_scores}]}][0]

    def test_joy_is_dominant(self):
        """Text with highest joy score should return joy as dominant."""
        scores = {
            "anger": 0.01,
            "disgust": 0.02,
            "fear": 0.03,
            "joy": 0.90,
            "sadness": 0.04,
        }
        with patch("EmotionDetection.emotion_detection._call_watson") as mock_call:
            mock_call.return_value = self._watson_response(scores)
            result = emotion_detector("I am glad this project works.")

        self.assertEqual(result["dominant_emotion"], "joy")
        self.assertEqual(result["joy"], 0.90)

    def test_anger_is_dominant(self):
        """Text with highest anger score should return anger as dominant."""
        scores = {
            "anger": 0.88,
            "disgust": 0.02,
            "fear": 0.04,
            "joy": 0.01,
            "sadness": 0.05,
        }
        with patch("EmotionDetection.emotion_detection._call_watson") as mock_call:
            mock_call.return_value = self._watson_response(scores)
            result = emotion_detector("I am really angry about the delay.")

        self.assertEqual(result["dominant_emotion"], "anger")

    def test_blank_text_returns_none_values(self):
        """Blank input should return None for every emotion field."""
        result = emotion_detector("   ")

        expected = {
            "anger": None,
            "disgust": None,
            "fear": None,
            "joy": None,
            "sadness": None,
            "dominant_emotion": None,
        }
        self.assertEqual(result, expected)

    def test_status_code_400_returns_none_values(self):
        """Watson status code 400 should be handled gracefully."""
        with patch("EmotionDetection.emotion_detection._call_watson") as mock_call:
            mock_call.return_value = 400, {}
            result = emotion_detector("invalid text")

        self.assertIsNone(result["dominant_emotion"])


if __name__ == "__main__":
    unittest.main()
