"""Unit tests for the EmotionDetection package"""

import unittest

from EmotionDetection import emotion_detector


class TestEmotionDetection(unittest.TestCase):
    """Test that emotion_detector returns the expected dominant emotion"""

    def test_anger_detector(self):
        """A statement full of anger should have anger as dominant emotion"""
        result = emotion_detector("I hate working long hours")
        self.assertEqual(result["dominant_emotion"], "anger")

    def test_disgust_detector(self):
        """A statement full of disgust should have disgust as dominant emotion"""
        result = emotion_detector("I am disgusted by this food")
        self.assertEqual(result["dominant_emotion"], "disgust")

    def test_fear_detector(self):
        """A statement full of fear should have fear as dominant emotion"""
        result = emotion_detector("I am afraid of the dark")
        self.assertEqual(result["dominant_emotion"], "fear")

    def test_joy_detector(self):
        """A statement full of joy should have joy as dominant emotion"""
        result = emotion_detector("I am so happy I am doing this")
        self.assertEqual(result["dominant_emotion"], "joy")

    def test_sadness_detector(self):
        """A statement full of sadness should have sadness as dominant emotion"""
        result = emotion_detector("Hello. I am tired. I sure am tired")
        self.assertEqual(result["dominant_emotion"], "sadness")

    def test_check_empty_input(self):
        """A blank text has no dominant emotion at all"""
        result = emotion_detector(" ")
        self.assertIsNone(result["dominant_emotion"])


if __name__ == "__main__":
    unittest.main()
