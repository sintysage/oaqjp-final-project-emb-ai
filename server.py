"""Flask web server for the Emotion Detection application"""

from flask import Flask, render_template, request

from EmotionDetection import emotion_detector

app = Flask(__name__)


@app.route("/")
def index():
    """Render the home page with the input form"""
    return render_template("index.html")


@app.route("/emotionDetector")
def detect_emotion():
    """Return the emotion analysis of the text sent by the web page"""
    text_to_analyze = request.args.get("textToAnalyze")
    if text_to_analyze is None or not text_to_analyze.strip():
        return "Invalid text! Please try again!"
    result = emotion_detector(text_to_analyze)
    if result["dominant_emotion"] is None:
        return "Invalid text! Please try again!"
    return (
        f"For the given text: {text_to_analyze}, the dominant emotion is "
        f"{result['dominant_emotion']}. The complete analysis is: "
        f"anger = {result['anger']}, disgust = {result['disgust']}, "
        f"fear = {result['fear']}, joy = {result['joy']}, "
        f"sadness = {result['sadness']}."
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
