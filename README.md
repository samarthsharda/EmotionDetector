# Final Project

Project name: Final Project

AI-based web application that detects emotions from text using the Watson NLP
emotion model endpoint.

## Project Structure

```text
oaqjp-final-project-emb-ai/
|-- EmotionDetection/
|   |-- __init__.py
|   `-- emotion_detection.py
|-- static/
|   `-- style.css
|-- templates/
|   `-- index.html
|-- tests/
|   `-- test_emotion_detection.py
|-- requirements.txt
`-- server.py
```

## Run Locally

```bash
pip install -r requirements.txt
python server.py
```

Open `http://127.0.0.1:5000` in the browser.

## Run Tests

```bash
python -m unittest discover tests
```

## Static Code Analysis

```bash
python -m pylint server.py EmotionDetection tests
```
