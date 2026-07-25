"""
SALINGO Translation Service (Flask + OpenAI)
---------------------------------------------
Run locally:
    flask --app main run --host 0.0.0.0 --port 8000

Run in production:
    gunicorn -w 2 -b 0.0.0.0:8000 main:app

This service runs on its own host/server. languageManagement.php
(via ai_bridge.php) and the test website both call this over HTTP.
"""

import shutil
import tempfile
from pathlib import Path

from flask import Flask, request, jsonify
from flask_cors import CORS

import translation_agent as agent

app = Flask(__name__)

# Allow the PHP server and the test website (different hosts) to call this.
# Lock this down to your actual domains in production.
CORS(app, resources={r"/*": {"origins": "*"}})

ALLOWED_EXTENSIONS = {".csv", ".pdf"}


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/languages")
def languages():
    return jsonify({"trained_languages": agent.list_trained_languages()})


@app.post("/translate")
def translate():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    language = (data.get("language") or "").strip()
    direction = data.get("direction", "to_english")

    if direction not in ("to_english", "from_english"):
        return jsonify({"detail": "direction must be 'to_english' or 'from_english'"}), 400
    if not text:
        return jsonify({"detail": "text is empty"}), 400
    if not language:
        return jsonify({"detail": "language is empty"}), 400

    try:
        result = agent.translate_text(text, language, direction)
    except Exception as e:
        return jsonify({"detail": f"Translation failed: {e}"}), 500

    return jsonify(result)


@app.post("/train")
def train():
    language = request.form.get("language", "").strip()
    file = request.files.get("file")

    if not language:
        return jsonify({"detail": "language is required"}), 400
    if not file or not file.filename:
        return jsonify({"detail": "file is required"}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"detail": "Only .csv and .pdf files are supported"}), 400

    tmp_dir = Path(tempfile.mkdtemp())
    tmp_path = tmp_dir / file.filename
    try:
        file.save(str(tmp_path))
        result = agent.train_language(language, str(tmp_path))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if not result["success"]:
        return jsonify({"detail": result["message"]}), 400

    return jsonify(result)


@app.delete("/languages/<language>")
def delete_language(language):
    deleted = agent.delete_language(language)
    if not deleted:
        return jsonify({"detail": "Language not found / not trained yet"}), 404
    return jsonify({"success": True, "message": f"Deleted training data for '{language}'"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
