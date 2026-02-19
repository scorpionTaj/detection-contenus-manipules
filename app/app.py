"""
app.py — Flask Web Application
Multimodal Fake Content Detection on Social Media
"""

import os
import sys
import uuid

from flask import Flask, render_template, request, jsonify
from PIL import Image
from werkzeug.utils import secure_filename

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
# Try multiple model filenames (notebook saves as model_improved.pth)
_MODEL_CANDIDATES = [
    os.path.join(PROJECT_DIR, "model_final.pth"),
    os.path.join(BASE_DIR, "model_improved.pth"),
    os.path.join(PROJECT_DIR, "model_improved.pth"),
    os.path.join(PROJECT_DIR, "model_checkpoint_enhanced.pth"),
]
MODEL_PATH = next((p for p in _MODEL_CANDIDATES if os.path.isfile(p)), _MODEL_CANDIDATES[0])
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------------------------------------------------------------------
# Flask setup
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp", "bmp"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ---------------------------------------------------------------------------
# Load model (lazy singleton)
# ---------------------------------------------------------------------------
_predictor = None


def get_predictor():
    global _predictor
    if _predictor is None:
        from model import Predictor

        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError(
                f"Model weights not found at {MODEL_PATH}. "
                "Place model_final.pth in the project root."
            )
        print(f"⏳ Loading model from {MODEL_PATH} …")
        _predictor = Predictor(MODEL_PATH)
        print("✅ Model loaded successfully!")
    return _predictor


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts JSON or multipart form data with:
      - text (str, required): the social media post text
      - image (file, optional): attached media
    Returns JSON: {label, confidence, fake_prob, real_prob}
    """
    text = request.form.get("text", "").strip()
    if not text:
        return jsonify({"error": "Veuillez fournir un texte à analyser."}), 400

    image = None
    image_url = None

    if "image" in request.files:
        file = request.files["image"]
        if file and file.filename and allowed_file(file.filename):
            ext = file.filename.rsplit(".", 1)[1].lower()
            filename = f"{uuid.uuid4().hex}.{ext}"
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)
            image = Image.open(filepath)
            image_url = f"/static/uploads/{filename}"

    try:
        predictor = get_predictor()
        result = predictor.predict(text, image)
        result["image_url"] = image_url

        # Store in history
        from datetime import datetime
        _history.append({
            "text": text[:120] + ("..." if len(text) > 120 else ""),
            "label": result["label"],
            "confidence": result["confidence"],
            "fake_prob": result["fake_prob"],
            "real_prob": result["real_prob"],
            "has_image": image is not None,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        })

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Analysis history (in-memory for simplicity)
# ---------------------------------------------------------------------------
_history = []


@app.route("/history")
def history():
    """Return the last 20 analysis results (most recent first)."""
    return jsonify(_history[::-1][:20])


@app.route("/health")
def health():
    return jsonify({"status": "ok"})



# ---------------------------------------------------------------------------
# Entry‑point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Pre-load model at startup
    try:
        get_predictor()
    except FileNotFoundError as e:
        print(f"⚠️  {e}")
        print("The server will start, but predictions will fail until the model is available.")

    app.run(host="0.0.0.0", port=5000, debug=True)
