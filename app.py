import os
import base64
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from PIL import Image
import cv2
import numpy as np


# Load env variables

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")

load_dotenv(ENV_PATH)

API_KEY = os.getenv("AI_API_KEY")
print("🔑 API_KEY loaded:", "YES" if API_KEY else "NO")
 
app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------- Utility: basic skin tone extraction ----------
def estimate_skin_tone(image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Skin color HSV range (approx)
    lower = np.array([0, 20, 70], dtype=np.uint8)
    upper = np.array([20, 255, 255], dtype=np.uint8)

    mask = cv2.inRange(img, lower, upper)
    skin_pixels = img[mask > 0]

    if len(skin_pixels) < 100:
        return "Unknown"

    avg_hue = np.mean(skin_pixels[:, 0])

    if avg_hue < 7:
        return "Fair"
    elif avg_hue < 12:
        return "Medium"
    else:
        return "Deep"

# ---------- Main API ----------
@app.route("/analyze", methods=["POST"])
def analyze():
    print("🔥 /analyze endpoint HIT")

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    # Save file
    filename = file.filename
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)
    print("✅ File saved at:", filepath)

    # Convert to base64
    with open(filepath, "rb") as img_file:
        encoded = base64.b64encode(img_file.read()).decode("utf-8")

    # ---- AI Vision Prompt ----
    prompt = """
    You are a fashion and appearance analysis expert.
    Analyze the person in the image and respond ONLY in JSON.

    Required keys:
    - body_shape (e.g., Rectangle, Pear, Hourglass, Inverted Triangle)
    - face_shape (e.g., Oval, Round, Square, Diamond, Heart)

    Be realistic and conservative.
    """

    try:
        response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": "gpt-4o-mini",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{encoded}"
                                }
                            }
                        ]
                    }
                ],
                "temperature": 0.3
            }
        )

        ai_data = response.json()
        import json
        content = ai_data["choices"][0]["message"]["content"]
        parsed = json.loads(content)

    except Exception as e:
        print("❌ AI Error:", e)
        parsed = {
            "body_shape": "Unknown",
            "face_shape": "Unknown"
        }

    # ---- Skin tone from OpenCV ----
    skin_tone = estimate_skin_tone(filepath)

    return jsonify({
        "body_shape": parsed.get("body_shape", "Unknown"),
        "face_shape": parsed.get("face_shape", "Unknown"),
        "skin_tone": skin_tone
    })



    # ---- AI Vision Prompt ----
    prompt = """
    You are a fashion and appearance analysis expert.
    Analyze the person in the image and respond ONLY in JSON.

    Required keys:
    - body_shape (e.g., Rectangle, Pear, Hourglass, Inverted Triangle)
    - face_shape (e.g., Oval, Round, Square, Diamond, Heart)

    Be realistic and conservative.
    """

    # ---- Example Vision API call (OpenAI-style / Groq-ready) ----
    response = requests.post(
    "https://api.openai.com/v1/chat/completions",
    headers={
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    },
    json={
        "model": "gpt-4o-mini",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}
                ]
            }
        ],
        "temperature": 0.3
    }
)

    ai_data = response.json()

    try:
        content = ai_data["choices"][0]["message"]["content"]
        parsed = eval(content)  # safe only because we control prompt
    except:
        parsed = {
            "body_shape": "Unknown",
            "face_shape": "Unknown"
        }

    # ---- Skin tone from OpenCV ----
    skin_tone = estimate_skin_tone(filepath)

    return jsonify({
        "body_shape": parsed.get("body_shape", "Unknown"),
        "face_shape": parsed.get("face_shape", "Unknown"),
        "skin_tone": skin_tone
    })


if __name__ == "__main__":
    app.run(debug=True)
