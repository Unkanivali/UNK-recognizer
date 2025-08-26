
from flask import Flask, request, jsonify
from recognizer import Recognizer, read_image_from_upload, read_image_from_b64
import os

app = Flask(__name__)
REC = Recognizer(font_path=os.path.join("fonts","UNK-Encoder-Big-v3b.ttf"))

@app.route("/health", methods=["GET"])
def health():
    return jsonify(ok=True, symbols=['.','|','x','+','o','^'])

@app.route("/decode", methods=["POST"])
def decode():
    if request.files.get("image"):
        img = read_image_from_upload(request.files["image"])
    else:
        js = request.get_json(silent=True) or {}
        if "image_b64" in js:
            img = read_image_from_b64(js["image_b64"])
        else:
            return jsonify(error="No image provided. Use multipart 'image' or JSON 'image_b64'."), 400

    if img is None:
        return jsonify(error="Failed to read image"), 400

    result = REC.decode_image(img)
    return jsonify(result), 200

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
