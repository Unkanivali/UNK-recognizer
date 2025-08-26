
# UNK Recognizer API (Option A — Template-based)

A tiny web API that decodes Unkanivali Base44 glyphs deterministically (no OCR training).
It renders font-derived templates for the six primitives (`. | x + o ^`), then uses
connected components + HOG template matching to classify each symbol and decode text.

## Endpoints

- `GET /health` → check server
- `POST /decode` → send an image, get JSON back

**Request (either):**
- Multipart: field `image` (PNG/JPG)
- JSON: `{ "image_b64": "<base64 or data URL>" }`

**Response JSON**
```json
{
  "decoded": "HELLO / UNK",
  "tokens": [".","|","+","...", "^", ...],
  "boxes": [[x,y,w,h], ...],
  "scores": [float, ...]
}
```

## Run locally

```bash
pip install -r requirements.txt
python app.py
# open http://localhost:7860/health
```

## Deploy

**Render**
- Build: `pip install -r requirements.txt`
- Start: `gunicorn app:app`

**Hugging Face Spaces**
- Create Space → upload these files; it will install from `requirements.txt`.

## Notes
- The bundled font **UNK-Encoder-Big-v3b.ttf** ensures templates match your artworks.
- For best results: symbols ≥ ~48px wide in your photo, good contrast, minimal glare.
