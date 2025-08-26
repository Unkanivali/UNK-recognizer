
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.feature import hog
import base64

SYMS = ['.', '|', 'x', '+', 'o', '^']
BASE5 = ['.', '|', 'x', '+', 'o']

class Recognizer:
    def __init__(self, font_path="fonts/UNK-Encoder-Big-v3b.ttf", template_size=256):
        self.font_path = font_path
        self.template_size = template_size
        self.templates = {ch: self._render_symbol(ch, size=template_size) for ch in SYMS}
        self.templates_hog = {ch: self._hog(self.templates[ch]) for ch in SYMS}

    def _render_symbol(self, ch, size=256):
        img = Image.new("L", (size, size), 255)
        draw = ImageDraw.Draw(img)
        f = ImageFont.truetype(self.font_path, size=int(size*0.88))
        w, h = draw.textsize(ch, font=f)
        draw.text(((size-w)//2, (size-h)//2), ch, font=f, fill=0)
        return np.array(img)

    def _hog(self, arr):
        return hog(cv2.resize(arr, (96,96)), pixels_per_cell=(12,12), cells_per_block=(2,2), feature_vector=True)

    def _classify_patch(self, patch):
        g = cv2.resize(patch, (96,96))
        feat = hog(g, pixels_per_cell=(12,12), cells_per_block=(2,2), feature_vector=True)
        ch, best = None, 1e9
        for k, v in self.templates_hog.items():
            d = np.linalg.norm(feat - v)
            if d < best: ch, best = k, d
        return ch, float(best)

    def decode_image(self, image_bgr):
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 31, 10)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel, iterations=1)

        # Connected components
        n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        boxes = []
        for i in range(1, n):
            x,y,w,h,area = stats[i]
            if area < 80: continue
            ar = w/float(h)
            if 0.4 < ar < 2.2:
                boxes.append((x,y,w,h))
        boxes.sort(key=lambda b: b[0])

        tokens, out_boxes, scores = [], [], []
        for (x,y,w,h) in boxes:
            patch = bw[y:y+h, x:x+w]
            ch, score = self._classify_patch(patch)
            tokens.append(ch if ch else '?')
            out_boxes.append([int(x),int(y),int(w),int(h)])
            scores.append(score)

        # Group by caret and decode triplets
        words, cur = [], []
        for ch in tokens:
            if ch == '^':
                if cur: words.append(''.join(cur)); cur=[]
                words.append(' / ')
            else:
                cur.append(ch)
        if cur: words.append(''.join(cur))

        def triplet_to_letter(t):
            try:
                a = BASE5.index(t[0]); b = BASE5.index(t[1]); c = BASE5.index(t[2])
            except ValueError:
                return '?'
            idx = a*25 + b*5 + c
            return chr(65 + idx) if 0 <= idx < 26 else '?'

        decoded_parts = []
        for w in words:
            if w == ' / ':
                decoded_parts.append(' / ')
            else:
                glyphs = list(w)
                letters = [triplet_to_letter(glyphs[i:i+3]) for i in range(0, len(glyphs), 3)]
                decoded_parts.append(''.join(letters))
        decoded = ''.join(decoded_parts).replace('  /  ', ' / ').strip()

        return {"decoded": decoded, "tokens": tokens, "boxes": out_boxes, "scores": scores}

def read_image_from_upload(file_storage_or_bytes):
    import numpy as np, cv2
    if hasattr(file_storage_or_bytes, 'read'):
        data = file_storage_or_bytes.read()
    else:
        data = file_storage_or_bytes
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img

def read_image_from_b64(data_url):
    if data_url.startswith("data:"):
        b64 = data_url.split(",",1)[1]
    else:
        b64 = data_url
    data = base64.b64decode(b64)
    return read_image_from_upload(data)
