"""
Fully local Chinese (also Japanese / Korean) -> English manga / manhua / manhwa translator.

Pipeline, per page (long webtoon strips are cut into page-sized slices first):

  1. OCR            RapidOCR (PP-OCRv6 models, ONNX, CPU)  -> one box per text line/column
  2. Bubble finder  flood-fill the white (or black) region that surrounds each text line, so
                    every speech bubble is found *by its outline*, not guessed from distances.
                    Text that is not inside a bubble is treated as "raw" text on the artwork.
  3. Translate      one request per page to a local Ollama model, with page context + glossary
  4. Clean          bubbles: flat-fill the text away.  raw text: inpaint (LaMa if present, else OpenCV)
  5. Typeset        fit the English into the real bubble shape with the largest font that fits
                    (every line is checked against the bubble outline, long words are hyphenated when
                    that clearly helps, and font sizes are kept consistent across the page)

Usage:
    python manga_translator.py page.jpg
    python manga_translator.py chapter_folder/ -o translated/ --model qwen3.5:4b
"""
import argparse
import gc
import json
import math
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ----------------------------------------------------------------------------------------
# Settings you may want to tweak
# ----------------------------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3.5:4b"      # fits comfortably in 8 GB RAM next to the OCR models
OLLAMA_NUM_CTX = 4096             # small context = small KV cache = less RAM
MIN_OCR_CONF = 0.50               # lines below this are almost always art / noise
LIGHT_T, DARK_T = 190, 70         # gray levels that count as "white bubble" / "black box"
MAX_BUBBLE_FRACTION = 0.22        # a "bubble" bigger than this share of the page is background (or a leak, see restrict_to_text)
FLAT_LIGHT, FLAT_DARK = 225, 35   # oversized regions are cut down to pixels at least this white / black
MIN_FONT = 10
BUBBLE_GAP = 0.55                 # lines closer than this (x text size) belong to the same balloon
NECK_CUT = 0.5                    # bubble 'necks' narrower than this (x text size) are cut off
RAW_GAP = 1.0                     # same, for text that is not in a bubble
BUBBLE_ENCLOSURE = 0.65           # a bubble must cover at least this share of the area around its text, else it is lettering on art
LAMA_MODEL = "lama_fp32.onnx"     # optional, see notes; used only if this file exists

SCRIPT_RE = {                     # a line must contain at least one character of the source script
    "zh": re.compile(r"[\u3400-\u9fff\uf900-\ufaff]"),
    "ja": re.compile(r"[\u3040-\u30ff\u3400-\u9fff]"),
    "ko": re.compile(r"[\uac00-\ud7af\u3400-\u9fff]"),
}
LANG_NAME = {"zh": "Chinese", "ja": "Japanese", "ko": "Korean"}


# ----------------------------------------------------------------------------------------
# Data structures
# ----------------------------------------------------------------------------------------
@dataclass
class Line:
    """One OCR text line (for vertical text: one column)."""
    x1: int
    y1: int
    x2: int
    y2: int
    text: str
    conf: float
    polarity: str = "light"       # light = dark text on light background

    w = property(lambda s: s.x2 - s.x1)
    h = property(lambda s: s.y2 - s.y1)
    cx = property(lambda s: (s.x1 + s.x2) / 2)
    cy = property(lambda s: (s.y1 + s.y2) / 2)
    thickness = property(lambda s: min(s.x2 - s.x1, s.y2 - s.y1))
    vertical = property(lambda s: (s.y2 - s.y1) >= (s.x2 - s.x1) * 1.25)


@dataclass
class Block:
    """One thing to translate: a speech bubble (or one cluster inside it) or a piece of raw text."""
    lines: list
    kind: str                     # "bubble" or "raw"
    polarity: str
    shape: object = None          # bubble interior mask (uint8, cropped to shape_origin)
    shape_origin: tuple = (0, 0)
    text: str = ""
    translation: str = ""

    @property
    def bbox(self):
        return (min(l.x1 for l in self.lines), min(l.y1 for l in self.lines),
                max(l.x2 for l in self.lines), max(l.y2 for l in self.lines))

    @property
    def thickness(self):
        return float(np.median([l.thickness for l in self.lines]))


# ----------------------------------------------------------------------------------------
# Image I/O (cv2.imread breaks on non-ASCII Windows paths, so go through numpy)
# ----------------------------------------------------------------------------------------
def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path, img):
    ext = Path(path).suffix.lower() or ".png"
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError(f"Could not encode {path}")
    buf.tofile(str(path))


# ----------------------------------------------------------------------------------------
# 1. OCR
# ----------------------------------------------------------------------------------------
def load_ocr(src="zh", size="small"):
    """
    Default = the PP-OCRv6 'small' models that ship inside the rapidocr wheel (offline, ~30 MB).
    size="medium" downloads a larger, more accurate model on first use.
    """
    from rapidocr import RapidOCR, OCRVersion, ModelType, LangRec

    params = {"Global.log_level": "warning"}
    if src == "ja":
        params["Rec.lang_type"] = LangRec.JAPAN
    elif src == "ko":                       # v6 has no Korean model, v5 does (downloads on first use)
        params.update({"Det.ocr_version": OCRVersion.PPOCRV5, "Det.model_type": ModelType.MOBILE,
                       "Rec.ocr_version": OCRVersion.PPOCRV5, "Rec.model_type": ModelType.MOBILE,
                       "Rec.lang_type": LangRec.KOREAN})
    if size == "medium" and src != "ko":
        params.update({"Det.model_type": ModelType.MEDIUM, "Rec.model_type": ModelType.MEDIUM})
    return RapidOCR(params=params)


def detect_text(ocr, img, src="zh"):
    """Single OCR pass. (The old code ran OCR twice at two scales, which doubled the time and
    created duplicate/ghost detections.)  The angle classifier is off: manga text is never upside down."""
    result = ocr(img, use_cls=False)
    lines = []
    if result is None or result.boxes is None:
        return lines
    height, width = img.shape[:2]
    for box, text, conf in zip(result.boxes, result.txts, result.scores):
        text = text.strip()
        if not text or float(conf) < MIN_OCR_CONF or not SCRIPT_RE[src].search(text):
            continue
        pts = np.asarray(box, dtype=np.float32)
        x1, y1 = np.floor(pts.min(axis=0)).astype(int)
        x2, y2 = np.ceil(pts.max(axis=0)).astype(int)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        if x2 - x1 < 6 or y2 - y1 < 6:
            continue
        lines.append(Line(int(x1), int(y1), int(x2), int(y2), text, float(conf)))
    return lines


# ----------------------------------------------------------------------------------------
# 2. Bubble finding
# ----------------------------------------------------------------------------------------
def cluster_lines(lines, factor):
    """Single-link clustering: two lines join if the gap between their boxes is small
    relative to the text size (factor * thickness)."""
    parent = list(range(len(lines)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            a, b = lines[i], lines[j]
            dx = max(0, max(a.x1, b.x1) - min(a.x2, b.x2))
            dy = max(0, max(a.y1, b.y1) - min(a.y2, b.y2))
            if math.hypot(dx, dy) <= factor * min(a.thickness, b.thickness):
                parent[find(i)] = find(j)
    groups = {}
    for i, line in enumerate(lines):
        groups.setdefault(find(i), []).append(line)
    return list(groups.values())


def order_lines(lines):
    """Reading order inside one balloon. Vertical text: columns right -> left, top -> bottom.
    Horizontal text: rows top -> bottom, left -> right."""
    vertical = sum(l.vertical for l in lines) * 2 >= len(lines)
    groups = []
    if vertical:
        for line in sorted(lines, key=lambda l: -l.cx):
            for g in groups:
                if abs(np.mean([m.cx for m in g]) - line.cx) < 0.6 * line.thickness:
                    g.append(line)
                    break
            else:
                groups.append([line])
        return [l for g in groups for l in sorted(g, key=lambda l: l.y1)]
    for line in sorted(lines, key=lambda l: l.cy):
        for g in groups:
            if abs(np.mean([m.cy for m in g]) - line.cy) < 0.6 * line.thickness:
                g.append(line)
                break
        else:
            groups.append([line])
    return [l for g in groups for l in sorted(g, key=lambda l: l.x1)]


def restrict_to_text(comp, gray_roi, comp_lines, x, y, polarity):
    """
    Cut an oversized region down to what a bubble would be: the genuinely flat white (or black) pixels
    within reach of the text. Light-grey artwork that the loose threshold let in drops out here.
    Returns None if too little is left to be a bubble.
    """
    height, width = comp.shape
    boxes = np.zeros((height, width), np.uint8)
    for l in comp_lines:
        cv2.rectangle(boxes, (l.x1 - x, l.y1 - y), (l.x2 - x - 1, l.y2 - y - 1), 255, cv2.FILLED)
    reach = 2.5 * float(np.median([l.thickness for l in comp_lines]))
    near = cv2.distanceTransform((boxes == 0).astype(np.uint8), cv2.DIST_L2, 5) <= reach
    flat = gray_roi >= FLAT_LIGHT if polarity == "light" else gray_roi <= FLAT_DARK
    local = (((comp > 0) & near & flat) | (boxes > 0)).astype(np.uint8) * 255
    local = cv2.morphologyEx(local, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    local = cv2.bitwise_or(local, boxes)
    text_area = sum(l.w * l.h for l in comp_lines)
    return local if cv2.countNonZero(local) >= 1.25 * text_area else None


def enclosed_fraction(shape, origin, lines, height, width):
    """
    How much of the area around some text lies inside the candidate bubble shape (0..1).
    A real speech bubble (or black caption box) wraps all the way around its text, so this is high even when
    the text sits close to the outline. Lettering painted on artwork (a sound effect over hair and screentone)
    only ever 'finds' a patch of flat colour on one side of it, so the share is low.
    """
    ox, oy = origin
    sh, sw = shape.shape
    x1, y1 = min(l.x1 for l in lines), min(l.y1 for l in lines)
    x2, y2 = max(l.x2 for l in lines), max(l.y2 for l in lines)
    m = max(8, int(0.35 * float(np.median([l.thickness for l in lines]))))
    X1, Y1, X2, Y2 = max(0, x1 - m), max(0, y1 - m), min(width, x2 + m), min(height, y2 + m)
    total = (X2 - X1) * (Y2 - Y1)
    cx1, cy1, cx2, cy2 = max(X1, ox), max(Y1, oy), min(X2, ox + sw), min(Y2, oy + sh)   # overlap with the shape's crop
    if total <= 0 or cx2 <= cx1 or cy2 <= cy1:
        return 0.0
    return cv2.countNonZero(shape[cy1 - oy:cy2 - oy, cx1 - ox:cx2 - ox]) / total


def build_blocks(gray, lines):
    """
    Find the bubble around every text line.
    A speech bubble is a connected region of white (or black) pixels enclosed by its outline.
    We paint the OCR boxes into that region (so the text itself doesn't cut holes in it),
    label connected components, and group lines by the component they sit in.
    Lines whose component is huge (= page background) or not bubble-shaped become "raw" text.
    """
    height, width = gray.shape
    page_area = height * width
    kernel = np.ones((3, 3), np.uint8)

    maps = {}
    for polarity, binary in (("light", gray >= LIGHT_T), ("dark", gray <= DARK_T)):
        mask = binary.astype(np.uint8) * 255
        for line in lines:
            if line.polarity == polarity:
                mask[max(0, line.y1 - 1):line.y2 + 1, max(0, line.x1 - 1):line.x2 + 1] = 255
        # opening removes 1-2 px bridges where a bubble outline has a gap, so the
        # bubble doesn't leak into the page background
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        maps[polarity] = (labels, stats)

    by_component, loose = {}, []
    for line in lines:
        labels, stats = maps[line.polarity]
        patch = labels[line.y1:line.y2, line.x1:line.x2].ravel()
        patch = patch[patch > 0]
        if not patch.size:
            loose.append(line)
            continue
        label = int(np.bincount(patch).argmax())
        by_component.setdefault((line.polarity, label), []).append(line)

    blocks = []
    for (polarity, label), comp_lines in by_component.items():
        labels, stats = maps[polarity]
        x, y, w, h, area = (int(v) for v in stats[label])
        text_area = sum(l.w * l.h for l in comp_lines)
        if area < 1.25 * text_area:
            loose.extend(comp_lines)
            continue
        comp = (labels[y:y + h, x:x + w] == label).astype(np.uint8) * 255
        if area > MAX_BUBBLE_FRACTION * page_area:
            # The white/black region is huge: either page background, or a real bubble that leaks into a
            # gutter / light artwork (open outline, bubble overlapping a panel edge). Keep only the part
            # around the text, and only if it is as flat as a bubble interior is; otherwise it is raw text.
            comp = restrict_to_text(comp, gray[y:y + h, x:x + w], comp_lines, x, y, polarity)
            if comp is None:
                loose.extend(comp_lines)
                continue

        # Bubbles often touch white artwork (lab coats, sky...). Opening with a disc sized to the text
        # cuts those narrow necks (and trims spiky burst outlines) while keeping the round bubble body.
        boxes = np.zeros_like(comp)
        for l in comp_lines:
            cv2.rectangle(boxes, (l.x1 - x, l.y1 - y), (l.x2 - x - 1, l.y2 - y - 1), 255, cv2.FILLED)
        radius = max(2, int(NECK_CUT * float(np.median([l.thickness for l in comp_lines]))))
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        body = cv2.bitwise_or(cv2.morphologyEx(comp, cv2.MORPH_OPEN, disc), boxes)
        n_pieces, piece_labels = cv2.connectedComponents(body, connectivity=4)

        pieces = {}
        for l in comp_lines:
            patch = piece_labels[l.y1 - y:l.y2 - y, l.x1 - x:l.x2 - x].ravel()
            patch = patch[patch > 0]
            if patch.size:
                pieces.setdefault(int(np.bincount(patch).argmax()), []).append(l)
            else:
                loose.append(l)

        for piece, piece_lines in pieces.items():
            piece_mask = (piece_labels == piece).astype(np.uint8) * 255
            contours, _ = cv2.findContours(piece_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                loose.extend(piece_lines)
                continue
            shape = np.zeros_like(piece_mask)
            cv2.drawContours(shape, contours, -1, 255, cv2.FILLED)          # fills holes left by leftover ink
            hull_area = cv2.contourArea(cv2.convexHull(np.vstack(contours)))
            if hull_area <= 0 or cv2.countNonZero(shape) / hull_area < 0.45:
                loose.extend(piece_lines)                                    # too ragged to be a bubble
                continue
            # Overlapping / touching balloons share one white region, so split by the text itself:
            # lines of one balloon sit right next to each other, different balloons have a visible gap.
            # (They are translated separately but typeset together, see typeset_bubbles.)
            for c in cluster_lines(piece_lines, factor=BUBBLE_GAP):
                # Lettering on artwork (e.g. a sound effect over screentone) can look like a light or dark "bubble"
                # to the flood fill, and a flat fill would then paint a solid box over the art. A real bubble wraps
                # around its text; if this "bubble" does not, the text is raw lettering on the artwork instead.
                if enclosed_fraction(shape, (x, y), c, height, width) < BUBBLE_ENCLOSURE:
                    loose.extend(c)
                else:
                    blocks.append(Block(order_lines(c), "bubble", polarity, shape, (x, y)))

    for cluster in cluster_lines(loose, factor=RAW_GAP):
        blocks.append(Block(order_lines(cluster), "raw", "light"))

    for block in blocks:
        block.text = "".join(l.text for l in block.lines)
    return blocks


def reading_order(blocks, width, height, rtl):
    band = 0.15 * height
    return sorted(blocks, key=lambda b: (int(((b.bbox[1] + b.bbox[3]) / 2) // band),
                                         -((b.bbox[0] + b.bbox[2]) / 2) if rtl else (b.bbox[0] + b.bbox[2]) / 2))


# ----------------------------------------------------------------------------------------
# 3. Translation (Ollama)
# ----------------------------------------------------------------------------------------
class OllamaTranslator:
    def __init__(self, model=DEFAULT_MODEL, host=OLLAMA_URL, src="zh", glossary_path=None, history=8):
        self.model, self.host, self.src = model, host.rstrip("/"), src
        self.history = deque(maxlen=history)         # last translated lines, for continuity between pages
        self.glossary = []
        if glossary_path:
            for raw in Path(glossary_path).read_text(encoding="utf-8").splitlines():
                if "=" in raw and not raw.lstrip().startswith("#"):
                    self.glossary.append(raw.strip())

    # -- plumbing ---------------------------------------------------------------------------
    def _request(self, path, payload=None, timeout=900):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(self.host + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def check(self):
        try:
            tags = self._request("/api/tags", timeout=10)
        except (urllib.error.URLError, OSError) as exc:
            sys.exit(f"Cannot reach Ollama at {self.host} ({exc}).\n"
                     f"Start it with:  ollama serve   (or open the Ollama app)")
        names = {m["name"] for m in tags.get("models", [])}
        if self.model not in names and f"{self.model}:latest" not in names:
            sys.exit(f"Model '{self.model}' is not installed. Installed: {', '.join(sorted(names)) or 'none'}\n"
                     f"Install it with:  ollama pull {self.model}")

    def _chat(self, system, user, schema=None):
        payload = {
            "model": self.model, "stream": False, "think": False, "keep_alive": "10m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": 0.3, "num_ctx": OLLAMA_NUM_CTX, "num_predict": 1500},
        }
        if schema:
            payload["format"] = schema
        try:
            reply = self._request("/api/chat", payload)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "ignore")
            if exc.code == 400 and "think" in body.lower():      # older Ollama / model without thinking support
                payload.pop("think")
                reply = self._request("/api/chat", payload)
            else:
                raise RuntimeError(f"Ollama error {exc.code}: {body[:300]}")
        text = reply.get("message", {}).get("content", "")
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()

    # -- translation ------------------------------------------------------------------------
    def translate(self, texts):
        """texts: list of source strings in reading order -> list of English strings (same length)."""
        if not texts:
            return []
        lang = LANG_NAME[self.src]
        system = (
            f"You are a professional {lang}-to-English manga/manhua translator.\n"
            "You receive numbered text balloons from ONE page, in reading order. The text was read by OCR, "
            "so it may contain wrong or missing characters; use the neighbouring balloons to work out what "
            "was really meant.\n"
            "Rules:\n"
            "- Translate every balloon into natural, concise English, the way a good comics translator would. "
            "Keep each speaker's tone, slang and sarcasm.\n"
            "- Space in a balloon is tight and the lettering font is wide: use as few words as possible, prefer "
            "short common words and contractions, drop filler, and never pad. Long words force tiny letters.\n"
            "- Keep character names consistent with the glossary and the earlier lines.\n"
            "- Sound effects become a short English sound word (e.g. THUD).\n"
            "- Never explain, never add notes, never merge or split balloons.\n"
            "- If a balloon is only OCR noise, return an empty string for it.\n"
            'Reply with JSON only: {"translations":[{"id":1,"text":"..."}]}'
        )
        parts = []
        if self.glossary:
            parts.append("Glossary (source = English):\n" + "\n".join(self.glossary))
        if self.history:
            parts.append("Previous lines, for context only (do not translate):\n" + "\n".join(self.history))
        parts.append("Translate these balloons:\n" + "\n".join(f"[{i + 1}] {t}" for i, t in enumerate(texts)))
        schema = {"type": "object", "required": ["translations"], "properties": {"translations": {
            "type": "array", "items": {"type": "object", "required": ["id", "text"],
                                       "properties": {"id": {"type": "integer"}, "text": {"type": "string"}}}}}}

        results = {}
        try:
            results = self._parse(self._chat(system, "\n\n".join(parts), schema))
        except (RuntimeError, urllib.error.URLError, OSError, ValueError) as exc:
            print(f"  ! batch translation failed ({exc}); falling back to line-by-line")

        out = []
        for i, source in enumerate(texts):
            text = results.get(i + 1)
            if text is None:                                      # model skipped this id -> ask for it alone
                try:
                    text = self._chat(
                        f"Translate this {lang} manga line into natural, short English. Output only the translation.",
                        source)
                except (RuntimeError, urllib.error.URLError, OSError):
                    text = ""
            text = re.sub(r"\s+", " ", text.strip().strip('"“”'))
            out.append(text)
            if text:
                self.history.append(f"{source} => {text}")
        return out

    @staticmethod
    def _parse(content):
        match = re.search(r"\{.*\}|\[.*\]", content, flags=re.S)
        data = json.loads(match.group(0) if match else content)
        if isinstance(data, dict) and "translations" in data:
            data = data["translations"]
        results = {}
        if isinstance(data, dict):
            for key, value in data.items():
                results[int(key)] = str(value)
        else:
            for item in data:
                results[int(item["id"])] = str(item["text"])
        return results


# ----------------------------------------------------------------------------------------
# 4. Cleaning (removing the original text)
# ----------------------------------------------------------------------------------------
def clean_bubble(img, gray, block):
    """Inside a bubble the right 'inpaint' is a flat fill with the bubble colour: no smearing."""
    sx, sy = block.shape_origin
    sh, sw = block.shape.shape
    interior = cv2.erode(block.shape, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))   # stay off the outline

    boxes = np.zeros((sh, sw), np.uint8)
    for l in block.lines:
        cv2.rectangle(boxes, (l.x1 - sx - 3, l.y1 - sy - 3), (l.x2 - sx + 3, l.y2 - sy + 3), 255, cv2.FILLED)
    near = cv2.dilate(boxes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))

    roi_gray = gray[sy:sy + sh, sx:sx + sw]
    ink = (roi_gray < 175) if block.polarity == "light" else (roi_gray > 95)
    erase = ((boxes > 0) | ((near > 0) & ink)) & (interior > 0)          # text box + leftover glyph bits next to it

    sample = (interior > 0) & ~ink & (near == 0)
    roi = img[sy:sy + sh, sx:sx + sw]
    if sample.any():
        fill = np.median(roi[sample], axis=0)
    else:
        fill = np.array([255, 255, 255] if block.polarity == "light" else [0, 0, 0])
    roi[erase] = fill.astype(np.uint8)


def _textured_surround(gray, x1, y1, x2, y2, margin):
    """
    True if the strip just OUTSIDE a text box is not one flat tone (screentone, hatching, busy art).
    On a flat background the lettering is the minority tone, so 'differs from the median' finds it.
    On halftone the dots cover about half the area, so the median means nothing and that rule would
    mask the white paper between the dots instead of the lettering.
    """
    height, width = gray.shape
    X1, Y1, X2, Y2 = max(0, x1 - margin), max(0, y1 - margin), min(width, x2 + margin), min(height, y2 + margin)
    ring = gray[Y1:Y2, X1:X2].astype(np.int16)
    keep = np.ones(ring.shape, bool)
    keep[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False                # drop the text box itself
    values = ring[keep]
    if values.size < 50:
        return False
    return float((np.abs(values - np.median(values)) > 45).mean()) > 0.25


def _stroke_mask(roi, thickness, box):
    """
    Lettering on a textured background: keep only the THICK solid strokes in the box.
    Opening with a disc wider than a screentone dot, a hatching line or an art outline (but narrower
    than a lettering stroke) erases all of those. Regions that run along the border of the search area for a
    long way (hair, a flat area, the paper), or that stick out of the OCR box (a bubble tail, an ear, a thick
    outline of the artwork), are art, not lettering, and are dropped. `box` is the OCR box in roi coordinates.
    The mask is then grown a little so the outline around the lettering is covered too.
    """
    k = max(5, int(0.05 * thickness))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    height, width = roi.shape
    perimeter = 2 * (height + width)
    out = np.zeros((height, width), np.uint8)
    slack = max(4, int(0.08 * thickness))
    bx1, by1, bx2, by2 = box
    for binary in (roi < 110, roi >= 175):                          # dark ink, light ink
        opened = cv2.morphologyEx(binary.astype(np.uint8) * 255, cv2.MORPH_OPEN, disc)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        for i in range(1, count):
            cx, cy, cw, ch = (int(v) for v in stats[i][:4])
            if cx < bx1 - slack or cy < by1 - slack or cx + cw > bx2 + slack or cy + ch > by2 + slack:
                continue                                            # sticks out of the text box: art
            comp = labels == i
            contact = int(comp[0, :].sum() + comp[-1, :].sum() + comp[:, 0].sum() + comp[:, -1].sum())
            if contact <= 0.15 * perimeter:
                out[comp] = 255
    r = max(3, int(0.06 * thickness))
    return cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))


def raw_text_mask(gray, blocks):
    """
    Mask of the lettering of raw (non-bubble) text. Lettering on art is usually outlined, so on a flat
    background we mask everything in the line box that differs strongly from the box's typical tone
    (fill AND outline). On a textured background (screentone) that rule breaks, so we mask only the thick
    strokes instead (see _stroke_mask).
    """
    height, width = gray.shape
    mask = np.zeros((height, width), np.uint8)
    for block in blocks:
        for l in block.lines:
            pad = max(4, int(0.25 * l.thickness))
            x1, y1, x2, y2 = max(0, l.x1 - pad), max(0, l.y1 - pad), min(width, l.x2 + pad), min(height, l.y2 + pad)
            roi = gray[y1:y2, x1:x2].astype(np.int16)
            deviates = (np.abs(roi - int(np.median(roi))) > 45).astype(np.uint8) * 255
            if _textured_surround(gray, x1, y1, x2, y2, max(12, int(0.6 * l.thickness))):
                strokes = _stroke_mask(gray[y1:y2, x1:x2], l.thickness, (l.x1 - x1, l.y1 - y1, l.x2 - x1, l.y2 - y1))
                if strokes.any():
                    mask[y1:y2, x1:x2] |= strokes
                    continue
            mask[y1:y2, x1:x2] |= deviates
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=2)


_lama_session = None


def lama_inpaint(img, mask, model_path):
    """
    Optional neural inpainting (LaMa, ONNX). NOTE: written against the Carve/LaMa-ONNX export
    (fixed 512x512, inputs 'image' + 'mask'). Falls back to OpenCV if anything looks wrong.
    """
    global _lama_session
    import onnxruntime as ort
    if _lama_session is None:
        _lama_session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    names = [i.name for i in _lama_session.get_inputs()]
    result = img.copy()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(mask, np.ones((25, 25), np.uint8)), connectivity=8)           # merge nearby specks
    height, width = mask.shape
    for k in range(1, count):
        x, y, w, h, _ = (int(v) for v in stats[k])
        m = 48
        x1, y1, x2, y2 = max(0, x - m), max(0, y - m), min(width, x + w + m), min(height, y + h + m)
        crop, crop_mask = result[y1:y2, x1:x2], mask[y1:y2, x1:x2]
        if not crop_mask.any():
            continue
        c_in = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (512, 512), interpolation=cv2.INTER_AREA)
        m_in = cv2.resize(crop_mask, (512, 512), interpolation=cv2.INTER_NEAREST)
        feed = {names[0]: (c_in.astype(np.float32) / 255.0).transpose(2, 0, 1)[None],
                names[1]: (m_in > 127).astype(np.float32)[None, None]}
        out = _lama_session.run(None, feed)[0][0].transpose(1, 2, 0)
        if out.max() <= 1.5:
            out = out * 255.0
        out = cv2.resize(np.clip(out, 0, 255).astype(np.uint8), (x2 - x1, y2 - y1), interpolation=cv2.INTER_CUBIC)
        out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        outside = crop_mask == 0
        if outside.any() and np.abs(out[outside].astype(int) - crop[outside].astype(int)).mean() > 25:
            raise ValueError("LaMa output does not match its input context (wrong model/format?)")
        keep = cv2.dilate(crop_mask, np.ones((3, 3), np.uint8)) > 0
        crop[keep] = out[keep]
    return result


def inpaint_raw(img, mask, model_dir):
    if not mask.any():
        return img
    lama = Path(model_dir) / LAMA_MODEL
    if lama.exists():
        try:
            return lama_inpaint(img, mask, lama)
        except Exception as exc:
            print(f"  ! LaMa failed ({exc}); using OpenCV inpainting instead")
    return cv2.inpaint(img, mask, 4, cv2.INPAINT_TELEA)


# ----------------------------------------------------------------------------------------
# 5. Typesetting
#
# How the fitting works (this replaced a version that could place text partly outside its
# bubble): for every candidate font size and every sensible line-break layout, each text line
# is checked as a rectangle against the free area of the bubble using an integral image.
# That tests ALL positions at once, and nothing can hang outside the bubble or the page because
# the search canvas is exactly the bubble's bounding box.  The largest size that fits wins;
# among positions the one nearest the bubble's centre (and the original text) is used.
# ----------------------------------------------------------------------------------------
_font_cache = {}
_missing_cache = {}
_GLYPH_FALLBACK = {"—": "-", "–": "-", "―": "-", "♪": "~", "♫": "~", "♥": "<3", "❤": "<3",
                   "★": "*", "☆": "*", "◆": "*", "※": "*", "・": ".", "→": "->", "←": "<-"}


def load_font(path, size):
    key = (str(path), int(size))
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(str(path), int(size))
    return _font_cache[key]


def _render_glyph(font, ch):
    canvas = Image.new("L", (64, 64), 0)
    ImageDraw.Draw(canvas).text((8, 8), ch, font=font, fill=255)
    return canvas.tobytes()


def _glyph_missing(font_path, ch):
    """True if the font has no glyph for `ch` (it would print the empty .notdef box)."""
    key = (str(font_path), ch)
    if key not in _missing_cache:
        font = load_font(font_path, 24)
        _missing_cache[key] = _render_glyph(font, ch) == _render_glyph(font, "\ue000")   # private-use = never mapped
    return _missing_cache[key]


def sanitize_text(text, font_path):
    """Make the translation printable: full-width -> ASCII punctuation, swap or drop glyphs the font lacks."""
    text = unicodedata.normalize("NFKC", text or "")
    out = []
    for ch in text:
        if ch.isspace() or not _glyph_missing(font_path, ch):
            out.append(ch)
        else:
            out.append(_GLYPH_FALLBACK.get(ch, ""))
    return re.sub(r"\s+", " ", "".join(out)).strip()


try:                                                   # optional: proper English hyphenation
    import pyphen
    _HYPHEN = pyphen.Pyphen(lang="en_US")
except Exception:                                      # pragma: no cover
    _HYPHEN = None


def hyphen_points(word):
    letters = re.sub(r"[^A-Za-z]", "", word)
    if len(letters) < 6 or letters != word.strip(".,!?;:\"'-"):    # only plain words, not "2:25" or "it's"
        return []
    if _HYPHEN is not None:
        return [p for p in _HYPHEN.positions(word) if 2 <= p <= len(word) - 2]
    return [i for i in range(2, len(word) - 1) if word[i - 1].lower() in "aeiouy" and word[i].lower() not in "aeiouy"]


def make_tokens(text, font, limit, hyphenate=False, allow_break=False):
    """
    Split the text into (piece, continues_previous_word) tokens. A word wider than `limit` is hyphenated
    (hyphenate=True) or cut by letters (allow_break=True, last resort). Returns None if a word cannot fit.
    """
    tokens = []
    for word in text.split():
        if font.getlength(word) <= limit:
            tokens.append((word, False))
            continue
        pieces, rest = [], word
        while font.getlength(rest) > limit:
            cut = None
            if hyphenate:
                for p in reversed(hyphen_points(rest)):
                    if font.getlength(rest[:p] + "-") <= limit:
                        cut = p
                        break
            if cut is not None:
                pieces.append(rest[:cut] + "-")
                rest = rest[cut:]
            elif allow_break:
                cut = 1
                while cut < len(rest) and font.getlength(rest[:cut + 1]) <= limit:
                    cut += 1
                pieces.append(rest[:cut])
                rest = rest[cut:]
            else:
                return None
        pieces.append(rest)
        tokens.extend((piece, i > 0) for i, piece in enumerate(pieces))
    return tokens


def _join(items):
    out = ""
    for piece, continues in items:
        out += piece if (continues or not out) else " " + piece
    return out


def _greedy_wrap(tokens, widths, space, limit):
    lines, current, current_w = [], [], 0.0
    for (piece, continues), w in zip(tokens, widths):
        gap = 0 if continues else space
        if current and current_w + gap + w > limit:
            lines.append(_join(current))
            current, current_w = [(piece, False)], w
        else:
            current_w = w if not current else current_w + gap + w
            current.append((piece, continues))
    if current:
        lines.append(_join(current))
    return lines


def wrap_variants(text, font, limit, hyphenate=False, allow_break=False):
    """
    Candidate line breaks for `text`: for every line count from the minimum upwards, the *balanced*
    wrap (narrowest width that still gives that many lines), so lines come out evenly long and
    follow the round shape of a bubble. Returns a list of line lists.
    """
    tokens = make_tokens(text, font, limit, hyphenate, allow_break)
    if not tokens:
        return []
    widths = [font.getlength(t) for t, _ in tokens]
    space = font.getlength(" ")
    base = _greedy_wrap(tokens, widths, space, limit)
    variants = {tuple(base): base}
    for n in range(len(base), min(len(tokens), len(base) + 5) + 1):
        lo, hi = max(widths), float(limit)
        while hi - lo > 1:
            mid = (lo + hi) / 2
            if len(_greedy_wrap(tokens, widths, space, mid)) <= n:
                hi = mid
            else:
                lo = mid
        lines = _greedy_wrap(tokens, widths, space, hi)
        variants.setdefault(tuple(lines), lines)
    return list(variants.values())


def _row_halfwidths(free, cx):
    """For every row: how many free pixels extend left AND right of column `cx` (the smaller of the two)."""
    height, width = free.shape
    cx = int(np.clip(cx, 0, width - 1))

    def run(part):
        blocked = ~part
        first = np.argmax(blocked, axis=1)
        first[~blocked.any(axis=1)] = part.shape[1]
        return first                                           # free pixels from cx outwards (cx included)

    return np.minimum(run(free[:, cx:]), run(free[:, :cx + 1][:, ::-1])) - 1


def shape_wraps(text, font, size, pad, half_widths, height, limit, hyphenate, allow_break):
    """
    Line breaks that follow the outline: line k may only be as wide as the bubble is at the height
    where that line will sit. Tried for several top positions; in an oval this gives the diamond-shaped
    paragraph that lets the text use a much larger font than a plain rectangle would.
    """
    tokens = make_tokens(text, font, limit, hyphenate, allow_break)
    if not tokens:
        return []
    widths = [font.getlength(t) for t, _ in tokens]
    space = font.getlength(" ")
    top, bottom = font.getbbox("Hgjpq?")[1], font.getbbox("Hgjpq?")[3]
    band = bottom - top + 2 * pad + 1
    pitch = int(round(size * 1.12))
    if height < band:
        return []
    step = max(2, size // 3)
    found = {}
    for hw in half_widths:
        hmin = np.lib.stride_tricks.sliding_window_view(hw, band).min(axis=1)      # narrowest point of a line band
        for y in range(0, height - band + 1, step):
            lines, i, k, ok = [], 0, 0, True
            while i < len(tokens):
                row = y + k * pitch
                if row >= len(hmin):
                    ok = False
                    break
                avail = 2 * int(hmin[row]) + 1 - 2 * pad
                if avail < widths[i]:
                    ok = False
                    break
                current, w = [tokens[i]], widths[i]
                i += 1
                while i < len(tokens) and w + (0 if tokens[i][1] else space) + widths[i] <= avail:
                    w += (0 if tokens[i][1] else space) + widths[i]
                    current.append(tokens[i])
                    i += 1
                lines.append(_join([(t, c and j > 0) for j, (t, c) in enumerate(current)]))
                k += 1
            if ok:
                found.setdefault(tuple(lines), lines)
    return list(found.values())


def _layout(lines, font, size, pad):
    """Centre-aligned block. Returns draw offsets, per-line ink rectangles and the block size,
    all relative to the top-left corner of the block's ink bounding box."""
    pitch = int(round(size * 1.12))
    advances = [font.getlength(l) for l in lines]
    widest = max(advances)
    items = []
    for k, (line, adv) in enumerate(zip(lines, advances)):
        dx, dy = int(round((widest - adv) / 2)), k * pitch
        l, t, r, b = font.getbbox(line)
        items.append((line, dx, dy, (dx + l - pad, dy + t - pad, dx + r + pad + 1, dy + b + pad + 1)))
    min_x, min_y = min(i[3][0] for i in items), min(i[3][1] for i in items)
    max_x, max_y = max(i[3][2] for i in items), max(i[3][3] for i in items)
    draws = [(line, dx - min_x, dy - min_y) for line, dx, dy, _ in items]
    rects = [(r[0] - min_x, r[1] - min_y, r[2] - min_x, r[3] - min_y) for *_, r in items]
    return draws, rects, max_x - min_x, max_y - min_y


@dataclass
class Placement:
    font: object
    size: int
    lines: list            # [(text, x, y)] draw positions inside the canvas the text was fitted to
    rect: tuple            # ink bounding box inside that canvas
    ok: bool               # False = did not fit even at the minimum size
    stroke: int = 0


def fit_text(text, allowed, font_path, max_font, anchor=None, pad=0, stroke=0, min_font=None, allow_break=False):
    """
    Largest font (<= max_font) at which `text` fits completely inside `allowed` (uint8 mask).
    Hyphenating long words is only used when it makes the font at least 2 px larger; cutting a word
    by letters (allow_break) is the very last resort.
    Returns a Placement, or None if `allowed` is empty.
    """
    min_font = MIN_FONT if min_font is None else min_font
    height, width = allowed.shape
    free = (allowed > 0).astype(np.uint8)
    if not free.any() or not text.strip():
        return None
    integral = cv2.integral(free)                                    # (H+1, W+1) summed-area table
    dist = cv2.distanceTransform(free, cv2.DIST_L2, 5)               # clearance from the outline
    if anchor is None:
        ys, xs = np.nonzero(free)
        anchor = (float(xs.mean()), float(ys.mean()))
    ax, ay = anchor
    max_font = int(max(max_font, min_font))
    free_xs = np.nonzero(free.any(axis=0))[0]
    span = int(free_xs[-1] - free_xs[0] + 1)                         # real width of the free area (canvas may be wider)
    pole_y, pole_x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    columns = sorted({int(round(ax)), int(pole_x), int(round(float(np.nonzero(free)[1].mean())))})
    half_widths = [_row_halfwidths(free.astype(bool), c) for c in columns]

    def search(hyphenate, hi, lo):
        for size in range(int(hi), int(lo) - 1, -1):
            font = load_font(font_path, size)
            last = allow_break and size == min_font
            variants = wrap_variants(text, font, span - 2 * pad, hyphenate, allow_break=last)
            seen = {tuple(v) for v in variants}
            variants += [v for v in shape_wraps(text, font, size, pad, half_widths, height, span - 2 * pad,
                                                hyphenate, last) if tuple(v) not in seen]
            best = None
            for lines in variants:
                draws, rects, bw, bh = _layout(lines, font, size, pad)
                if bw > width or bh > height:
                    continue
                ny, nx = height - bh + 1, width - bw + 1
                feasible = np.ones((ny, nx), bool)
                for x0, y0, x1, y1 in rects:
                    area = (x1 - x0) * (y1 - y0)
                    inside = (integral[y1:y1 + ny, x1:x1 + nx] - integral[y0:y0 + ny, x1:x1 + nx]
                              - integral[y1:y1 + ny, x0:x0 + nx] + integral[y0:y0 + ny, x0:x0 + nx])
                    feasible &= inside == area
                    if not feasible.any():
                        break
                if not feasible.any():
                    continue
                cx = np.arange(nx) + bw / 2.0
                cy = np.arange(ny) + bh / 2.0
                clearance = dist[np.minimum(cy.astype(int), height - 1)[:, None],
                                 np.minimum(cx.astype(int), width - 1)[None, :]]
                score = clearance - 0.25 * np.hypot(cx[None, :] - ax, cy[:, None] - ay)
                score[~feasible] = -np.inf
                y, x = np.unravel_index(int(np.argmax(score)), score.shape)
                if best is None or score[y, x] > best[0]:
                    best = (float(score[y, x]), int(x), int(y), draws, bw, bh)
            if best is not None:
                _, x, y, draws, bw, bh = best
                return Placement(font, size, [(t, x + dx, y + dy) for t, dx, dy in draws],
                                 (x, y, x + bw, y + bh), True, stroke)
        return None

    plain = search(False, max_font, min_font)
    start = (plain.size + 2) if plain else min_font
    if start <= max_font:
        probe = load_font(font_path, start)
        if any(probe.getlength(w) > 0.85 * (span - 2 * pad) for w in text.split()):    # hyphenation could matter
            hyphenated = search(True, max_font, start)
            if hyphenated is not None:
                return hyphenated
    if plain is not None:
        return plain
    if allow_break:
        forced = search(False, min_font, min_font)
        if forced is not None:
            return forced

    # nothing fits: smallest size, centred on the anchor, flagged so the caller can try something else
    font = load_font(font_path, min_font)
    variants = wrap_variants(text, font, max(span - 2 * pad, 1), False, allow_break=True)
    lines = min(variants, key=lambda v: (len(v), max(font.getlength(l) for l in v)))
    draws, rects, bw, bh = _layout(lines, font, min_font, pad)
    x = int(np.clip(ax - bw / 2, 0, max(0, width - bw)))
    y = int(np.clip(ay - bh / 2, 0, max(0, height - bh)))
    return Placement(font, min_font, [(t, x + dx, y + dy) for t, dx, dy in draws], (x, y, x + bw, y + bh), False, stroke)


def fit_near_text(text, base, near_dist, thickness, font_path, max_font, anchor, pad=0, stroke=0, allow_break=False):
    """
    Fit `text` into `base`, preferring the part of it close to where the original text was (so a
    balloon does not jump into a far corner of an irregular bubble). The neighbourhood grows until
    the text fits at a comfortable size.
    """
    target = max(MIN_FONT, int(0.8 * max_font))
    best = None
    for k in (1.0, 2.0, 3.5, None):
        region = base if k is None else cv2.bitwise_and(base, (near_dist <= k * thickness).astype(np.uint8) * 255)
        if not region.any():
            continue
        placed = fit_text(text, region, font_path, max_font, anchor, pad, stroke, allow_break=allow_break)
        if placed is None:
            continue
        if placed.ok and placed.size >= target:
            return placed
        if best is None or (placed.ok, placed.size) > (best.ok, best.size):
            best = placed
    return best


def split_territories(group):
    """Share one bubble outline between its balloons: every pixel goes to the nearest balloon's text."""
    sx, sy = group[0].shape_origin
    sh, sw = group[0].shape.shape
    ys, xs = np.mgrid[0:sh, 0:sw]
    dists = []
    for block in group:
        x1, y1, x2, y2 = block.bbox
        dx = np.maximum(np.maximum(x1 - sx - xs, xs - (x2 - sx)), 0)
        dy = np.maximum(np.maximum(y1 - sy - ys, ys - (y2 - sy)), 0)
        dists.append(np.hypot(dx, dy))
    owner = np.argmin(np.stack(dists), axis=0)
    return [((owner == k) * 255).astype(np.uint8) for k in range(len(group))]


def _text_distance(blocks, sx, sy, shape_hw):
    """Distance (px) from every pixel of the bubble canvas to the nearest original text line."""
    seeds = np.zeros(shape_hw, np.uint8)
    for b in blocks:
        for l in b.lines:
            cv2.rectangle(seeds, (l.x1 - sx, l.y1 - sy), (l.x2 - sx - 1, l.y2 - sy - 1), 255, cv2.FILLED)
    return cv2.distanceTransform((seeds == 0).astype(np.uint8), cv2.DIST_L2, 5)


def _anchor(blocks, sx, sy):
    x1 = min(b.bbox[0] for b in blocks)
    y1 = min(b.bbox[1] for b in blocks)
    x2 = max(b.bbox[2] for b in blocks)
    y2 = max(b.bbox[3] for b in blocks)
    return ((x1 + x2) / 2 - sx, (y1 + y2) / 2 - sy)


def plan_bubble_group(group, font_path, cap=None):
    """
    `group` = all balloons that live in the same bubble outline, in reading order.
    Returns [(Placement, origin)] ready to draw. Two options: (a) each balloon gets its own part of
    the outline, (b) all text is merged into one paragraph. (a) keeps the page faithful, so it wins
    unless it does not fit or is much smaller.
    """
    first = group[0]
    sx, sy = first.shape_origin
    shape_hw = first.shape.shape
    thick = float(np.median([b.thickness for b in group]))
    margin = max(5, int(0.25 * thick))                                   # breathing room inside the outline
    strict = cv2.erode(first.shape, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1)))
    half = max(3, margin // 2)
    medium = cv2.erode(first.shape, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * half + 1, 2 * half + 1)))
    loose = cv2.erode(first.shape, np.ones((3, 3), np.uint8))
    candidates = [m for m in (strict, medium, loose) if m.any()] or [first.shape]   # less and less margin if text is long

    def max_font_for(blocks):
        size = int(np.clip(round(float(np.median([b.thickness for b in blocks])) * 0.9), 15, 34))
        return min(size, cap) if cap else size

    def fit_blocks(text, blocks, mask_filter=None):
        near = _text_distance(blocks, sx, sy, shape_hw)
        anchor = _anchor(blocks, sx, sy)
        thickness = float(np.median([b.thickness for b in blocks]))
        top = max_font_for(blocks)
        comfortable = max(MIN_FONT, int(0.8 * top))
        result = None
        for allow_break in (False, True):                                  # cutting words by letters = last resort
            for base in candidates:
                if mask_filter is not None:
                    narrowed = cv2.bitwise_and(base, mask_filter)
                    base = narrowed if narrowed.any() else mask_filter
                placed = fit_near_text(text, base, near, thickness, font_path, top, anchor, allow_break=allow_break)
                if placed is None:
                    continue
                # a smaller margin is only worth it if it gives a clearly bigger font
                if result is None or (placed.ok and (not result.ok or placed.size >= result.size + 2)):
                    result = placed
                if result.ok and result.size >= comfortable:
                    return result
            if result is not None and result.ok:
                return result
        return result

    merged_text = " ".join(b.translation for b in group)
    merged = fit_blocks(merged_text, group)
    plans = [(merged, (sx, sy))]
    if len(group) > 1:
        separate = []
        for block, territory in zip(group, split_territories(group)):
            separate.append((fit_blocks(block.translation, [block], territory), (sx, sy)))
        sizes = [p.size for p, _ in separate]
        ok_a = all(p.ok for p, _ in separate)
        if ok_a:
            use_separate = merged.size <= 1.25 * min(sizes) or not merged.ok
        elif merged.ok:
            use_separate = False
        else:
            use_separate = min(sizes) >= merged.size
        if use_separate:
            plans = separate
    return plans


def draw_plans(draw, plans, color):
    for placed, (ox, oy) in plans:
        if not placed.ok:
            print(f"  ! text may overflow its bubble: {placed.lines[0][0][:40]!r}")
        for text, x, y in placed.lines:
            draw.text((ox + x, oy + y), text, fill=color, font=placed.font)


def typeset_raw(draw, block, cleaned_gray, font_path, blocked=None):
    """
    Text on artwork: free area around the original text, drawn with an outline.
    `blocked` (full-page mask) marks places that must stay untouched: other balloons, bubbles, other raw text.
    """
    height, width = cleaned_gray.shape
    x1, y1, x2, y2 = block.bbox
    bw, bh = x2 - x1, y2 - y1
    pad_x, pad_y = max(int(1.5 * bw), int(0.9 * bh), 60), max(int(0.4 * bh), 24)
    rx1, ry1, rx2, ry2 = max(0, x1 - pad_x), max(0, y1 - pad_y), min(width, x2 + pad_x), min(height, y2 + pad_y)
    allowed = np.full((ry2 - ry1, rx2 - rx1), 255, np.uint8)
    if blocked is not None:
        allowed[blocked[ry1:ry2, rx1:rx2] > 0] = 0
        allowed[max(0, y1 - ry1):y2 - ry1, max(0, x1 - rx1):x2 - rx1] = 255        # the original text's own spot is always free
    max_font = int(np.clip(block.thickness, 16, 72))                      # SFX is often big
    anchor = ((x1 + x2) / 2 - rx1, (y1 + y2) / 2 - ry1)
    stroke = min(3, max(1, max_font // 10))
    placed = fit_text(block.translation, allowed, font_path, max_font, anchor, pad=stroke + 1, stroke=stroke, allow_break=True)
    light_background = float(np.median(cleaned_gray[ry1:ry2, rx1:rx2])) >= 128
    fill, edge = ((0, 0, 0), (255, 255, 255)) if light_background else ((255, 255, 255), (0, 0, 0))
    for text, x, y in placed.lines:
        draw.text((rx1 + x, ry1 + y), text, font=placed.font, fill=fill, stroke_width=placed.stroke, stroke_fill=edge)


# ----------------------------------------------------------------------------------------
# Page / strip pipeline
# ----------------------------------------------------------------------------------------
def plan_slices(gray):
    """Webtoon strips: cut at the most uniform rows (gutters between panels), never through art."""
    height, width = gray.shape
    if height <= max(2.2 * width, 1800):
        return [(0, height)]
    target = int(min(1500, max(900, 1.6 * width)))
    row_std = np.convolve(gray.std(axis=1), np.ones(9) / 9, mode="same")
    cuts, pos = [0], 0
    while height - pos > target * 1.35:
        lo, hi = pos + int(target * 0.65), min(height - 100, pos + int(target * 1.3))
        pos = lo + int(np.argmin(row_std[lo:hi]))
        cuts.append(pos)
    cuts.append(height)
    return list(zip(cuts[:-1], cuts[1:]))


def panel_lines(gray):
    """
    Long, thin dark lines = panel borders. Raw (sound effect / narration) lettering must not be placed across
    them, or the English spills out of its panel. Big black areas (hair, shadows) are not borders, so they are
    removed: a border is a line too thin to contain a 15 px square.
    """
    dark = (gray < 90).astype(np.uint8) * 255
    length = max(60, int(0.12 * min(gray.shape)))
    long_h = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)))
    long_v = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, length)))
    solid = cv2.dilate(cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)), np.ones((5, 5), np.uint8))
    lines = cv2.bitwise_or(long_h, long_v)
    lines[solid > 0] = 0
    return cv2.dilate(lines, np.ones((5, 5), np.uint8))


def blocked_for(block, blocks, height, width):
    """Pixels raw text must not cover: bubbles, and the text of every other block."""
    mask = np.zeros((height, width), np.uint8)
    for other in blocks:
        if other is block:
            continue
        if other.shape is not None:
            sx, sy = other.shape_origin
            sh, sw = other.shape.shape
            region = mask[sy:sy + sh, sx:sx + sw]
            region |= other.shape[:region.shape[0], :region.shape[1]]
        for l in other.lines:
            cv2.rectangle(mask, (l.x1 - 4, l.y1 - 4), (l.x2 + 4, l.y2 + 4), 255, cv2.FILLED)
    return mask


def process_slice(img, ctx, debug=False):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    lines = detect_text(ctx.ocr, img, ctx.src)
    for line in lines:
        line.polarity = "light" if float(np.median(gray[line.y1:line.y2, line.x1:line.x2])) >= 128 else "dark"
    blocks = build_blocks(gray, lines)
    if ctx.raw == "skip":
        blocks = [b for b in blocks if b.kind == "bubble"]
    blocks = reading_order(blocks, width, height, ctx.rtl)
    debug_img = img.copy() if debug else None
    if not blocks:
        return img, debug_img

    translations = ctx.translator.translate([b.text for b in blocks])
    for i, (block, text) in enumerate(zip(blocks, translations), 1):
        block.translation = sanitize_text(text, ctx.font_path)
        print(f"  [{i:>2}] {block.kind:<6} {block.text}  -->  {block.translation or '(skipped)'}")
    blocks = [b for b in blocks if b.translation]

    if debug_img is not None:
        for i, b in enumerate(blocks, 1):
            colour = (0, 200, 0) if b.kind == "bubble" else (0, 140, 255)
            if b.shape is not None:
                contours, _ = cv2.findContours(b.shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(debug_img, contours, -1, colour, 2, offset=b.shape_origin)
            for l in b.lines:
                cv2.rectangle(debug_img, (l.x1, l.y1), (l.x2, l.y2), (255, 0, 0), 1)
            cv2.putText(debug_img, str(i), (b.bbox[0], max(12, b.bbox[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cleaned = img.copy()
    raw_blocks = [b for b in blocks if b.kind == "raw"]
    for block in blocks:
        if block.kind == "bubble":
            clean_bubble(cleaned, gray, block)
    if raw_blocks:
        cleaned = inpaint_raw(cleaned, raw_text_mask(gray, raw_blocks), ctx.model_dir)

    pil = Image.fromarray(cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    cleaned_gray = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)
    bubble_groups = {}
    for block in blocks:
        if block.kind == "bubble":
            bubble_groups.setdefault(id(block.shape), []).append(block)
    frame = panel_lines(gray) if raw_blocks else None
    for block in blocks:
        if block.kind == "raw":
            blocked = blocked_for(block, blocks, height, width)
            if frame is not None:
                blocked = cv2.bitwise_or(blocked, frame)
            typeset_raw(draw, block, cleaned_gray, ctx.font_path, blocked)

    # Plan every bubble first, then keep the page consistent: a short balloon may not be typeset
    # in a much bigger font than the typical balloon on the page.
    groups = list(bubble_groups.values())
    planned = [plan_bubble_group(g, ctx.font_path) for g in groups]
    sizes = [p.size for plans in planned for p, _ in plans if p.ok]
    if len(sizes) >= 3:
        cap = max(MIN_FONT, int(round(1.25 * float(np.median(sizes)))))
        for i, plans in enumerate(planned):
            if any(p.size > cap for p, _ in plans):
                planned[i] = plan_bubble_group(groups[i], ctx.font_path, cap)
    for group, plans in zip(groups, planned):
        draw_plans(draw, plans, (0, 0, 0) if group[0].polarity == "light" else (255, 255, 255))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR), debug_img


@dataclass
class Context:
    ocr: object
    translator: OllamaTranslator
    font_path: str
    src: str = "zh"
    raw: str = "translate"
    rtl: bool = True
    model_dir: str = "."


def translate_image(path_in, path_out, ctx, debug=False):
    img = read_image(path_in)
    if img is None:
        print(f"Error: could not load {path_in}")
        return
    print(f"\n{path_in}  ({img.shape[1]}x{img.shape[0]})")
    started = time.time()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    slices = plan_slices(gray)
    if len(slices) > 1:
        print(f"  long strip: processing {len(slices)} slices")
    outputs, debugs = [], []
    for top, bottom in slices:
        out, dbg = process_slice(img[top:bottom], ctx, debug)
        outputs.append(out)
        debugs.append(dbg)
    result = outputs[0] if len(outputs) == 1 else np.vstack(outputs)
    write_image(path_out, result)
    if debug:
        dbg_path = Path(path_out).with_name(Path(path_out).stem + "_debug.png")
        write_image(dbg_path, debugs[0] if len(debugs) == 1 else np.vstack(debugs))
    print(f"Saved {path_out}  ({time.time() - started:.1f}s)")
    del img, outputs, debugs
    gc.collect()


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def natural_key(path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def main():
    for stream in (sys.stdout, sys.stderr):                 # Windows consoles default to a code page that can't print Chinese
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Local manga / manhua / manhwa translator (to English)")
    p.add_argument("input", nargs="?", default="test_page.jpg", help="image file or folder of images")
    p.add_argument("-o", "--output", help="output file (single image) or folder (batch)")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model (default {DEFAULT_MODEL})")
    p.add_argument("--host", default=OLLAMA_URL)
    p.add_argument("--src", default="zh", choices=["zh", "ja", "ko"], help="source language")
    p.add_argument("--font", default=str(here / "animeace2_reg.ttf"))
    p.add_argument("--raw", default="translate", choices=["translate", "skip"],
                   help="translate text that is not inside a bubble (SFX, narration) or leave it alone")
    p.add_argument("--ltr", action="store_true", help="left-to-right reading order (most manhua/manhwa)")
    p.add_argument("--ocr-size", default="small", choices=["small", "medium"])
    p.add_argument("--glossary", help="text file with lines like  贵水 = Kisui")
    p.add_argument("--debug", action="store_true", help="also save an image showing what was detected")
    args = p.parse_args()

    translator = OllamaTranslator(args.model, args.host, args.src, args.glossary)
    translator.check()
    ctx = Context(load_ocr(args.src, args.ocr_size), translator, args.font, args.src, args.raw,
                  rtl=not args.ltr, model_dir=str(here))

    source = Path(args.input)
    if source.is_dir():
        out_dir = Path(args.output) if args.output else source / "translated"
        out_dir.mkdir(parents=True, exist_ok=True)
        for image_path in sorted((f for f in source.iterdir() if f.suffix.lower() in IMAGE_EXTS), key=natural_key):
            translate_image(image_path, out_dir / (image_path.stem + ".png"), ctx, args.debug)
    else:
        out = Path(args.output) if args.output else source.with_name(source.stem + "_translated" + source.suffix)
        translate_image(source, out, ctx, args.debug)


if __name__ == "__main__":
    main()
