"""Vision-LLM image understanding: image -> structured room/furniture description.

One call per image returns a controlled vocabulary (categories, colours,
materials, styles, relations) so Neo4j can filter exactly instead of relying on
embedding similarity to guess "green" or "sofa".
"""

import asyncio
import base64
import json
import os
import re

import httpx

from .flags import gemini_enabled

CATEGORIES = [
    "sofa", "armchair", "chair", "dining chair", "bed", "coffee table", "side table",
    "dining table", "desk", "tv unit", "cabinet", "shelf", "ottoman", "stool", "bench",
    "lamp", "rug", "curtain", "mirror", "wardrobe", "nightstand", "dresser",
    "console table", "other",
]
COLOURS = [
    "white", "cream", "beige", "tan", "brown", "grey", "charcoal", "black", "red", "orange",
    "yellow", "green", "blue", "navy", "teal", "purple", "pink", "gold", "silver", "multicolor",
]
MATERIALS = ["fabric", "velvet", "boucle", "leather", "wood", "metal", "glass", "marble", "stone", "rattan", "plastic", "other"]
STYLES = ["modern", "minimalist", "japandi", "scandinavian", "mid-century", "contemporary", "luxury",
          "italian", "classic", "industrial", "bohemian", "traditional", "rustic"]
ROOMS = ["living room", "bedroom", "dining room", "office", "kitchen", "bathroom", "hallway",
         "showroom", "outdoor", "product only", "other"]
RELATIONS = ["NEXT_TO", "IN_FRONT_OF", "FACES", "ON_TOP_OF", "UNDER", "BEHIND", "ABOVE"]
# Reverse of each spatial relation, stored as an inferred edge so either piece can be the query start.
INVERSE_RELATIONS = {"NEXT_TO": "NEXT_TO", "IN_FRONT_OF": "BEHIND", "BEHIND": "IN_FRONT_OF",
                     "ON_TOP_OF": "UNDER", "UNDER": "ON_TOP_OF"}

PROMPT = f"""You analyse furniture catalogue photos. Describe the image and list every clearly visible furniture/decor item.
Return ONLY JSON with this shape:
{{
 "caption": "one or two sentence description of the image",
 "room_type": one of {ROOMS},
 "room_styles": [subset of {STYLES}],
 "room_colours": [up to 3 dominant colours from {COLOURS}],
 "items": [
  {{
   "category": one of {CATEGORIES},
   "colours": [1-2 colours from {COLOURS}, main colour first; judge the real upholstery/finish colour, not lighting],
   "material": one of {MATERIALS} or null,
   "styles": [subset of {STYLES}],
   "shape": short phrase like "curved", "L-shaped", "rectangular", or null,
   "seating": e.g. "3-seater" or null,
   "position": short phrase like "centre foreground", "left background",
   "description": one short sentence
  }}
 ],
 "relations": [{{"from": item_index, "type": one of {RELATIONS}, "to": item_index}}]
}}
Rules: item indexes are 0-based positions in "items". Use only the allowed vocabulary words.
Relations: list a relation for every pair of items that touches, sits close, or overlaps (a sofa NEXT_TO an armchair, a coffee table IN_FRONT_OF a sofa, a lamp ON_TOP_OF a side table, a rug UNDER a coffee table, chairs FACES a table). Only include relations you can actually see.
If the image is a floor plan, logo or text-only page, return items as [] and describe it in the caption."""


class VisionError(RuntimeError):
    pass


def _clean(value, allowed: list[str], default=None):
    if isinstance(value, str):
        value = value.strip().lower()
        return value if value in allowed else default
    return default


def normalise(raw: dict) -> dict:
    """Coerce model output into the controlled vocabulary."""
    items = []
    index_map: dict[int, int] = {}  # raw item position -> position after dropping malformed entries
    for raw_index, entry in enumerate((raw.get("items") or [])[:25]):
        if not isinstance(entry, dict):
            continue
        index_map[raw_index] = len(items)
        category = _clean(entry.get("category"), CATEGORIES, "other")
        items.append({
            "category": category,
            "colours": [c for c in (_clean(x, COLOURS) for x in (entry.get("colours") or [])[:2]) if c],
            "material": _clean(entry.get("material"), MATERIALS),
            "styles": [s for s in (_clean(x, STYLES) for x in (entry.get("styles") or [])[:3]) if s],
            "shape": (str(entry["shape"])[:40] if entry.get("shape") else None),
            "seating": (str(entry["seating"])[:20] if entry.get("seating") else None),
            "position": (str(entry["position"])[:60] if entry.get("position") else None),
            "description": str(entry.get("description") or "")[:240],
        })
    relations, seen = [], set()
    for rel in raw.get("relations") or []:
        try:
            a, b, kind = int(rel["from"]), int(rel["to"]), str(rel["type"]).upper()
        except (KeyError, TypeError, ValueError):
            continue
        a, b = index_map.get(a), index_map.get(b)
        if kind in RELATIONS and a is not None and b is not None and a != b and (a, kind, b) not in seen:
            seen.add((a, kind, b))
            relations.append({"from": a, "type": kind, "to": b})
    return {
        "caption": str(raw.get("caption") or "")[:500],
        "room_type": _clean(raw.get("room_type"), ROOMS, "other"),
        "room_styles": [s for s in (_clean(x, STYLES) for x in (raw.get("room_styles") or [])[:3]) if s],
        "room_colours": [c for c in (_clean(x, COLOURS) for x in (raw.get("room_colours") or [])[:3]) if c],
        "items": items,
        "relations": relations,
    }


async def _describe_gemini(data: bytes, mime: str = "image/jpeg", retries: int = 6) -> dict:
    key = os.getenv("GEMINI_API_KEY", "")
    if not key:
        raise VisionError("GEMINI_API_KEY is missing; image understanding needs a vision model")
    model = os.getenv("GEMINI_VISION_MODEL", os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "contents": [{"role": "user", "parts": [
            {"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode()}},
            {"text": PROMPT},
        ]}],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json",
                             "thinkingConfig": {"thinkingBudget": 0}},
    }
    last = None
    async with httpx.AsyncClient(timeout=60) as client:
        for attempt in range(retries):
            try:
                response = await client.post(url, headers={"x-goog-api-key": key}, json=body)
                if response.status_code in {429, 500, 503}:
                    raise httpx.HTTPStatusError("retryable", request=response.request, response=response)
                response.raise_for_status()
                text = "".join(p.get("text", "") for p in response.json()["candidates"][0]["content"]["parts"])
                text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
                return normalise(json.loads(text))
            except (httpx.HTTPError, KeyError, IndexError, json.JSONDecodeError) as exc:
                last = exc
                await asyncio.sleep(min(2 ** attempt, 20))
    raise VisionError(f"Vision model failed after {retries} attempts: {last}")


def _schema() -> dict:
    """JSON schema with enums so a small local model can only answer in our vocabulary."""
    def enum_list(values, max_items):
        return {"type": "array", "maxItems": max_items, "items": {"type": "string", "enum": values}}
    item = {
        "type": "object",
        "properties": {
            "category": {"type": "string", "enum": CATEGORIES},
            "colours": enum_list(COLOURS, 2),
            "material": {"type": ["string", "null"], "enum": [*MATERIALS, None]},
            "styles": enum_list(STYLES, 3),
            "shape": {"type": ["string", "null"]},
            "seating": {"type": ["string", "null"]},
            "position": {"type": ["string", "null"]},
            "description": {"type": "string"},
        },
        "required": ["category", "colours", "material", "styles", "description"],
    }
    relation = {"type": "object", "properties": {
        "from": {"type": "integer"}, "type": {"type": "string", "enum": RELATIONS}, "to": {"type": "integer"}},
        "required": ["from", "type", "to"]}
    return {"type": "object", "properties": {
        "caption": {"type": "string"}, "room_type": {"type": "string", "enum": ROOMS},
        "room_styles": enum_list(STYLES, 3), "room_colours": enum_list(COLOURS, 3),
        "items": {"type": "array", "maxItems": 12, "items": item},
        "relations": {"type": "array", "maxItems": 20, "items": relation}},
        "required": ["caption", "room_type", "room_styles", "room_colours", "items", "relations"]}


async def _describe_ollama(data: bytes, retries: int = 3) -> dict:
    url = os.getenv("OLLAMA_URL", "http://ollama:11434").rstrip("/")
    model = os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:3b")
    # Small GPUs: fewer image tokens + a small context keep the whole model in
    # VRAM (a CPU/GPU split is ~10x slower). Raise both on bigger cards.
    max_edge = int(os.getenv("OLLAMA_VISION_MAX_EDGE", "448"))
    from PIL import Image
    import io
    image = Image.open(io.BytesIO(data)).convert("RGB")
    image.thumbnail((max_edge, max_edge))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88)
    body = {
        "model": model, "stream": False, "format": _schema(), "keep_alive": "30m",
        "options": {"temperature": 0, "num_ctx": int(os.getenv("OLLAMA_VISION_CTX", "2560")),
                    "num_predict": 900},
        "messages": [{"role": "user", "content": PROMPT, "images": [base64.b64encode(buffer.getvalue()).decode()]}],
    }
    last = None
    async with httpx.AsyncClient(timeout=300) as client:
        for attempt in range(retries):
            try:
                response = await client.post(f"{url}/api/chat", json=body)
                response.raise_for_status()
                return normalise(json.loads(response.json()["message"]["content"]))
            except (httpx.HTTPError, KeyError, json.JSONDecodeError) as exc:
                last = exc
                await asyncio.sleep(2 * (attempt + 1))
    raise VisionError(f"Ollama vision model failed after {retries} attempts: {last!r}")


async def describe_image(data: bytes, mime: str = "image/jpeg") -> dict:
    """Describe an image with the configured vision backend (VISION_PROVIDER=ollama|gemini)."""
    provider = os.getenv("VISION_PROVIDER", "gemini").lower()
    if provider == "gemini":
        if not gemini_enabled():
            raise VisionError("Gemini is disabled (set GEMINI_ENABLED=true to enable image understanding)")
        return await _describe_gemini(data, mime)
    return await _describe_ollama(data)
