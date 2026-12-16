"""SigLIP retrieval, Neo4j product constraints and optional Onton text search."""

import io
import os
import re
from dataclasses import dataclass, field

from PIL import Image

from .catalog import PRODUCTS, Product
from . import query_attrs
from .graph import GraphStore
from .vector_store import VectorStore


@dataclass
class ParsedQuery:
    raw: str
    category: str | None
    max_price: int | None
    colors: list[str]
    styles: list[str]
    limit: int
    top_n: int | None = None  # explicit "top N" in the query caps total results
    # Requirements in the vision vocabulary (see app/query_attrs.py)
    categories: list[str] = field(default_factory=list)
    colour_reqs: list[str] = field(default_factory=list)
    style_reqs: list[str] = field(default_factory=list)
    material_reqs: list[str] = field(default_factory=list)
    room_type: str | None = None


def parse_query(query: str, requested_limit: int = 10) -> ParsedQuery:
    q = query.lower()
    category = next((name for pattern, name in ((r"\bsofas?\b", "sofa"), (r"\bchairs?\b", "chair"), (r"\bbeds?\b", "bed"), (r"\bcoffee tables?\b", "coffee table")) if re.search(pattern, q)), None)
    limit_match = re.search(r"\btop\s+(\d+)", q)
    top_n = max(1, int(limit_match.group(1))) if limit_match else None
    price_match = re.search(r"(?:under|below|less than|budget(?: of)?)\s*₹?\s*([\d,.]+)\s*([kK]?)", q)
    max_price = int(float(price_match.group(1).replace(",", "")) * (1000 if price_match.group(2) else 1)) if price_match else None
    colors = [c for c in ("beige", "cream", "ivory", "white", "black", "blue", "green", "olive", "grey", "gray", "charcoal", "rust", "brown", "sand") if c in q]
    styles = [s for s in ("modern", "japandi", "minimalist", "scandinavian", "mid-century", "contemporary", "bohemian", "traditional") if s in q]
    attrs = query_attrs.extract(query)
    return ParsedQuery(query, category, max_price, colors, styles, max(1, min(requested_limit, 100)), top_n,
                       attrs["categories"], attrs["colours"], attrs["styles"], attrs["materials"], attrs["room_type"])


def _requirements(p: Product, q: ParsedQuery) -> tuple[list[str], int]:
    matched = []
    total = 0
    if q.category:
        total += 1
        if p.category == q.category:
            matched.append(f"category: {q.category}")
    for color in q.colors:
        total += 1
        if color in p.color.lower():
            matched.append(f"color: {color}")
    for style in q.styles:
        total += 1
        style_aliases = {"modern": ("modern", "contemporary", "minimalist", "japandi", "scandinavian", "mid-century")}
        if any(alias in p.style.lower() for alias in style_aliases.get(style, (style,))):
            matched.append(f"style: {style}")
    if q.max_price is not None:
        total += 1
        if p.price_inr <= q.max_price:
            matched.append(f"price under ₹{q.max_price:,}")
    return matched, total


def _lexical_score(p: Product, q: ParsedQuery) -> tuple[float, list[str]]:
    matched, total = _requirements(p, q)
    haystack = f"{p.name} {p.category} {p.description} {p.style} {p.color} {p.material}".lower()
    terms = [w for w in re.findall(r"[a-z]+", q.raw.lower()) if len(w) > 2 and w not in {"under", "below", "best", "show", "find", "with", "from", "like", "top"}]
    semantic = sum(1 for t in terms if t in haystack) / max(1, len(terms))
    coverage = len(matched) / max(1, total)
    score = 0.62 * coverage + 0.38 * semantic
    if not p.in_stock:
        score *= 0.8
    return score, matched


import threading


class SiglipEncoder:
    """Lazy-load a shared-space text/image encoder only when requested."""

    def __init__(self):
        self._model = None
        self._processor = None
        self._lock = threading.Lock()

    def _load(self):
        # transformers' lazy imports are not safe to trigger from several
        # threads at once; load once under a lock (and eagerly at startup).
        with self._lock:
            if self._model is None:
                from transformers import AutoModel, AutoProcessor
                name = os.getenv("SIGLIP_MODEL", "google/siglip2-base-patch16-224")
                self._processor = AutoProcessor.from_pretrained(name)
                model = AutoModel.from_pretrained(name)
                model.eval()
                self._model = model

    @staticmethod
    def _pooled(output):
        # Transformers versions differ: recent versions return a
        # BaseModelOutputWithPooling, earlier ones may return the tensor.
        if hasattr(output, "pooler_output"):
            output = output.pooler_output
        elif isinstance(output, (tuple, list)):
            output = output[0]
        if output.ndim == 3:
            output = output[:, 0, :]
        return output.squeeze(0)

    def text(self, text: str):
        return self.texts([text])[0]

    def texts(self, texts: list[str]):
        import torch
        import numpy as np
        self._load()
        inputs = self._processor(text=texts, padding="max_length", truncation=True, return_tensors="pt")
        with torch.inference_mode():
            vectors = self._model.get_text_features(**inputs)
            vectors = vectors.pooler_output if hasattr(vectors, "pooler_output") else vectors
            vectors = vectors.cpu().numpy()
        if vectors.ndim == 1:
            vectors = vectors[None, :]
        return vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12)

    def image(self, data: bytes):
        return self.images([data])[0]

    def images(self, images: list[bytes]):
        import torch
        import numpy as np
        self._load()
        opened = [Image.open(io.BytesIO(data)).convert("RGB") for data in images]
        inputs = self._processor(images=opened, return_tensors="pt")
        with torch.inference_mode():
            vectors = self._model.get_image_features(**inputs)
            vectors = vectors.pooler_output if hasattr(vectors, "pooler_output") else vectors
            vectors = vectors.cpu().numpy()
        if vectors.ndim == 1:
            vectors = vectors[None, :]
        return vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12)


ENCODER = SiglipEncoder()


class OntonSearch:
    def __init__(self):
        self.api_key = os.getenv("ONTON_API_KEY", "")
        self.base_url = os.getenv("ONTON_API_URL", "https://api2.onton.com")

    async def search(self, query: str, limit: int) -> list[dict]:
        import httpx
        if not self.api_key:
            raise RuntimeError("SEARCH_BACKEND=onton requires ONTON_API_KEY")
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                f"{self.base_url.rstrip('/')}/v1/search",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"query": query, "limit": limit},
            )
            response.raise_for_status()
            payload = response.json()
        # Onton response schemas can evolve. Keep the adapter narrow and avoid
        # inventing catalogue facts if records cannot be mapped.
        return payload.get("products", payload.get("results", []))


class RetrievalService:
    """Neo4j metadata graph + Qdrant vector retrieval."""

    def __init__(self):
        self.graph = None
        self.vectors = None
        self._indexed = False

    def index(self):
        if self._indexed:
            return
        self.graph = self.graph or GraphStore()
        self.vectors = self.vectors or VectorStore()
        for product in PRODUCTS:
            metadata = product.public()
            self.graph.upsert_product(metadata)
            image_path = os.path.join(os.getenv("CATALOG_IMAGE_DIR", "catalog_images"), product.image_file)
            if not product.image_file or not os.path.isfile(image_path):
                raise FileNotFoundError(f"Missing catalogue image for {product.id}: {image_path}")
            with open(image_path, "rb") as image_file:
                image_data = image_file.read()
            text_vector = ENCODER.text(f"{product.name}. {product.description}. Category {product.category}. Style {product.style}. Color {product.color}. Material {product.material}.")
            image_vector = ENCODER.image(image_data)
            self.vectors.upsert_product(product, text_vector, image_vector)
        self._indexed = True

    def retrieve(self, parsed: ParsedQuery, image: bytes | None = None):
        self.index()
        if image and parsed.raw.strip():
            import numpy as np
            # Blend visual reference with user intent, so “this but blue” still
            # keeps the source furniture's shape while applying the text intent.
            vector = 0.65 * ENCODER.image(image) + 0.35 * ENCODER.text(parsed.raw)
            vector = vector / (np.linalg.norm(vector) + 1e-12)
        else:
            vector = ENCODER.image(image) if image else ENCODER.text(parsed.raw or "furniture")
        candidates = self.vectors.search(vector, limit=100, image_query=image is not None)
        # The graph applies exact constraints and returns authoritative product facts.
        ids = [item["id"] for item in candidates]
        facts = self.graph.filter_products(ids, parsed.category, parsed.max_price, parsed.colors, parsed.styles)
        fact_map = {x["id"]: x for x in facts}
        rows = []
        for candidate in candidates:
            item = fact_map.get(candidate["id"])
            if item is None:
                continue
            product = next((p for p in PRODUCTS if p.id == item["id"]), None)
            if not product:
                continue
            matched, _ = _requirements(product, parsed)
            rows.append((candidate["score"], matched, product))
        rows.sort(key=lambda row: row[0], reverse=True)
        return [p.public(score, matched) for score, matched, p in (rows[:parsed.top_n] if parsed.top_n else rows)]


RETRIEVAL = RetrievalService()


def search_local(parsed: ParsedQuery, image: bytes | None = None) -> list[dict]:
    try:
        return RETRIEVAL.retrieve(parsed, image)
    except Exception as exc:
        raise RuntimeError(f"Graph/vector retrieval failed: {exc}. Check Neo4j, Qdrant and SigLIP setup.") from exc
