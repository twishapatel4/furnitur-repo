"""Furniture discovery chatbot API."""

import hashlib
import io
import os
import re
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .assistant import make_reply
from .catalog import PRODUCTS
from .catalog_search import CATALOG_SEARCH
from .search import ENCODER, OntonSearch, RETRIEVAL, parse_query, search_local
from .flags import gemini_enabled
from .vision import VisionError, describe_image

app = FastAPI(title="Furniture Finder Demo", version="0.1.0")
# Tunnels/proxies are bandwidth-limited: compress JSON/HTML and let browsers cache images.
app.add_middleware(GZipMiddleware, minimum_size=500)


@app.middleware("http")
async def cache_images(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith(("/thumb/", "/catalog_data/", "/catalog_images/")):
        response.headers["Cache-Control"] = "public, max-age=86400"
    return response
WEB_DIR = Path(__file__).parent / "web"
CATALOG_IMAGES = Path(os.getenv("CATALOG_IMAGE_DIR", "catalog_images"))
CATALOG_DATA = Path(os.getenv("CATALOG_DATA_DIR", "catalog_data"))
CATALOG_PDFS = Path(os.getenv("CATALOG_PDF_DIR", "sample data"))
CATALOG_DATA.mkdir(parents=True, exist_ok=True)
app.mount("/catalog_images", StaticFiles(directory=CATALOG_IMAGES), name="catalog-images")
app.mount("/catalog_data", StaticFiles(directory=CATALOG_DATA), name="catalog-data")
app.mount("/source_pdfs", StaticFiles(directory=CATALOG_PDFS), name="source-pdfs")


@app.on_event("startup")
async def preload_models():
    """Load SigLIP in the main thread before serving, so no request pays for (or races on) the import."""
    try:
        await run_in_threadpool(ENCODER._load)
    except Exception as exc:  # the app can still start; search will report the error
        print(f"Encoder preload failed: {exc}", flush=True)


_SAFE = re.compile(r"^[A-Za-z0-9_.-]+$")
THUMB_EDGE = int(os.getenv("THUMB_EDGE", "480"))


@app.get("/thumb/{catalog_id}/{name}", include_in_schema=False)
def thumbnail(catalog_id: str, name: str):
    """Small cached JPEG of a catalogue image (originals are ~200 KB each)."""
    if not (_SAFE.match(catalog_id) and _SAFE.match(name)):
        raise HTTPException(404)
    source = CATALOG_DATA / catalog_id / name
    if not source.is_file():
        raise HTTPException(404)
    target = CATALOG_DATA / "_thumbs" / catalog_id / name
    if not target.exists():
        from PIL import Image
        target.parent.mkdir(parents=True, exist_ok=True)
        image = Image.open(source).convert("RGB")
        image.thumbnail((THUMB_EDGE, THUMB_EDGE))
        temp = target.with_suffix(".tmp")
        image.save(temp, format="JPEG", quality=78, optimize=True)
        temp.replace(target)
    return FileResponse(target, media_type="image/jpeg")


def _thumb_url(url: str | None) -> str | None:
    prefix = "/catalog_data/"
    return "/thumb/" + url[len(prefix):] if url and url.startswith(prefix) and url.count("/") == 3 else url


def _with_thumbs(rows: list[dict]) -> list[dict]:
    return [{**row, "full_image_url": row.get("image_url"), "image_url": _thumb_url(row.get("image_url"))} for row in rows]


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB_DIR / "index.html")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    limit: int = Field(default=10, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


_UNDERSTANDING: dict[str, dict | None] = {}


async def _understand(image_data: bytes) -> dict | None:
    """Vision-describe an uploaded image once; cached so 'Load more' costs nothing."""
    if os.getenv("VISION_PROVIDER", "gemini").lower() == "gemini" and not gemini_enabled():
        return None  # Gemini off: image search runs on visual similarity alone
    key = hashlib.sha1(image_data).hexdigest()
    if key in _UNDERSTANDING:
        return _UNDERSTANDING[key]
    try:
        from PIL import Image
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        image.thumbnail((1024, 1024))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        result = await describe_image(buffer.getvalue())
    except (VisionError, OSError):
        result = None  # search still works from visual similarity alone
    if len(_UNDERSTANDING) > 64:
        _UNDERSTANDING.pop(next(iter(_UNDERSTANDING)))
    _UNDERSTANDING[key] = result
    return result


def _page(result: dict, limit: int, offset: int) -> dict:
    items = result["items"]
    page = _with_thumbs(items[offset:offset + limit])
    out = {"items": page, "total": len(items), "offset": offset, "has_more": offset + len(page) < len(items)}
    if offset == 0:  # understanding and suggestions belong to the first page only
        out["understanding"] = result.get("understanding")
        out["suggestions"] = [{**g, "items": _with_thumbs(g["items"])} for g in result.get("suggestions", [])]
    return out


async def _search(query: str, limit: int, image_data: bytes | None = None) -> dict:
    """Return the full ranked match list (plus image understanding); callers paginate with _page."""
    if os.getenv("SEARCH_BACKEND", "local").lower() == "onton":
        if image_data:
            raise HTTPException(400, "The configured Onton adapter currently supports text queries only; use the local SigLIP backend for image search.")
        try:
            return {"items": await OntonSearch().search(query, limit)}
        except Exception as exc:
            raise HTTPException(502, f"Search provider failed: {exc}") from exc
    parsed = parse_query(query, limit)
    try:
        if CATALOG_SEARCH.has_index():
            understanding = await _understand(image_data) if image_data else None
            result = await run_in_threadpool(CATALOG_SEARCH.search, parsed, image_data, understanding)
            return {**result, "understanding": understanding}
        return {"items": search_local(parsed, image_data)}
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get("/health")
def health():
    provider = os.getenv("LLM_PROVIDER", "auto").lower()
    if provider == "auto":
        provider = "gemini" if os.getenv("GEMINI_API_KEY") else "template"
    if provider == "gemini" and not gemini_enabled():
        provider = "template"
    return {"status": "ok", "backend": os.getenv("SEARCH_BACKEND", "local"), "embedding_backend": "siglip2", "graph_database": "neo4j", "vector_database": "qdrant", "assistant_provider": provider, "sample_items": len(PRODUCTS), "catalogue_indexed": CATALOG_SEARCH.has_index()}


@app.get("/catalog/stats")
def catalog_stats():
    return {**CATALOG_SEARCH.stats(), "vector_points": CATALOG_SEARCH.vectors.count()}


@app.post("/admin/reindex")
def reindex():
    """Load demo catalogue facts into Neo4j and vectors into Qdrant."""
    RETRIEVAL._indexed = False
    try:
        RETRIEVAL.index()
    except Exception as exc:
        raise HTTPException(503, f"Indexing failed: {exc}") from exc
    return {"indexed": len(PRODUCTS), "graph": "neo4j", "vectors": "qdrant"}


@app.post("/search")
async def search(query: str = Form(""), limit: int = Form(10, ge=1, le=100), offset: int = Form(0, ge=0), image: UploadFile | None = File(default=None)):
    data = await image.read() if image else None
    if data and len(data) > 8 * 1024 * 1024:
        raise HTTPException(413, "Image must be 8 MB or smaller")
    if data and (image.content_type or "").split("/")[0] != "image":
        raise HTTPException(415, "Upload a supported image file")
    if not data and not query.strip():
        raise HTTPException(422, "Enter a search or upload an image")
    items = await _search(query, limit, data)
    page = _page(items, limit, offset)
    return {"query": query, "count": len(page["items"]), **page}


@app.post("/chat")
async def chat(message: str = Form(""), limit: int = Form(10, ge=1, le=100), offset: int = Form(0, ge=0), image: UploadFile | None = File(default=None)):
    data = await image.read() if image else None
    if data and len(data) > 8 * 1024 * 1024:
        raise HTTPException(413, "Image must be 8 MB or smaller")
    if data and (image.content_type or "").split("/")[0] != "image":
        raise HTTPException(415, "Upload a supported image file")
    if not data and not message.strip():
        raise HTTPException(422, "Enter a search or upload an image")
    items = await _search(message, limit, data)
    page = _page(items, limit, offset)
    reply, provider = await make_reply(message, page["items"], catalog_mode=CATALOG_SEARCH.has_index(), total=page["total"], understanding=page.get("understanding"))
    return {"reply": reply, "assistant_provider": provider, "query": message, **page}


@app.post("/chat/json")
async def chat_json(request: ChatRequest):
    items = await _search(request.message, request.limit)
    page = _page(items, request.limit, request.offset)
    reply, provider = await make_reply(request.message, page["items"], catalog_mode=CATALOG_SEARCH.has_index(), total=page["total"], understanding=page.get("understanding"))
    return {"reply": reply, "assistant_provider": provider, "query": request.message, **page}
