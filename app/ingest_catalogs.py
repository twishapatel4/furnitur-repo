"""Extract every PDF page, placed image and page text into Neo4j/Qdrant.

Run inside the app container: python -m app.ingest_catalogs
The PDF itself remains the source of truth; derived images and OCR are marked
as such and linked back to an exact document and page.
"""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

import fitz
import numpy as np
from PIL import Image

from .graph import GraphStore
from .search import ENCODER
from .vector_store import CatalogVectorStore


CATEGORY_LABELS = ["sofa", "chair", "bed", "coffee table", "dining table", "desk", "cabinet", "room", "other furniture"]
CATEGORY_PROMPTS = [f"A photograph of a {name}." for name in CATEGORY_LABELS]


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image_bytes(image: Image.Image, max_edge: int = 1400) -> bytes:
    if image.mode in {"RGBA", "LA"} or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        image = image.convert("RGB")
    image.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=84, optimize=True)
    return output.getvalue()


def render_page(page: fitz.Page, clip: fitz.Rect | None = None) -> bytes:
    area = clip if clip is not None else page.rect
    scale = min(1.4, 1400 / max(area.width, area.height))
    pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, colorspace=fitz.csRGB, alpha=False)
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    return image_bytes(image)


def extract_image(document: fitz.Document, xref: int, smask: int = 0) -> tuple[bytes, int, int]:
    extracted = document.extract_image(xref)
    try:
        if smask:
            base = fitz.Pixmap(document, xref)
            mask = fitz.Pixmap(document, smask)
            combined = fitz.Pixmap(base, mask)
            image = Image.frombytes("RGBA", (combined.width, combined.height), combined.samples)
        else:
            image = Image.open(io.BytesIO(extracted["image"]))
            image.load()
    except Exception:
        pixmap = fitz.Pixmap(document, xref)
        if pixmap.n != 3:
            pixmap = fitz.Pixmap(fitz.csRGB, pixmap)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    width, height = image.size
    return image_bytes(image), width, height


def ocr_text(ocr, page_bytes: bytes) -> str:
    image = np.asarray(Image.open(io.BytesIO(page_bytes)).convert("RGB"))
    found, _ = ocr(image)
    if not found:
        return ""
    return "\n".join(str(line[1]) for line in found if len(line) > 1 and str(line[1]).strip())


def page_ocr_text(ocr, page: fitz.Page, preview: bytes) -> str:
    area = page.rect
    if max(area.width, area.height) / min(area.width, area.height) <= 2.5:
        return ocr_text(ocr, preview)
    # Some catalogues pack dozens of spreads into one very tall PDF page.
    # Read overlapping sections at normal resolution; a page thumbnail would
    # shrink the text to a few pixels. Overlap protects lines at tile edges.
    texts = []
    tiles = [fitz.Rect(area.x0 + x, area.y0 + y,
                       min(area.x0 + x + 900, area.x1), min(area.y0 + y + 900, area.y1))
             for y in range(0, math.ceil(area.height), 840)
             for x in range(0, math.ceil(area.width), 840)]
    for index, tile in enumerate(tiles, 1):
        texts.append(ocr_text(ocr, render_page(page, tile)))
        if index % 10 == 0 or index == len(tiles):
            print(f"  OCR page {page.number + 1}: section {index}/{len(tiles)}", flush=True)
    return "\n".join(text for text in texts if text)


def text_chunks(text: str) -> list[str]:
    if not text.strip():
        return []
    ENCODER._load()
    tokenizer = ENCODER._processor.tokenizer
    tokens = tokenizer.encode(text, add_special_tokens=False)
    chunks = []
    for start in range(0, len(tokens), 48):
        chunk = tokenizer.decode(tokens[start:start + 48], skip_special_tokens=True).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def add_vectors(store: CatalogVectorStore, rows: list[dict], data: list[bytes | str], kind: str, category_vectors=None):
    for start in range(0, len(rows), 12):
        batch = data[start:start + 12]
        vectors = ENCODER.images(batch) if kind == "image" else ENCODER.texts(batch)
        for row, vector in zip(rows[start:start + 12], vectors):
            row["vector"] = vector
            row["vector_type"] = kind
            if kind == "image" and row.get("kind") == "asset_image" and category_vectors is not None:
                row["inferred_category"] = CATEGORY_LABELS[int(np.argmax(category_vectors @ vector))]
        store.upsert(rows[start:start + 12])


def ingest_page(document, page, catalog, graph, vectors, output_dir, ocr, category_vectors):
    page_number = page.number + 1
    page_id = f"{catalog['id']}:p{page_number:04d}"
    page_filename = f"page-{page_number:04d}.jpg"
    page_bytes = render_page(page)
    (output_dir / page_filename).write_bytes(page_bytes)
    page_url = f"/catalog_data/{catalog['id']}/{page_filename}"
    embedded_text = page.get_text("text", sort=True).strip()
    scanned_text = page_ocr_text(ocr, page, page_bytes) if ocr else ""
    text = embedded_text
    if scanned_text and scanned_text not in embedded_text:
        text = f"{embedded_text}\n{scanned_text}".strip()
    text_source = "embedded+ocr" if embedded_text and scanned_text else ("ocr" if scanned_text else ("embedded" if embedded_text else "none"))

    image_rows = []
    image_data = []
    graph_assets = []
    seen_xrefs = set()
    for entry in page.get_images(full=True):
        xref = int(entry[0])
        smask = int(entry[1])
        if xref in seen_xrefs:
            continue
        seen_xrefs.add(xref)
        asset_number = len(graph_assets) + 1
        asset_id = f"{page_id}:a{asset_number:03d}"
        asset_bytes, width, height = extract_image(document, xref, smask)
        filename = f"page-{page_number:04d}-image-{asset_number:03d}.jpg"
        (output_dir / filename).write_bytes(asset_bytes)
        asset_url = f"/catalog_data/{catalog['id']}/{filename}"
        asset = {
            "id": asset_id, "page_id": page_id, "catalog_id": catalog["id"],
            "catalog_name": catalog["name"], "page_number": page_number,
            "asset_number": asset_number, "xref": xref, "width": width, "height": height,
            "image_url": asset_url, "pdf_url": catalog["pdf_url"],
            "text_excerpt": text[:320], "inferred_category": "unclassified",
        }
        graph_assets.append(asset)
        image_rows.append({**asset, "kind": "asset_image"})
        image_data.append(asset_bytes)

    # The full page is also indexed: it preserves furniture in room scenes and
    # content drawn directly as PDF vectors, which XObject extraction can miss.
    page_record = {
        "id": page_id, "catalog_id": catalog["id"], "catalog_name": catalog["name"],
        "page_number": page_number, "text": text, "text_source": text_source,
        "image_url": page_url, "pdf_url": catalog["pdf_url"],
        "embedded_image_count": len(graph_assets),
    }
    graph.upsert_catalog_page(page_record)
    image_points = [{key: value for key, value in page_record.items() if key != "text"} | {"kind": "page_image", "text_excerpt": text[:320]}] + image_rows
    add_vectors(vectors, image_points, [page_bytes] + image_data, "image", category_vectors)
    inferred = {row["id"]: row.get("inferred_category", "unclassified") for row in image_rows}
    for asset in graph_assets:
        asset["inferred_category"] = inferred[asset["id"]]
    graph.upsert_catalog_assets(page_id, graph_assets)

    chunks = text_chunks(text)
    chunk_rows = []
    for index, chunk in enumerate(chunks, 1):
        chunk_rows.append({
            "id": f"{page_id}:t{index:04d}", "page_id": page_id,
            "catalog_id": catalog["id"], "catalog_name": catalog["name"],
            "page_number": page_number, "image_url": page_url,
            "pdf_url": catalog["pdf_url"], "kind": "text_chunk",
            "text_excerpt": chunk,
        })
    add_vectors(vectors, chunk_rows, chunks, "text")
    return {"assets": len(graph_assets), "chunks": len(chunks), "ocr_pages": int(bool(scanned_text))}


def main():
    parser = argparse.ArgumentParser(description="Index all PDF catalogue pages and images")
    parser.add_argument("--force", action="store_true", help="Reindex completed pages")
    parser.add_argument("--no-ocr", action="store_true", help="Skip OCR for a quick visual-only run")
    parser.add_argument("--max-pages", type=int, default=0, help="Stop after this many new pages (for a small trial)")
    parser.add_argument("--pdf", help="Import only this exact PDF filename")
    args = parser.parse_args()
    source_dir = Path(os.getenv("CATALOG_PDF_DIR", "sample data"))
    output_root = Path(os.getenv("CATALOG_DATA_DIR", "catalog_data"))
    output_root.mkdir(parents=True, exist_ok=True)
    state_path = output_root / "ingest_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    pdfs = sorted(path for path in source_dir.iterdir()
                  if path.is_file() and path.suffix.lower() == ".pdf"
                  and (args.pdf is None or path.name == args.pdf))
    if not pdfs:
        raise SystemExit(f"No PDF files in {source_dir}")
    if args.no_ocr:
        ocr = None
    else:
        from rapidocr_onnxruntime import RapidOCR
        ocr = RapidOCR()
    graph = GraphStore()
    vectors = CatalogVectorStore()
    vectors_present = vectors.count() > 0
    category_vectors = ENCODER.texts(CATEGORY_PROMPTS)
    totals = {"catalogs": 0, "pages": 0, "assets": 0, "chunks": 0, "ocr_pages": 0, "skipped_pages": 0}
    try:
        for path in pdfs:
            catalog_id = hashlib.sha1(path.name.encode("utf-8")).hexdigest()[:16]
            checksum = file_hash(path)
            document = fitz.open(path)
            catalog = {
                "id": catalog_id, "name": path.stem.strip(), "file_name": path.name,
                "sha256": checksum, "page_count": len(document),
                "pdf_url": f"/source_pdfs/{quote(path.name)}",
            }
            graph.upsert_catalog(catalog)
            previous = state.get(catalog_id, {})
            reusable = (previous.get("sha256") == checksum and previous.get("ocr_enabled") == (ocr is not None)
                        and vectors_present and not args.force)
            completed = set(previous.get("completed_pages", [])) if reusable else set()
            output_dir = output_root / catalog_id
            output_dir.mkdir(parents=True, exist_ok=True)
            print(f"{path.name}: {len(document)} pages", flush=True)
            totals["catalogs"] += 1
            for page in document:
                page_number = page.number + 1
                if page_number in completed:
                    totals["skipped_pages"] += 1
                    continue
                counts = ingest_page(document, page, catalog, graph, vectors, output_dir, ocr, category_vectors)
                totals["pages"] += 1
                for key, value in counts.items():
                    totals[key] += value
                completed.add(page_number)
                state[catalog_id] = {"sha256": checksum, "page_count": len(document),
                                     "ocr_enabled": ocr is not None, "completed_pages": sorted(completed)}
                temporary = state_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2))
                temporary.replace(state_path)
                if page_number % 10 == 0 or page_number == len(document):
                    print(f"  page {page_number}/{len(document)} · {totals['assets']} images · {totals['chunks']} text chunks", flush=True)
                if args.max_pages and totals["pages"] >= args.max_pages:
                    print(json.dumps(totals, ensure_ascii=False), flush=True)
                    return
            document.close()
        print(json.dumps(totals, ensure_ascii=False), flush=True)
    finally:
        graph.close()


if __name__ == "__main__":
    main()
