"""Neo4j-free scene/provenance store that keeps everything in Qdrant payloads.

Drop-in for the subset of `GraphStore` used by catalogue search and enrichment.
Each image point in the `catalog_content` collection carries:
  - the node fields written at ingest (catalog_name, page_number, image_url, pdf_url, ...)
  - `scene`: {"room": {...}, "furniture": [{..., "relations": [{"type", "to"}]}]}
  - `described`, `vision_failed`, `scene_categories`

Select it with GRAPH_BACKEND=qdrant (default stays neo4j).
"""

import os
import threading
import time
import uuid

NODE_KINDS = {"asset_image", "page_image"}
CACHE_SECONDS = float(os.getenv("QDRANT_GRAPH_CACHE_SECONDS", "30"))


def make_graph():
    """GraphStore (Neo4j) or QdrantGraph, chosen by GRAPH_BACKEND."""
    if os.getenv("GRAPH_BACKEND", "neo4j").lower() == "qdrant":
        return QdrantGraph()
    from .graph import GraphStore
    return GraphStore()


class QdrantGraph:
    def __init__(self):
        from qdrant_client import QdrantClient, models
        self.models = models
        self.collection = os.getenv("CATALOG_QDRANT_COLLECTION", "catalog_content")
        self.client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"),
                                   api_key=os.getenv("QDRANT_API_KEY"), check_compatibility=False)
        self._lock = threading.Lock()
        self._loaded_at = 0.0
        self._nodes: dict[str, dict] = {}      # node id -> payload (images only)
        self._point_ids: dict[str, str] = {}   # node id -> qdrant point id
        self._catalogs: set[str] = set()
        self._pages: set[str] = set()

    # ---- loading -------------------------------------------------------
    def _load(self, force: bool = False):
        with self._lock:
            if not force and self._nodes and time.time() - self._loaded_at < CACHE_SECONDS:
                return
            nodes, point_ids, catalogs, pages = {}, {}, set(), set()
            offset = None
            while True:
                points, offset = self.client.scroll(self.collection, limit=512, offset=offset,
                                                    with_payload=True, with_vectors=False)
                for point in points:
                    payload = point.payload or {}
                    if payload.get("catalog_id"):
                        catalogs.add(payload["catalog_id"])
                    if payload.get("page_id"):
                        pages.add(payload["page_id"])
                    if payload.get("kind") in NODE_KINDS and payload.get("id"):
                        nodes[payload["id"]] = payload
                        point_ids[payload["id"]] = str(point.id)
                if offset is None:
                    break
            self._nodes, self._point_ids, self._catalogs, self._pages = nodes, point_ids, catalogs, pages
            self._loaded_at = time.time()

    def _owners(self) -> list[dict]:
        """Assets, plus pages that have no extracted assets (same rule as the graph)."""
        self._load()
        paged = {n["page_id"] for n in self._nodes.values() if n.get("kind") == "asset_image"}
        return [n for n in self._nodes.values()
                if n.get("kind") == "asset_image" or n["id"] not in paged]

    # ---- reads used by search -----------------------------------------
    def catalog_nodes(self, ids: list[str]) -> dict[str, dict]:
        self._load()
        return {i: self._nodes[i] for i in ids if i in self._nodes}

    def scenes_for(self, owner_ids: list[str]) -> dict[str, dict]:
        self._load()
        return {i: self._nodes[i]["scene"] for i in owner_ids if self._nodes.get(i, {}).get("scene")}

    def scene_stats(self) -> dict:
        owners = self._owners()
        described = [o for o in owners if o.get("scene")]
        return {"total": len(owners), "described": len(described),
                "failed": sum(1 for o in owners if o.get("vision_failed")),
                "furniture": sum(len(o["scene"]["furniture"]) for o in described)}

    def catalog_stats(self) -> dict:
        self._load()
        return {"catalogs": len(self._catalogs), "pages": len(self._pages),
                "assets": sum(1 for n in self._nodes.values() if n.get("kind") == "asset_image")}

    def complementary_categories(self, categories: list[str], styles: list[str], limit: int = 5,
                                 room_type: str | None = None, min_rooms: int = 3) -> list[str]:
        """Categories that most often share a room with any of `categories` (same rules as the graph)."""
        self._load()
        counts: dict[str, int] = {}
        for node in self._nodes.values():
            scene = node.get("scene")
            if not scene or not scene["furniture"]:
                continue
            room = scene["room"]
            if room_type and room.get("room_type") != room_type:
                continue
            if styles and not any(s in (room.get("styles") or []) for s in styles):
                continue
            present = {f["category"] for f in scene["furniture"]}
            if not present & set(categories):
                continue
            for category in present - set(categories) - {"other"}:
                counts[category] = counts.get(category, 0) + 1
        ranked = sorted(((c, n) for c, n in counts.items() if n >= min_rooms), key=lambda x: (-x[1], x[0]))
        return [c for c, _ in ranked[:limit]]

    # ---- writes used by enrichment ------------------------------------
    def ensure_scene_schema(self):
        for field in ("catalog_id", "kind"):
            try:
                self.client.create_payload_index(self.collection, field,
                                                 self.models.PayloadSchemaType.KEYWORD)
            except Exception:
                pass  # already exists

    def undescribed_owners(self, limit: int = 0) -> list[dict]:
        todo = [o for o in self._owners()
                if not o.get("scene") and not o.get("vision_failed")
                and (o.get("kind") == "page_image" or (o.get("width") or 999) >= 120)]
        todo.sort(key=lambda o: o["id"])
        todo = todo[:limit] if limit else todo
        return [{"id": o["id"], "image_url": o["image_url"],
                 "label": "CatalogAsset" if o.get("kind") == "asset_image" else "CatalogPage"} for o in todo]

    def _set(self, owner_id: str, payload: dict):
        self._load()
        point_id = self._point_ids.get(owner_id)
        if point_id is None:
            self._load(force=True)
            point_id = self._point_ids[owner_id]
        self.client.set_payload(self.collection, payload=payload, points=[point_id], wait=True)
        self._nodes[owner_id].update(payload)

    def mark_vision_failed(self, owner_id: str):
        self._set(owner_id, {"vision_failed": True})

    def clear_vision_failed(self):
        self._load(force=True)
        ids = [self._point_ids[i] for i, n in self._nodes.items() if n.get("vision_failed")]
        if ids:
            self.client.set_payload(self.collection, payload={"vision_failed": False}, points=ids, wait=True)
        self._load(force=True)

    def upsert_scene(self, owner_id: str, scene: dict):
        """Store one analysed image (output of vision.normalise) on its point."""
        furniture = []
        for index, item in enumerate(scene["items"]):
            furniture.append({
                "category": item["category"], "colours": item["colours"], "material": item.get("material"),
                "styles": item["styles"], "shape": item.get("shape"), "seating": item.get("seating"),
                "position": item.get("position"), "description": item.get("description"), "index": index,
                "relations": [{"type": r["type"], "to": r["to"]} for r in scene["relations"] if r["from"] == index],
            })
        stored = {"room": {"caption": scene["caption"], "room_type": scene["room_type"],
                           "styles": scene["room_styles"], "colours": scene["room_colours"]},
                  "furniture": furniture}
        self._set(owner_id, {"scene": stored, "described": True, "vision_failed": False,
                             "scene_categories": sorted({f["category"] for f in furniture})})

    # ---- compatibility no-ops / stats ---------------------------------
    def link_scenes(self, owner_id: str | None = None):
        """Provenance and co-occurrence are implicit: the scene lives on the image's own point."""

    def rebuild_category_affinity(self):
        """Computed on demand by complementary_categories."""

    def relation_stats(self) -> dict:
        scenes = [o["scene"] for o in self._owners() if o.get("scene")]
        furniture = [f for s in scenes for f in s["furniture"]]
        return {"images_described": len(scenes), "furniture": len(furniture),
                "explicit_relations": sum(len(f["relations"]) for f in furniture),
                "furniture_alone_in_image": sum(1 for s in scenes if len(s["furniture"]) == 1)}

    def close(self):
        self.client.close()
