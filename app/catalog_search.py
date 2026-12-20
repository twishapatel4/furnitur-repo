"""Search PDF catalogue images/text while preserving page provenance.

Ranking has two layers:
  1. Requirements (category, colour, style, material, room) are checked against
     the vision-extracted facts in Neo4j. Category and colour typed by the user
     are hard filters; everything else is a soft bonus.
  2. SigLIP similarity (text or image) orders the results inside that set.
"""

import os
import re
import time

import numpy as np

from .qdrant_graph import make_graph
from .query_attrs import STYLE_EQUIVALENTS
from .search import ENCODER, ParsedQuery
from .vector_store import CatalogVectorStore

# Relevance cutoff used only when the query has no hard requirement.
MIN_SCORE = float(os.getenv("CATALOG_MIN_SCORE", "0.05"))
SCORE_MARGIN = float(os.getenv("CATALOG_SCORE_MARGIN", "0.08"))
# Image-to-image cosine scores span a much wider range (~0.5-0.85).
IMAGE_SCORE_MARGIN = float(os.getenv("CATALOG_IMAGE_SCORE_MARGIN", "0.15"))
SOFT_BONUS = float(os.getenv("CATALOG_SOFT_BONUS", "0.12"))
# Image + text query: image-to-image and text-to-image cosines live on different
# scales, so each is z-scored across the catalogue before combining.
IMAGE_WEIGHT = float(os.getenv("CATALOG_IMAGE_WEIGHT", "0.35"))
BLEND_MARGIN = float(os.getenv("CATALOG_BLEND_MARGIN", "2.5"))  # in z-score units
BLEND_BONUS = 0.5
SUGGESTION_GROUPS = 3
SUGGESTION_ITEMS = 6
SKIP_SUGGEST = {"other", "rug", "curtain", "lamp", "mirror"}


def _colour_score(furniture: dict, colour: str) -> float:
    colours = furniture.get("colours") or []
    if colours and colours[0] == colour:
        return 1.0
    return 0.75 if colour in colours else 0.0


def _style_ok(styles: list[str], wanted: str) -> bool:
    accepted = STYLE_EQUIVALENTS.get(wanted, {wanted})
    return any(style in accepted for style in styles or [])


def evaluate(scene: dict | None, categories: list[str], colours: list[str], styles: list[str],
             materials: list[str], room_type: str | None) -> dict:
    """Check requirements against one analysed image.

    Returns {"resolved": bool, "score": 0..1, "hard_ok": bool, "matched": [...], "furniture": dict|None}.
    Colour must hold on the *same* furniture item that satisfies the category
    ("green sofa" must not match a grey sofa next to a green rug).
    """
    if scene is None:
        return {"resolved": False, "score": 0.5, "hard_ok": True, "matched": [], "furniture": None}
    furniture = scene["furniture"]
    room = scene["room"] or {}
    pool = [f for f in furniture if not categories or f["category"] in categories]
    checks, matched, hard_ok = [], [], True
    if categories:
        ok = bool(pool)
        checks.append(1.0 if ok else 0.0)
        hard_ok &= ok
    best, best_score = None, -1.0
    for item in pool:
        score = min((_colour_score(item, c) for c in colours), default=1.0)
        if score > best_score:
            best, best_score = item, score
    if colours:
        # With no category requirement the pool is every item; a room-palette
        # match still counts at reduced credit.
        palette = min((0.5 if c in (room.get("colours") or []) else 0.0 for c in colours), default=0.0)
        colour_score = max(best_score, palette) if pool else 0.0
        checks.append(colour_score)
        hard_ok &= colour_score > 0
        if colour_score > 0:
            matched.append(" + ".join(colours))
    if categories and best is not None and (not colours or best_score > 0):
        matched.insert(0, best["category"])
    reference = [best] if best else []
    for wanted in styles:
        ok = any(_style_ok(f.get("styles"), wanted) for f in reference) or _style_ok(room.get("styles"), wanted)
        checks.append(1.0 if ok else 0.0)
        if ok:
            matched.append(wanted)
    for wanted in materials:
        ok = any(f.get("material") == wanted for f in (reference or furniture))
        checks.append(1.0 if ok else 0.0)
        if ok:
            matched.append(wanted)
    if room_type:
        ok = room.get("room_type") == room_type
        checks.append(1.0 if ok else 0.0)
        if ok:
            matched.append(room_type)
    return {"resolved": True, "score": sum(checks) / len(checks) if checks else 1.0,
            "hard_ok": hard_ok, "matched": matched, "furniture": best}


def scene_summary(scene: dict | None) -> dict | None:
    if not scene:
        return None
    items = scene["furniture"]
    relations = [f"{items[f['index']]['category']} {r['type'].lower().replace('_', ' ')} {items[r['to']]['category']}"
                 for f in items for r in f.get("relations", [])
                 if f["index"] < len(items) and r["to"] < len(items)]
    return {
        "caption": scene["room"].get("caption"), "room_type": scene["room"].get("room_type"),
        "styles": scene["room"].get("styles") or [],
        "items": [{"category": f["category"], "colours": f.get("colours"), "material": f.get("material"),
                   "shape": f.get("shape"), "position": f.get("position")} for f in items],
        "relations": relations[:12],
    }


def understanding_requirements(understanding: dict | None) -> dict:
    """Soft requirements inferred from an uploaded image (never hard filters)."""
    empty = {"categories": [], "colours": [], "styles": [], "materials": [], "room_type": None}
    if not understanding:
        return empty
    items = understanding["items"]
    if understanding["room_type"] == "product only" or len(items) == 1:
        main = items[0] if items else None
        if main:
            return {"categories": [main["category"]], "colours": main["colours"][:1],
                    "styles": main["styles"][:2], "materials": [main["material"]] if main["material"] else [],
                    "room_type": None}
    return {**empty, "styles": understanding["room_styles"][:2],
            "room_type": understanding["room_type"] if understanding["room_type"] != "other" else None}


class CatalogSearch:
    def __init__(self):
        self._vectors = None
        self._graph = None

    @property
    def vectors(self):
        self._vectors = self._vectors or CatalogVectorStore()
        return self._vectors

    @property
    def graph(self):
        self._graph = self._graph or make_graph()
        return self._graph

    def strict_mode(self) -> bool:
        """Drop unverified images from attribute searches only once most are analysed."""
        now = time.time()
        if now - getattr(self, "_strict_at", 0) > 60:
            try:
                stats = self.graph.scene_stats()
                self._strict = stats["described"] >= 0.9 * max(stats["total"], 1)
            except Exception:
                self._strict = False
            self._strict_at = now
        return self._strict

    def has_index(self) -> bool:
        return self.vectors.count() > 0

    def stats(self) -> dict:
        return {**self.graph.catalog_stats(), "vision": self.graph.scene_stats()}

    def _hits(self, vector, image_query: bool) -> dict[str, dict]:
        """Best vector hit per catalogue node (pages and assets)."""
        hits = self.vectors.search(vector, limit=max(self.vectors.count(), 1), image_query=image_query)
        return hits

    def _rows(self, best: dict[str, dict], reqs: dict, hard: bool, bonus_weight: float, scenes: dict | None = None, strict: bool = True):
        """Turn vector hits into scored result rows with requirement checks."""
        nodes = self.graph.catalog_nodes(list(best))
        scenes = scenes if scenes is not None else self.graph.scenes_for(list(best))
        rows = []
        for node_id, hit in best.items():
            node = nodes.get(node_id)
            if not node:
                continue
            is_asset = "asset_number" in node
            scene = scenes.get(node_id)
            check = evaluate(scene, reqs["categories"], reqs["colours"], reqs["styles"], reqs["materials"], reqs["room_type"])
            has_reqs = bool(reqs["categories"] or reqs["colours"] or reqs["styles"] or reqs["materials"] or reqs["room_type"])
            if hard and has_reqs and (not check["hard_ok"] or (strict and not check["resolved"])):
                continue  # verified wrong, or (once coverage is high) unverifiable
            if hard and not check["resolved"] and reqs["categories"]:
                # Unverified: only extracted photos with a matching coarse zero-shot
                # category qualify. Whole pages matched by OCR text are noise here.
                if not is_asset or node.get("inferred_category") not in {*reqs["categories"], "unclassified", None}:
                    continue
            furniture = check["furniture"]
            category = furniture["category"] if furniture else (node.get("inferred_category") if is_asset else None)
            visual = hit["score"]
            page = node["page_number"]
            name = f"{node['catalog_name']} · page {page}" + (f" · image {node['asset_number']}" if is_asset else "")
            summary = scene_summary(scene)
            excerpt = (summary["caption"] if summary and summary["caption"] else
                       (node.get("text_excerpt") or node.get("text") or "")).strip()[:320]
            matched = [f"✓ {m}" for m in check["matched"]] or ["visual/text similarity"]
            rows.append({
                "id": node_id, "kind": "catalog_asset" if is_asset else "catalog_page",
                "name": name, "category": category or "catalog page",
                "category_source": "AI vision" if furniture else ("AI inferred" if is_asset and category and category != "unclassified" else None),
                "description": excerpt, "style": ", ".join((furniture or {}).get("styles") or []) or None,
                "color": " / ".join((furniture or {}).get("colours") or []) or None,
                "material": (furniture or {}).get("material"), "price_inr": None, "dimensions_cm": None,
                "in_stock": None, "image_url": node["image_url"],
                "pdf_url": f"{node['pdf_url']}#page={page}",
                "catalog_id": node["catalog_id"], "catalog_name": node["catalog_name"], "page_number": page,
                "score": round(float(visual + bonus_weight * (check["score"] if check["resolved"] else 0)), 4),
                "requirement_score": round(check["score"], 3), "verified": check["resolved"],
                "visual_score": round(float(visual), 4), "scene": summary,
                "matched_requirements": matched, "data_origin": "catalog_pdf",
            })
        return rows

    @staticmethod
    def _dedupe(rows: list[dict]) -> list[dict]:
        """Full-page renders often duplicate a page's extracted photo: keep the extracted image."""
        pages_with_assets = {}
        for row in rows:
            if row["kind"] == "catalog_asset":
                key = (row["catalog_id"], row["page_number"])
                pages_with_assets[key] = max(pages_with_assets.get(key, -1), row["score"])
        return [row for row in rows
                if not (row["kind"] == "catalog_page"
                        and pages_with_assets.get((row["catalog_id"], row["page_number"]), -1) >= row["score"] - 0.02)]

    @staticmethod
    def _best_per_node(hits: list[dict], query_terms: set[str] | None = None, text_hits: bool = True) -> dict[str, dict]:
        best = {}
        for hit in hits:
            if hit["kind"] == "text_chunk":
                if not text_hits or not query_terms:
                    continue
                excerpt_terms = set(re.findall(r"[a-z0-9]+", hit.get("text_excerpt", "").lower()))
                overlap = len(query_terms & excerpt_terms) / max(len(query_terms), 1)
                if overlap == 0:
                    continue
                # Text and image SigLIP scores have different ranges: give a
                # text match a small lexical score so catalogue headers do not
                # outrank visually relevant products.
                hit = {**hit, "score": 0.09 + 0.04 * overlap}
            node_id = hit["page_id"] if hit["kind"] == "text_chunk" else hit["id"]
            previous = best.get(node_id)
            if previous is None or hit["score"] > previous["score"]:
                best[node_id] = {**hit, "node_id": node_id}
        return best

    def _blend_hits(self, image_vec, text_vec, terms: set[str]) -> dict[str, dict]:
        """Combine image-similarity and text-similarity as z-scores (typed text keeps real influence)."""
        by_image = self._best_per_node(self._hits(image_vec, True), text_hits=False)
        by_text = self._best_per_node(self._hits(text_vec, False), terms)

        def stats(hits):
            values = np.array([h["score"] for h in hits.values()]) if hits else np.array([0.0])
            return float(values.mean()), float(values.std()) or 1.0

        (mi, si), (mt, st) = stats(by_image), stats(by_text)
        combined = {}
        for node_id in by_image.keys() | by_text.keys():
            zi = (by_image[node_id]["score"] - mi) / si if node_id in by_image else -2.0
            zt = (by_text[node_id]["score"] - mt) / st if node_id in by_text else -2.0
            base = by_text.get(node_id) or by_image[node_id]
            combined[node_id] = {**base, "score": IMAGE_WEIGHT * zi + (1 - IMAGE_WEIGHT) * zt}
        return combined

    def search(self, parsed: ParsedQuery, image: bytes | None = None, understanding: dict | None = None) -> dict:
        """Return {"items": ranked list, "suggestions": grouped suggestions}."""
        # These PDFs have no verified structured price/stock fields. A budget
        # request must not be answered using an image's visual resemblance.
        if parsed.max_price is not None:
            return {"items": [], "suggestions": []}
        text_reqs = {"categories": parsed.categories, "colours": parsed.colour_reqs, "styles": parsed.style_reqs,
                     "materials": parsed.material_reqs, "room_type": parsed.room_type}
        hard = bool(parsed.categories or parsed.colour_reqs)
        terms = {t for t in re.findall(r"[a-z0-9]+", parsed.raw.lower()) if len(t) > 2}
        blended = bool(image and parsed.raw.strip())
        if blended:
            best = self._blend_hits(ENCODER.image(image), ENCODER.text(parsed.raw), terms)
        else:
            vector = ENCODER.image(image) if image else ENCODER.text(parsed.raw or "furniture")
            best = self._best_per_node(self._hits(vector, image is not None), terms)
        reqs, bonus = text_reqs, (BLEND_BONUS if blended else SOFT_BONUS)
        if image and not any(text_reqs.values()):
            reqs, bonus = understanding_requirements(understanding), SOFT_BONUS
        rows = self._dedupe(self._rows(best, reqs, hard, bonus, strict=self.strict_mode()))
        if hard:
            # Every verified match is relevant: order by how many requirements
            # hold, then by visual similarity.
            rows.sort(key=lambda r: (r["verified"], r["requirement_score"], r["visual_score"]), reverse=True)
            # Unverified rows (images not yet analysed) keep the visual cutoff.
            unverified = [r for r in rows if not r["verified"]]
            if unverified:
                best_visual = max(r["visual_score"] for r in unverified)
                margin = BLEND_MARGIN if blended else (IMAGE_SCORE_MARGIN if image else SCORE_MARGIN)
                floor = best_visual - margin if blended else max(MIN_SCORE, best_visual - margin)
                rows = [r for r in rows if r["verified"] or r["visual_score"] >= floor]
        else:
            rows.sort(key=lambda r: r["score"], reverse=True)
            if rows:
                if blended:
                    floor = rows[0]["score"] - BLEND_MARGIN
                else:
                    floor = max(MIN_SCORE, rows[0]["score"] - (IMAGE_SCORE_MARGIN if image else SCORE_MARGIN))
                rows = [r for r in rows if r["score"] >= floor]
        if parsed.top_n:
            rows = rows[:parsed.top_n]
        exclude = {r["id"] for r in rows[:6]}
        suggestions = self._suggest(understanding, parsed, exclude) if understanding else []
        if not suggestions and not image and parsed.categories:
            suggestions = self._complements(parsed, exclude)
        return {"items": rows, "suggestions": suggestions}

    def _complements(self, parsed: ParsedQuery, exclude: set[str]) -> list[dict]:
        """Graph recommendation: categories that share rooms with the searched one (Room-CONTAINS-Furniture)."""
        try:
            wanted = [c for c in self.graph.complementary_categories(parsed.categories, parsed.style_reqs, 6, parsed.room_type)
                      if c not in SKIP_SUGGEST and c not in parsed.categories]
        except Exception:
            return []
        if not wanted:
            return []
        understanding = {"items": [{"category": c, "colours": []} for c in wanted],
                         "room_styles": parsed.style_reqs[:2]}
        name = " / ".join(parsed.categories[:2])
        groups = self._suggest(understanding, parsed, exclude, lead=False)
        for group in groups:
            group["reason"] = f"Often shown in the same room as {name}"
        return groups

    def _suggest(self, understanding: dict, parsed: ParsedQuery, exclude: set[str], lead: bool = True) -> list[dict]:
        """Per detected furniture item, find catalogue pieces of the same kind in a matching style."""
        wanted = list(parsed.categories) if lead else []
        for item in understanding["items"]:
            if item["category"] not in wanted and item["category"] not in SKIP_SUGGEST:
                wanted.append(item["category"])
        details = {i["category"]: i for i in understanding["items"]}
        groups = []
        for category in wanted[:SUGGESTION_GROUPS]:
            item = details.get(category, {})
            colours = (parsed.colour_reqs if lead else []) or item.get("colours", [])[:1]
            phrase = " ".join(filter(None, [*colours, item.get("material"), category, item.get("shape")]))
            vector = ENCODER.text(f"a photo of a {phrase}")
            best = self._best_per_node(self._hits(vector, False), text_hits=False)
            reqs = {"categories": [category], "colours": [], "styles": understanding["room_styles"][:2],
                    "materials": [item["material"]] if item.get("material") else [], "room_type": None}
            rows = self._rows(best, reqs, True, SOFT_BONUS, strict=self.strict_mode())
            # Prefer pieces whose colour also matches, without requiring it.
            for row in rows:
                if colours and row["color"] and colours[0] in row["color"].split(" / ")[:1]:
                    row["score"] = round(row["score"] + 0.05, 4)
            rows = [r for r in self._dedupe(rows) if r["id"] not in exclude]
            rows.sort(key=lambda r: r["score"], reverse=True)
            if rows:
                groups.append({"label": f"{' '.join(colours)} {category}".strip(), "category": category,
                               "reason": item.get("description") or (f"Detected {category} in your image" if lead else f"Often shown with {category}"),
                               "items": rows[:SUGGESTION_ITEMS]})
        return groups


CATALOG_SEARCH = CatalogSearch()
