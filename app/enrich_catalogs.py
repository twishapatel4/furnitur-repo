"""Describe every catalogue image with a vision model and load the result into Neo4j.

Run inside the app container:
    python -m app.enrich_catalogs --limit 12        # small trial
    python -m app.enrich_catalogs                   # everything not yet described
Resumable: images already linked to a Room are skipped; failures are flagged
(vision_failed) so a rerun does not pay for them again. Use --retry-failed to clear flags.
"""

import argparse
import asyncio
import io
import json
import os
import time
from pathlib import Path

from PIL import Image

from .flags import gemini_enabled
from .qdrant_graph import make_graph
from .vision import VisionError, describe_image


def load_jpeg(path: Path, max_edge: int = int(os.getenv("VISION_MAX_EDGE", "640"))) -> bytes:
    image = Image.open(path).convert("RGB")
    image.thumbnail((max_edge, max_edge))
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=85)
    return output.getvalue()


async def main_async(args):
    if not args.relink and os.getenv("VISION_PROVIDER", "gemini").lower() == "gemini" and not gemini_enabled():
        raise SystemExit("Gemini is disabled. Set GEMINI_ENABLED=true (or VISION_PROVIDER=ollama) to describe images.")
    root = Path(os.getenv("CATALOG_DATA_DIR", "catalog_data"))
    graph = make_graph()
    try:
        graph.ensure_scene_schema()
        if args.relink:
            graph.link_scenes()
            graph.rebuild_category_affinity()
            print(json.dumps(graph.relation_stats(), indent=1), flush=True)
            return
        if args.retry_failed:
            if hasattr(graph, "driver"):
                with graph.driver.session() as session:
                    session.run("MATCH (n) WHERE n.vision_failed=true REMOVE n.vision_failed").consume()
            else:
                graph.clear_vision_failed()
        todo = graph.undescribed_owners(args.limit)
        print(f"{len(todo)} images to describe", flush=True)
        semaphore = asyncio.Semaphore(args.concurrency)
        done = failed = 0
        started = time.time()

        async def work(owner):
            nonlocal done, failed
            path = root / owner["image_url"].removeprefix("/catalog_data/")
            async with semaphore:
                try:
                    scene = await describe_image(load_jpeg(path))
                except (VisionError, OSError) as exc:
                    failed += 1
                    graph.mark_vision_failed(owner["id"])
                    print(f"FAIL {owner['id']}: {exc}", flush=True)
                    return
            await asyncio.to_thread(graph.upsert_scene, owner["id"], scene)
            done += 1
            if args.show:
                print(json.dumps({"id": owner["id"], **scene}, ensure_ascii=False, indent=1), flush=True)
            if done % 25 == 0:
                rate = done / (time.time() - started)
                print(f"  {done}/{len(todo)} described, {failed} failed, {rate:.1f}/s", flush=True)

        await asyncio.gather(*(work(owner) for owner in todo))
        graph.rebuild_category_affinity()
        print(json.dumps({"described": done, "failed": failed, **graph.scene_stats()}), flush=True)
        print(json.dumps(graph.relation_stats(), indent=1), flush=True)
    finally:
        graph.close()


def main():
    parser = argparse.ArgumentParser(description="Vision-describe catalogue images into Neo4j")
    parser.add_argument("--limit", type=int, default=0, help="Only process this many images (trial run)")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--show", action="store_true", help="Print each description")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--relink", action="store_true",
                        help="Only (re)derive relations for already-described images: provenance, inverse edges, SAME_SCENE, category affinity")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
