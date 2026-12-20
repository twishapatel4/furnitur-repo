"""One-time copy of vision scenes and flags from Neo4j onto the Qdrant image points.

Idempotent and additive: it only sets `scene`, `described`, `vision_failed` and
`scene_categories` payload keys; vectors and existing payload are untouched.

    python -m app.migrate_graph_to_qdrant [--dry-run]
"""

import argparse

from .graph import GraphStore
from .qdrant_graph import QdrantGraph


def main():
    parser = argparse.ArgumentParser(description="Copy Neo4j scenes into Qdrant payloads")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    neo = GraphStore()
    target = QdrantGraph()
    try:
        with neo.driver.session() as session:
            described = [r["id"] for r in session.run("MATCH (n)-[:SHOWS_ROOM]->() RETURN DISTINCT n.id AS id")]
            failed = [r["id"] for r in session.run(
                "MATCH (n) WHERE (n:CatalogAsset OR n:CatalogPage) AND coalesce(n.vision_failed,false) RETURN n.id AS id")]
        scenes = neo.scenes_for(described)
        target._load(force=True)
        missing = [i for i in list(scenes) + failed if i not in target._point_ids]
        print(f"neo4j: {len(scenes)} scenes, {len(failed)} failed; qdrant image points: {len(target._point_ids)}; "
              f"no matching point: {len(missing)}")
        if args.dry_run:
            return
        for owner_id, scene in scenes.items():
            if owner_id not in target._point_ids:
                continue
            target.client.set_payload(
                target.collection, wait=True, points=[target._point_ids[owner_id]],
                payload={"scene": scene, "described": True, "vision_failed": False,
                         "scene_categories": sorted({f["category"] for f in scene["furniture"]})})
        for owner_id in failed:
            if owner_id in target._point_ids and owner_id not in scenes:
                target.client.set_payload(target.collection, wait=True, points=[target._point_ids[owner_id]],
                                          payload={"vision_failed": True})
        target._load(force=True)
        print("qdrant now:", target.scene_stats(), target.relation_stats())
    finally:
        neo.close()
        target.close()


if __name__ == "__main__":
    main()
