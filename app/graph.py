"""Neo4j product and attribute graph store."""

import os


class GraphStore:
    def __init__(self):
        from neo4j import GraphDatabase
        self.driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "furniture-demo-password")),
        )

    def upsert_product(self, item: dict):
        query = """
        MERGE (p:Product {id: $id})
        SET p.name=$name, p.description=$description, p.price_inr=$price_inr,
            p.dimensions_cm=$dimensions_cm, p.in_stock=$in_stock, p.image_url=$image_url
        WITH p
        OPTIONAL MATCH (p)-[old:IN_CATEGORY|HAS_STYLE|HAS_COLOR|MADE_WITH]->()
        DELETE old
        WITH DISTINCT p
        MERGE (c:Category {name:$category}) MERGE (p)-[:IN_CATEGORY]->(c)
        WITH p
        UNWIND $styles AS style MERGE (s:Style {name:style}) MERGE (p)-[:HAS_STYLE]->(s)
        WITH DISTINCT p
        UNWIND $colors AS color MERGE (c:Color {name:color}) MERGE (p)-[:HAS_COLOR]->(c)
        WITH DISTINCT p
        UNWIND $materials AS material MERGE (m:Material {name:material}) MERGE (p)-[:MADE_WITH]->(m)
        """
        values = dict(item)
        values["styles"] = item["style"].split()
        values["colors"] = item["color"].split()
        values["materials"] = item["material"].split()
        with self.driver.session() as session:
            session.run(query, **values).consume()

    def filter_products(self, ids: list[str], category: str | None, max_price: int | None, colors: list[str], styles: list[str]):
        query = """
        MATCH (p:Product)-[:IN_CATEGORY]->(c:Category)
        WHERE p.id IN $ids
          AND p.in_stock = true
          AND ($category IS NULL OR c.name = $category)
          AND ($max_price IS NULL OR p.price_inr <= $max_price)
          AND (size($colors)=0 OR all(x IN $colors WHERE EXISTS {
            MATCH (p)-[:HAS_COLOR]->(co:Color) WHERE toLower(co.name) CONTAINS toLower(x)
          }))
          AND (size($styles)=0 OR all(x IN $styles WHERE EXISTS {
            MATCH (p)-[:HAS_STYLE]->(st:Style)
            WHERE toLower(st.name) CONTAINS toLower(x)
              OR (toLower(x)='modern' AND toLower(st.name) IN ['contemporary','minimalist','japandi','scandinavian','mid-century'])
          }))
        RETURN p.id AS id, p.name AS name, p.price_inr AS price_inr, p.in_stock AS in_stock
        """
        with self.driver.session() as session:
            return [dict(record) for record in session.run(query, ids=ids, category=category, max_price=max_price, colors=colors, styles=styles)]

    def close(self):
        self.driver.close()

    def upsert_catalog(self, item: dict):
        query = """
        MERGE (c:Catalog {id:$id})
        SET c.name=$name, c.file_name=$file_name, c.sha256=$sha256,
            c.page_count=$page_count, c.pdf_url=$pdf_url
        """
        with self.driver.session() as session:
            session.run(query, **item).consume()

    def upsert_catalog_page(self, item: dict):
        query = """
        MATCH (c:Catalog {id:$catalog_id})
        MERGE (p:CatalogPage {id:$id})
        SET p.catalog_id=$catalog_id, p.catalog_name=$catalog_name,
            p.page_number=$page_number, p.text=$text, p.text_source=$text_source,
            p.image_url=$image_url, p.pdf_url=$pdf_url,
            p.embedded_image_count=$embedded_image_count
        MERGE (c)-[:HAS_PAGE]->(p)
        """
        with self.driver.session() as session:
            session.run(query, **item).consume()

    def upsert_catalog_assets(self, page_id: str, assets: list[dict]):
        if not assets:
            return
        query = """
        MATCH (p:CatalogPage {id:$page_id})
        UNWIND $assets AS a
        MERGE (im:CatalogAsset {id:a.id})
        SET im.page_id=$page_id, im.catalog_id=a.catalog_id,
            im.catalog_name=a.catalog_name, im.page_number=a.page_number,
            im.asset_number=a.asset_number, im.xref=a.xref,
            im.width=a.width, im.height=a.height, im.image_url=a.image_url,
            im.pdf_url=a.pdf_url, im.text_excerpt=a.text_excerpt,
            im.inferred_category=a.inferred_category
        MERGE (p)-[:HAS_ASSET]->(im)
        """
        with self.driver.session() as session:
            session.run(query, page_id=page_id, assets=assets).consume()

    def ensure_scene_schema(self):
        """Idempotent schema: uniqueness for every node kind that is MERGEd by key, plus lookup indexes."""
        unique = {
            "catalog_id": ("Catalog", "id"), "catalog_page_id": ("CatalogPage", "id"),
            "catalog_asset_id": ("CatalogAsset", "id"), "room_id": ("Room", "id"),
            "furniture_id": ("Furniture", "id"), "product_id": ("Product", "id"),
            "category_name": ("Category", "name"), "color_name": ("Color", "name"),
            "style_name": ("Style", "name"), "material_name": ("Material", "name"),
            "room_type_name": ("RoomType", "name"),
        }
        # Older runs created plain indexes under these names; a unique constraint replaces them.
        with self.driver.session() as session:
            constraints = {r["name"] for r in session.run("SHOW CONSTRAINTS YIELD name")}
        statements = [f"DROP INDEX {name} IF EXISTS" for name in ("catalog_asset_id", "catalog_page_id")
                      if name not in constraints]
        statements += [f"CREATE CONSTRAINT {name} IF NOT EXISTS FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE"
                      for name, (label, prop) in unique.items()]
        statements += [
            "CREATE INDEX furniture_category IF NOT EXISTS FOR (f:Furniture) ON (f.category)",
            "CREATE INDEX furniture_room IF NOT EXISTS FOR (f:Furniture) ON (f.room_id)",
        ]
        with self.driver.session() as session:
            for statement in statements:
                session.run(statement).consume()

    def link_scenes(self, owner_id: str | None = None):
        """Derive the relations that are implied by an analysed image (idempotent).

        - (Furniture)-[:SHOWN_IN]->(CatalogAsset|CatalogPage) and -[:IN_CATALOG]->(Catalog): provenance of every piece
        - inverse spatial edges (UNDER for ON_TOP_OF, BEHIND for IN_FRONT_OF, ...) flagged inferred=true
        - (Furniture)-[:SAME_SCENE]->(Furniture): every pair photographed together, so no piece is left unconnected
        owner_id=None processes every analysed image (used to backfill older runs).
        """
        from .vision import INVERSE_RELATIONS
        scope = "WHERE o.id=$owner_id" if owner_id else ""
        statements = [
            f"""MATCH (o)-[:SHOWS_ROOM]->(r:Room)-[:CONTAINS]->(f:Furniture) {scope}
                MERGE (f)-[:SHOWN_IN]->(o)
                WITH f, o MATCH (c:Catalog {{id:o.catalog_id}}) MERGE (f)-[:IN_CATALOG]->(c)""",
            f"""MATCH (o)-[:SHOWS_ROOM]->(r:Room) {scope}
                MATCH (r)-[:CONTAINS]->(a:Furniture), (r)-[:CONTAINS]->(b:Furniture) WHERE a.index < b.index
                MERGE (a)-[:SAME_SCENE]->(b)""",
        ]
        for kind, inverse in INVERSE_RELATIONS.items():  # relationship types cannot be query parameters
            statements.append(f"""MATCH (o)-[:SHOWS_ROOM]->(r:Room) {scope}
                MATCH (r)-[:CONTAINS]->(a:Furniture)-[x:{kind}]->(b:Furniture)
                WHERE coalesce(x.inferred,false) = false
                SET x.inferred = false
                MERGE (b)-[y:{inverse}]->(a) ON CREATE SET y.inferred = true""")
        with self.driver.session() as session:
            for statement in statements:
                session.run(statement, owner_id=owner_id).consume()

    def rebuild_category_affinity(self):
        """(Category)-[:OFTEN_WITH {rooms}]-(Category): how many analysed rooms contain both categories."""
        with self.driver.session() as session:
            session.run("MATCH ()-[o:OFTEN_WITH]->() DELETE o").consume()
            session.run("""
                MATCH (r:Room)-[:CONTAINS]->(a:Furniture), (r)-[:CONTAINS]->(b:Furniture)
                WHERE a.category < b.category AND a.category <> 'other' AND b.category <> 'other'
                WITH a.category AS ca, b.category AS cb, count(DISTINCT r) AS rooms
                MATCH (x:Category {name:ca}), (y:Category {name:cb})
                MERGE (x)-[o:OFTEN_WITH]->(y) SET o.rooms = rooms""").consume()

    def relation_stats(self) -> dict:
        """Counts used to prove the graph is connected."""
        with self.driver.session() as session:
            rels = {r["rel"]: r["n"] for r in session.run(
                "MATCH ()-[r]->() RETURN type(r) AS rel, count(*) AS n ORDER BY n DESC")}
            no_source = session.run(
                "MATCH (f:Furniture) WHERE NOT (f)-[:SHOWN_IN]->() OR NOT (f)-[:IN_CATALOG]->() RETURN count(f) AS n").single()["n"]
            alone = session.run(
                "MATCH (f:Furniture) WHERE NOT (f)-[:SAME_SCENE]-() RETURN count(f) AS n").single()["n"]
        return {"relationships": rels, "furniture_without_source": no_source, "furniture_alone_in_image": alone}

    def undescribed_owners(self, limit: int = 0) -> list[dict]:
        """Assets (and pages that have no extracted assets) not yet analysed."""
        query = """
        MATCH (n) WHERE (n:CatalogAsset OR (n:CatalogPage AND NOT (n)-[:HAS_ASSET]->()))
          AND NOT (n)-[:SHOWS_ROOM]->()
          AND coalesce(n.vision_failed, false) = false
          AND (n:CatalogPage OR coalesce(n.width, 999) >= 120)
        RETURN n.id AS id, n.image_url AS image_url, labels(n)[0] AS label
        ORDER BY n.id
        """ + ("LIMIT $limit" if limit else "")
        with self.driver.session() as session:
            return [dict(r) for r in session.run(query, limit=limit)]

    def mark_vision_failed(self, owner_id: str):
        with self.driver.session() as session:
            session.run("MATCH (n {id:$id}) WHERE n:CatalogAsset OR n:CatalogPage SET n.vision_failed=true", id=owner_id).consume()

    def upsert_scene(self, owner_id: str, scene: dict):
        """Store one analysed image as Room -CONTAINS-> Furniture with attribute nodes and relations."""
        room_id = f"{owner_id}:room"
        items = [{**item, "id": f"{owner_id}:f{i}", "index": i,
                  "colour_text": " ".join(item["colours"])} for i, item in enumerate(scene["items"])]
        room = {"id": room_id, "owner_id": owner_id, "caption": scene["caption"], "room_type": scene["room_type"]}
        clear = "MATCH (r:Room {id:$room_id}) OPTIONAL MATCH (r)-[:CONTAINS]->(f:Furniture) DETACH DELETE f, r"
        create = """
        MATCH (o) WHERE o.id=$owner_id AND (o:CatalogAsset OR o:CatalogPage)
        MERGE (r:Room {id:$room.id})
        SET r.owner_id=$room.owner_id, r.caption=$room.caption, r.room_type=$room.room_type,
            r.styles=$styles, r.colours=$colours
        MERGE (o)-[:SHOWS_ROOM]->(r)
        MERGE (rt:RoomType {name:$room.room_type}) MERGE (r)-[:IS_TYPE]->(rt)
        FOREACH (name IN $styles | MERGE (s:Style {name:name}) MERGE (r)-[:HAS_STYLE]->(s))
        FOREACH (name IN $colours | MERGE (c:Color {name:name}) MERGE (r)-[:HAS_PALETTE_COLOR]->(c))
        SET o.described=true
        WITH r
        UNWIND $items AS it
        MERGE (f:Furniture {id:it.id})
        SET f.category=it.category, f.colours=it.colours, f.colour_text=it.colour_text,
            f.material=it.material, f.styles=it.styles, f.shape=it.shape,
            f.seating=it.seating, f.position=it.position, f.description=it.description,
            f.index=it.index, f.room_id=r.id
        MERGE (r)-[:CONTAINS]->(f)
        MERGE (cat:Category {name:it.category}) MERGE (f)-[:IN_CATEGORY]->(cat)
        FOREACH (m IN CASE WHEN it.material IS NULL THEN [] ELSE [it.material] END |
            MERGE (mat:Material {name:m}) MERGE (f)-[:MADE_WITH]->(mat))
        FOREACH (st IN it.styles | MERGE (s:Style {name:st}) MERGE (f)-[:HAS_STYLE]->(s))
        FOREACH (ci IN range(0, size(it.colours)-1) |
            MERGE (c:Color {name:it.colours[ci]}) MERGE (f)-[hc:HAS_COLOR]->(c) SET hc.primary = (ci = 0))
        """
        with self.driver.session() as session:
            session.run(clear, room_id=room_id).consume()
            session.run(create, owner_id=owner_id, room=room, styles=scene["room_styles"],
                        colours=scene["room_colours"], items=items).consume()
            by_type: dict[str, list[dict]] = {}
            for rel in scene["relations"]:
                by_type.setdefault(rel["type"], []).append({"a": f"{owner_id}:f{rel['from']}", "b": f"{owner_id}:f{rel['to']}"})
            for kind, rels in by_type.items():  # relationship types cannot be query parameters
                session.run(f"UNWIND $rels AS r MATCH (a:Furniture {{id:r.a}}), (b:Furniture {{id:r.b}}) "
                            f"MERGE (a)-[x:{kind}]->(b) SET x.inferred = false", rels=rels).consume()
        self.link_scenes(owner_id)

    def scenes_for(self, owner_ids: list[str]) -> dict[str, dict]:
        """Room + furniture (+ relations) for each analysed image id."""
        if not owner_ids:
            return {}
        query = """
        MATCH (o)-[:SHOWS_ROOM]->(r:Room) WHERE o.id IN $ids
        OPTIONAL MATCH (r)-[:CONTAINS]->(f:Furniture)
        WITH o, r, f ORDER BY f.index
        OPTIONAL MATCH (f)-[x]->(g:Furniture) WHERE type(x) IN $relations AND coalesce(x.inferred,false) = false
        WITH o, r, f, collect(CASE WHEN g IS NULL THEN NULL ELSE {type:type(x), to:g.index} END) AS rels
        WITH o, r, collect(CASE WHEN f IS NULL THEN NULL ELSE f{.category, .colours, .material, .styles, .shape, .seating, .position, .description, .index, relations: rels} END) AS furniture
        RETURN o.id AS id, r{.caption, .room_type, .styles, .colours} AS room, furniture
        """
        from .vision import RELATIONS
        with self.driver.session() as session:
            return {rec["id"]: {"room": rec["room"], "furniture": [f for f in rec["furniture"] if f]}
                    for rec in session.run(query, ids=owner_ids, relations=RELATIONS)}

    def scene_stats(self) -> dict:
        query = """
        CALL () { MATCH (n) WHERE n:CatalogAsset OR (n:CatalogPage AND NOT (n)-[:HAS_ASSET]->()) RETURN count(n) AS total }
        CALL () { MATCH (n)-[:SHOWS_ROOM]->() RETURN count(n) AS described }
        CALL () { MATCH (n) WHERE coalesce(n.vision_failed,false) RETURN count(n) AS failed }
        CALL () { MATCH (f:Furniture) RETURN count(f) AS furniture }
        RETURN total, described, failed, furniture
        """
        with self.driver.session() as session:
            return dict(session.run(query).single())

    def complementary_categories(self, categories: list[str], styles: list[str], limit: int = 5,
                                 room_type: str | None = None, min_rooms: int = 3) -> list[str]:
        """Categories that most often share a room with any of `categories`.

        Restricted to the same room type when the query names one ("office chair"
        must not borrow living-room pairings) and to pairs seen in at least
        `min_rooms` rooms, so a handful of analysed images cannot invent a trend.
        """
        query = """
        MATCH (r:Room)-[:CONTAINS]->(:Furniture) WHERE r.room_type = $room_type OR $room_type IS NULL
        WITH DISTINCT r
        WHERE (size($styles)=0 OR any(s IN r.styles WHERE s IN $styles))
          AND EXISTS { (r)-[:CONTAINS]->(f:Furniture) WHERE f.category IN $categories }
        MATCH (r)-[:CONTAINS]->(g:Furniture) WHERE NOT g.category IN $categories AND g.category <> 'other'
        WITH g.category AS category, count(DISTINCT r) AS rooms WHERE rooms >= $min_rooms
        RETURN category ORDER BY rooms DESC LIMIT $limit
        """
        with self.driver.session() as session:
            return [rec["category"] for rec in session.run(
                query, categories=categories, styles=styles, limit=limit, room_type=room_type, min_rooms=min_rooms)]

    def catalog_nodes(self, ids: list[str]) -> dict[str, dict]:
        if not ids:
            return {}
        query = """
        MATCH (n)
        WHERE n.id IN $ids AND (n:CatalogPage OR n:CatalogAsset)
        RETURN n.id AS id, properties(n) AS fields
        """
        with self.driver.session() as session:
            return {record["id"]: record["fields"] for record in session.run(query, ids=ids)}

    def catalog_stats(self) -> dict:
        query = """
        OPTIONAL MATCH (c:Catalog)
        WITH count(c) AS catalogs
        OPTIONAL MATCH (p:CatalogPage)
        WITH catalogs, count(p) AS pages
        OPTIONAL MATCH (a:CatalogAsset)
        RETURN catalogs, pages, count(a) AS assets
        """
        with self.driver.session() as session:
            return dict(session.run(query).single())
