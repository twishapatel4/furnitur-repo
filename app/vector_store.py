"""Qdrant vector index for real SigLIP text and image vectors."""

import os
import uuid


class VectorStore:
    def __init__(self):
        from qdrant_client import QdrantClient, models
        self.models = models
        self.collection = os.getenv("QDRANT_COLLECTION", "furniture_items")
        url = os.getenv("QDRANT_URL", "http://localhost:6333")
        key = os.getenv("QDRANT_API_KEY")
        self.client = QdrantClient(url=url, api_key=key)
        self.dimension = int(os.getenv("EMBEDDING_DIMENSION", "768"))
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    "text": models.VectorParams(size=self.dimension, distance=models.Distance.COSINE),
                    "image": models.VectorParams(size=self.dimension, distance=models.Distance.COSINE),
                },
            )

    def upsert_product(self, product, text_vector, image_vector=None):
        vectors = {"text": text_vector.tolist()}
        if image_vector is not None:
            vectors["image"] = image_vector.tolist()
        self.client.upsert(
            collection_name=self.collection,
            points=[self.models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"furniture-demo:{product.id}")), vector=vectors, payload={"id": product.id})],
            wait=True,
        )

    def search(self, vector, limit=50, image_query=False):
        using = "image" if image_query else "text"
        response = self.client.query_points(
            collection_name=self.collection,
            query=vector.tolist(), using=using, limit=limit, with_payload=True,
        )
        return [{"id": point.payload["id"], "score": float(point.score)} for point in response.points]


class CatalogVectorStore:
    """Separate collection for PDF pages, image assets and text chunks."""

    def __init__(self):
        from qdrant_client import QdrantClient, models
        self.client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"), api_key=os.getenv("QDRANT_API_KEY"))
        self.models = models
        self.collection = os.getenv("CATALOG_QDRANT_COLLECTION", "catalog_content")
        dimension = int(os.getenv("EMBEDDING_DIMENSION", "768"))
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    "image": models.VectorParams(size=dimension, distance=models.Distance.COSINE),
                    "text": models.VectorParams(size=dimension, distance=models.Distance.COSINE),
                },
            )

    def upsert(self, rows: list[dict]):
        if not rows:
            return
        points = []
        for row in rows:
            vector = row["vector"]
            if hasattr(vector, "tolist"):
                vector = vector.tolist()
            points.append(self.models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"catalog-content:{row['id']}")),
                vector={row["vector_type"]: vector},
                payload={key: value for key, value in row.items() if key not in {"vector", "vector_type"}},
            ))
        self.client.upsert(collection_name=self.collection, points=points, wait=True)

    def count(self) -> int:
        return self.client.count(collection_name=self.collection, exact=True).count

    def search(self, vector, limit: int = 100, image_query: bool = False) -> list[dict]:
        query = vector.tolist() if hasattr(vector, "tolist") else vector
        searches = ["image"] if image_query else ["image", "text"]
        hits = []
        for using in searches:
            result = self.client.query_points(
                collection_name=self.collection, query=query, using=using,
                limit=limit, with_payload=True,
            )
            for point in result.points:
                hits.append({**point.payload, "score": float(point.score), "vector_type": using})
        return hits
