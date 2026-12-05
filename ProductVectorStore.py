import os
import hashlib
from typing import List, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)

from langchain_openai import OpenAIEmbeddings


class ProductVectorStore:
    def __init__(self):
        self.url = os.getenv("QDRANT_URL")
        self.api_key = os.getenv("QDRANT_API_KEY")
        self.collection_name = os.getenv("QDRANT_COLLECTION", "kajal_products")

        self.client = QdrantClient(url=self.url, api_key=self.api_key)
        # ابعاد text-embedding-3-small برابر 1536 است (در صورت استفاده از bge-m3 ابعاد را 1024 قرار دهید)
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.vector_size = 1536
        self._ensure_collection()

    def _ensure_collection(self):
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in collections:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            )

    @staticmethod
    def _to_point_id(product_id: str) -> int:
        # تبدیل شناسه متنی مثل "p1" به عدد صحیح ثابت برای Qdrant
        digest = hashlib.md5(product_id.encode("utf-8")).hexdigest()
        return int(digest[:12], 16)

    @staticmethod
    def _build_product_text(p: dict) -> str:
        return (
            f"نام محصول: {p.get('name', '')} | "
            f"دسته‌بندی: {p.get('category', '')} | "
            f"قیمت: {p.get('price', '')} | "
            f"وضعیت موجودی: {p.get('stock', '')}"
        )

    def sync_products(self, products: List[dict]) -> int:
        """ایندکس یا آپدیت لیست محصولات در Qdrant"""
        if not products:
            return 0

        texts = [self._build_product_text(p) for p in products]
        vectors = self.embeddings.embed_documents(texts)

        points = []
        for product, vector in zip(products, vectors):
            points.append(
                PointStruct(
                    id=self._to_point_id(str(product["id"])),
                    vector=vector,
                    payload=product,
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def search_products(
        self,
        query: str,
        top_k: int = 4,
        only_in_stock: bool = False,
        category: Optional[str] = None,
    ) -> List[dict]:
        """جستجوی معنایی محصولات با امکان فیلتر موجودی و دسته‌بندی"""
        query_vector = self.embeddings.embed_query(query)

        must_conditions = []
        if only_in_stock:
            must_conditions.append(
                FieldCondition(key="stock", match=MatchValue(value="موجود"))
            )
        if category:
            must_conditions.append(
                FieldCondition(key="category", match=MatchValue(value=category))
            )

        query_filter = Filter(must=must_conditions) if must_conditions else None

        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            query_filter=query_filter,
            limit=top_k,
        )
        return [hit.payload for hit in results if hit.payload]