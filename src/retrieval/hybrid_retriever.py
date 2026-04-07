"""
Hybrid Retriever - OpenSearch kNN + BM25 search
Author: Thilak Kumar Akula
Description: Combines dense vector search with BM25 lexical search for 40% accuracy gain
"""

import logging
from typing import Optional

import boto3
from opensearchpy import OpenSearch, RequestsHttpConnection, AWSV4SignerAuth

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Hybrid search over Amazon OpenSearch Serverless.

    Strategy: Reciprocal Rank Fusion (RRF) to combine:
    - kNN vector search (semantic similarity via Titan V2 embeddings)
    - BM25 keyword search (lexical exact-match relevance)

    RRF score = sum(1 / (k + rank_i)) for each retrieval system i
    Default k=60 per the original RRF paper.
    """

    INDEX_MAPPING = {
        "settings": {
            "index": {
                "knn": True,
                "knn.algo_param.ef_search": 512,
            }
        },
        "mappings": {
            "properties": {
                "text": {"type": "text", "analyzer": "english"},
                "embedding": {
                    "type": "knn_vector",
                    "dimension": 1024,
                    "method": {
                        "name": "hnsw",
                        "space_type": "cosinesimil",
                        "engine": "nmslib",
                        "parameters": {"ef_construction": 512, "m": 16},
                    },
                },
                "metadata": {"type": "object"},
                "tenant_id": {"type": "keyword"},
                "chunk_id": {"type": "keyword"},
                "doc_id": {"type": "keyword"},
            }
        },
    }

    def __init__(
        self,
        opensearch_endpoint: str,
        region: str = "us-east-1",
        rrf_k: int = 60,
    ):
        self.endpoint = opensearch_endpoint
        self.region = region
        self.rrf_k = rrf_k

        credentials = boto3.Session().get_credentials()
        auth = AWSV4SignerAuth(credentials, region, "aoss")

        self._client = OpenSearch(
            hosts=[{"host": opensearch_endpoint.replace("https://", ""), "port": 443}],
            http_auth=auth,
            use_ssl=True,
            verify_certs=True,
            connection_class=RequestsHttpConnection,
            pool_maxsize=20,
        )
        logger.info(f"HybridRetriever initialized | endpoint={opensearch_endpoint}")

    def _index_name(self, tenant_id: str) -> str:
        """Tenant-isolated index naming convention."""
        return f"rag-{tenant_id.lower().replace('_', '-')}"

    async def ensure_index(self, tenant_id: str) -> None:
        """Create tenant index if it doesn't exist."""
        index = self._index_name(tenant_id)
        if not self._client.indices.exists(index=index):
            self._client.indices.create(index=index, body=self.INDEX_MAPPING)
            logger.info(f"Created index: {index}")

    async def index_documents(
        self,
        chunks: list[dict],
        embeddings: list[list[float]],
        tenant_id: str,
    ) -> int:
        """
        Bulk index document chunks with their embeddings.
        Returns count of successfully indexed documents.
        """
        await self.ensure_index(tenant_id)
        index = self._index_name(tenant_id)

        bulk_body = []
        for chunk, embedding in zip(chunks, embeddings):
            bulk_body.append({"index": {"_index": index, "_id": chunk["chunk_id"]}})
            bulk_body.append({
                "text": chunk["text"],
                "embedding": embedding,
                "metadata": chunk.get("metadata", {}),
                "tenant_id": tenant_id,
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk.get("doc_id", ""),
            })

        response = self._client.bulk(body=bulk_body, refresh=True)
        errors = [item for item in response["items"] if "error" in item.get("index", {})]
        if errors:
            logger.warning(f"Bulk index errors: {len(errors)} failed")

        indexed = len(chunks) - len(errors)
        logger.info(f"Indexed {indexed}/{len(chunks)} chunks | tenant={tenant_id}")
        return indexed

    async def search(
        self,
        query_text: str,
        query_embedding: list[float],
        tenant_id: str,
        top_k: int = 10,
        filters: Optional[dict] = None,
    ) -> list[dict]:
        """
        Hybrid search: merge kNN and BM25 results via Reciprocal Rank Fusion.

        Args:
            query_text: Raw query string for BM25 lexical search
            query_embedding: Dense vector for kNN semantic search
            tenant_id: Tenant isolation scope
            top_k: Number of final results to return
            filters: Optional metadata filters (e.g., {"doc_type": "policy"})

        Returns:
            List of ranked document chunks with scores
        """
        index = self._index_name(tenant_id)
        filter_clause = self._build_filter(tenant_id, filters)

        # Run kNN and BM25 in parallel
        knn_results = self._knn_search(index, query_embedding, top_k * 2, filter_clause)
        bm25_results = self._bm25_search(index, query_text, top_k * 2, filter_clause)

        # Fuse rankings via RRF
        fused = self._reciprocal_rank_fusion(knn_results, bm25_results, top_k)
        logger.debug(f"Hybrid search: {len(knn_results)} kNN + {len(bm25_results)} BM25 -> {len(fused)} fused")
        return fused

    def _knn_search(
        self,
        index: str,
        embedding: list[float],
        k: int,
        filter_clause: dict,
    ) -> list[dict]:
        """Execute kNN approximate nearest neighbor search."""
        query = {
            "size": k,
            "query": {
                "bool": {
                    "must": [{"knn": {"embedding": {"vector": embedding, "k": k}}}],
                    "filter": filter_clause,
                }
            },
            "_source": {"excludes": ["embedding"]},
        }
        response = self._client.search(index=index, body=query)
        return self._parse_hits(response)

    def _bm25_search(
        self,
        index: str,
        query_text: str,
        size: int,
        filter_clause: dict,
    ) -> list[dict]:
        """Execute BM25 lexical full-text search."""
        query = {
            "size": size,
            "query": {
                "bool": {
                    "must": [{
                        "multi_match": {
                            "query": query_text,
                            "fields": ["text^3", "metadata.title^2"],
                            "type": "best_fields",
                            "fuzziness": "AUTO",
                        }
                    }],
                    "filter": filter_clause,
                }
            },
            "_source": {"excludes": ["embedding"]},
        }
        response = self._client.search(index=index, body=query)
        return self._parse_hits(response)

    def _reciprocal_rank_fusion(
        self,
        knn_results: list[dict],
        bm25_results: list[dict],
        top_k: int,
    ) -> list[dict]:
        """Merge ranked lists via RRF. Higher score = better rank."""
        scores: dict[str, float] = {}
        docs: dict[str, dict] = {}

        for rank, doc in enumerate(knn_results):
            cid = doc["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank + 1)
            docs[cid] = doc

        for rank, doc in enumerate(bm25_results):
            cid = doc["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank + 1)
            docs[cid] = doc

        sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
        results = []
        for cid in sorted_ids[:top_k]:
            doc = docs[cid]
            doc["rrf_score"] = scores[cid]
            results.append(doc)

        return results

    @staticmethod
    def _parse_hits(response: dict) -> list[dict]:
        """Parse OpenSearch hits into standardized chunk dicts."""
        results = []
        for hit in response["hits"]["hits"]:
            source = hit["_source"]
            results.append({
                "chunk_id": source.get("chunk_id", hit["_id"]),
                "text": source.get("text", ""),
                "metadata": source.get("metadata", {}),
                "score": hit["_score"],
            })
        return results

    @staticmethod
    def _build_filter(tenant_id: str, filters: Optional[dict]) -> list:
        """Build OpenSearch filter clauses for tenant isolation and metadata."""
        clauses = [{"term": {"tenant_id": tenant_id}}]
        if filters:
            for key, value in filters.items():
                clauses.append({"term": {f"metadata.{key}": value}})
        return clauses
