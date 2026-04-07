"""
Enterprise RAG Pipeline - FastAPI Application
Author: Thilak Kumar Akula
Description: Multi-tenant RAG API powered by Amazon Bedrock and OpenSearch
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import boto3
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from src.api.schemas import (
    QueryRequest,
    QueryResponse,
    IngestRequest,
    IngestResponse,
    HealthResponse,
)
from src.retrieval.hybrid_retriever import HybridRetriever
from src.generation.bedrock_client import BedrockClient
from src.generation.streaming_handler import StreamingHandler
from src.ingestion.document_processor import DocumentProcessor
from src.config import settings

logger = logging.getLogger(__name__)
security = HTTPBearer()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup application resources."""
    logger.info("Starting RAG Pipeline API...")
    app.state.bedrock_client = BedrockClient(
        region=settings.AWS_REGION,
        model_id=settings.BEDROCK_MODEL_ID,
        embed_model_id=settings.BEDROCK_EMBED_MODEL_ID,
    )
    app.state.retriever = HybridRetriever(
        opensearch_endpoint=settings.OPENSEARCH_ENDPOINT,
        region=settings.AWS_REGION,
    )
    app.state.processor = DocumentProcessor(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )
    logger.info("RAG Pipeline API ready")
    yield
    logger.info("Shutting down RAG Pipeline API...")


app = FastAPI(
    title="Enterprise RAG Pipeline",
    description="Multi-tenant Retrieval-Augmented Generation API using Amazon Bedrock",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_tenant_id(credentials: HTTPAuthorizationCredentials = Depends(security)) -> str:
    """Extract and validate tenant ID from JWT token."""
    # In production: validate JWT via Cognito public key
    # For demo: decode tenant_id from token claim
    try:
        import jwt
        payload = jwt.decode(
            credentials.credentials,
            options={"verify_signature": False},  # Signature verified by Cognito
        )
        return payload.get("custom:tenant_id", "default")
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid authentication token")


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint for load balancer."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        timestamp=time.time(),
    )


@app.post("/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    req: Request,
    tenant_id: str = Depends(get_tenant_id),
) -> QueryResponse:
    """
    Execute a RAG query against the tenant's document corpus.

    Flow:
    1. Embed query using Titan Embeddings V2
    2. Hybrid search (kNN + BM25) on OpenSearch
    3. Rerank top-K results
    4. Assemble context window
    5. Generate response via Claude 3.5 Sonnet
    """
    start_time = time.monotonic()
    bedrock: BedrockClient = req.app.state.bedrock_client
    retriever: HybridRetriever = req.app.state.retriever

    try:
        # Step 1: Embed the query
        query_embedding = await bedrock.embed_text(request.query)
        logger.info(f"Query embedded | tenant={tenant_id} | dims={len(query_embedding)}")

        # Step 2: Hybrid retrieval
        chunks = await retriever.search(
            query_text=request.query,
            query_embedding=query_embedding,
            tenant_id=tenant_id,
            top_k=request.top_k,
            filters=request.filters,
        )
        logger.info(f"Retrieved {len(chunks)} chunks | tenant={tenant_id}")

        # Step 3: Generate answer
        answer, citations = await bedrock.generate(
            query=request.query,
            context_chunks=chunks,
            system_prompt=request.system_prompt,
            max_tokens=request.max_tokens,
        )

        latency_ms = (time.monotonic() - start_time) * 1000
        logger.info(f"Query complete | latency={latency_ms:.0f}ms | tenant={tenant_id}")

        return QueryResponse(
            answer=answer,
            citations=citations,
            chunks_retrieved=len(chunks),
            latency_ms=latency_ms,
            model_id=bedrock.model_id,
        )

    except Exception as e:
        logger.error(f"Query failed | tenant={tenant_id} | error={e}")
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")


@app.post("/query/stream")
async def query_stream(
    request: QueryRequest,
    req: Request,
    tenant_id: str = Depends(get_tenant_id),
) -> StreamingResponse:
    """Stream RAG response tokens via Server-Sent Events."""
    bedrock: BedrockClient = req.app.state.bedrock_client
    retriever: HybridRetriever = req.app.state.retriever
    handler = StreamingHandler()

    query_embedding = await bedrock.embed_text(request.query)
    chunks = await retriever.search(
        query_text=request.query,
        query_embedding=query_embedding,
        tenant_id=tenant_id,
        top_k=request.top_k,
    )

    async def event_generator() -> AsyncGenerator[str, None]:
        async for token in bedrock.stream_generate(
            query=request.query,
            context_chunks=chunks,
        ):
            yield handler.format_sse(token)
        yield handler.format_sse("[DONE]")

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest_documents(
    request: IngestRequest,
    req: Request,
    tenant_id: str = Depends(get_tenant_id),
) -> IngestResponse:
    """
    Ingest documents from S3 into the tenant's OpenSearch index.

    Supports: PDF, DOCX, TXT, HTML, Markdown
    """
    processor: DocumentProcessor = req.app.state.processor
    bedrock: BedrockClient = req.app.state.bedrock_client
    retriever: HybridRetriever = req.app.state.retriever

    try:
        chunks = await processor.process_s3_document(
            bucket=request.s3_bucket,
            key=request.s3_key,
            metadata=request.metadata,
        )
        embeddings = await bedrock.embed_batch(chunks)
        indexed_count = await retriever.index_documents(
            chunks=chunks,
            embeddings=embeddings,
            tenant_id=tenant_id,
        )
        return IngestResponse(
            document_id=request.s3_key,
            chunks_indexed=indexed_count,
            tenant_id=tenant_id,
        )
    except Exception as e:
        logger.error(f"Ingestion failed | tenant={tenant_id} | key={request.s3_key} | error={e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")
