"""
Amazon Bedrock Client - LLM inference and embedding wrapper
Author: Thilak Kumar Akula
"""

import json
import logging
from typing import AsyncGenerator, Optional

import boto3
from botocore.config import Config

logger = logging.getLogger(__name__)


class BedrockClient:
    """
    Async-compatible wrapper for Amazon Bedrock.
    Supports:
      - Claude 3.5 Sonnet text generation (standard + streaming)
      - Titan Embeddings V2 for dense vector generation
      - Batch embedding with exponential backoff
    """

    def __init__(
        self,
        region: str = "us-east-1",
        model_id: str = "anthropic.claude-3-5-sonnet-20241022-v2:0",
        embed_model_id: str = "amazon.titan-embed-text-v2:0",
        max_retries: int = 3,
    ):
        self.region = region
        self.model_id = model_id
        self.embed_model_id = embed_model_id

        config = Config(
            retries={"max_attempts": max_retries, "mode": "adaptive"},
            read_timeout=60,
        )
        self._client = boto3.client(
            "bedrock-runtime",
            region_name=region,
            config=config,
        )
        logger.info(f"BedrockClient initialized | model={model_id} | region={region}")

    async def embed_text(self, text: str) -> list[float]:
        """
        Generate dense embedding vector using Amazon Titan Embeddings V2.
        Output: 1024-dimensional float vector.
        """
        body = json.dumps({
            "inputText": text[:8192],  # Titan V2 max input tokens
            "dimensions": 1024,
            "normalize": True,
        })
        try:
            response = self._client.invoke_model(
                modelId=self.embed_model_id,
                body=body,
                contentType="application/json",
                accept="application/json",
            )
            result = json.loads(response["body"].read())
            return result["embedding"]
        except Exception as e:
            logger.error(f"Embedding failed: {e}")
            raise

    async def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 25,
    ) -> list[list[float]]:
        """
        Batch embed a list of text chunks with rate limit handling.
        Titan V2 supports up to 25 concurrent requests.
        """
        import asyncio
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            tasks = [self.embed_text(t) for t in batch]
            batch_results = await asyncio.gather(*tasks, return_exceptions=False)
            embeddings.extend(batch_results)
            logger.debug(f"Embedded batch {i//batch_size + 1} | {len(batch)} chunks")
        return embeddings

    async def generate(
        self,
        query: str,
        context_chunks: list[dict],
        system_prompt: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> tuple[str, list[dict]]:
        """
        Generate grounded answer using RAG context via Claude 3.5 Sonnet.
        Returns (answer_text, citations_list).
        """
        context = self._build_context(context_chunks)
        system = system_prompt or self._default_system_prompt()

        user_message = f"""<context>
{context}
</context>

<question>{query}</question>

Answer the question using ONLY the provided context. 
Cite sources using [Doc N] notation."""

        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "system": system,
            "messages": [{"role": "user", "content": user_message}],
        })

        try:
            response = self._client.invoke_model(
                modelId=self.model_id,
                body=body,
                contentType="application/json",
                accept="application/json",
            )
            result = json.loads(response["body"].read())
            answer = result["content"][0]["text"]
            citations = self._extract_citations(answer, context_chunks)
            logger.info(f"Generated answer | tokens={result['usage']['output_tokens']}")
            return answer, citations
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise

    async def stream_generate(
        self,
        query: str,
        context_chunks: list[dict],
        max_tokens: int = 2048,
    ) -> AsyncGenerator[str, None]:
        """
        Stream response tokens via Bedrock response stream.
        Yields individual text tokens for SSE delivery.
        """
        context = self._build_context(context_chunks)
        user_message = f"<context>\n{context}\n</context>\n\n<question>{query}</question>"

        body = json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "system": self._default_system_prompt(),
            "messages": [{"role": "user", "content": user_message}],
        })

        response = self._client.invoke_model_with_response_stream(
            modelId=self.model_id,
            body=body,
            contentType="application/json",
            accept="application/json",
        )

        for event in response["body"]:
            chunk = json.loads(event["chunk"]["bytes"])
            if chunk["type"] == "content_block_delta":
                yield chunk["delta"]["text"]

    def _build_context(self, chunks: list[dict]) -> str:
        """Format retrieved chunks into numbered context blocks."""
        parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.get("metadata", {}).get("source", "Unknown")
            parts.append(f"[Doc {i}] Source: {source}\n{chunk['text']}")
        return "\n\n".join(parts)

    def _extract_citations(self, answer: str, chunks: list[dict]) -> list[dict]:
        """Extract [Doc N] citations from generated answer."""
        import re
        citations = []
        for match in re.finditer(r"\[Doc (\d+)\]", answer):
            idx = int(match.group(1)) - 1
            if 0 <= idx < len(chunks):
                citations.append({
                    "doc_num": match.group(1),
                    "source": chunks[idx].get("metadata", {}).get("source", ""),
                    "chunk_id": chunks[idx].get("chunk_id", ""),
                })
        return citations

    @staticmethod
    def _default_system_prompt() -> str:
        return (
            "You are a precise, expert AI assistant. "
            "Answer questions using ONLY the provided context documents. "
            "If the answer is not in the context, say so explicitly. "
            "Always cite your sources using [Doc N] notation."
        )
