"""ZeroDB vector store for LlamaIndex."""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, cast

import requests

from llama_index.core.schema import BaseNode, TextNode
from llama_index.core.vector_stores.types import (
    BasePydanticVectorStore,
    MetadataFilters,
    VectorStoreQuery,
    VectorStoreQueryResult,
)


class ZeroDBVectorStore(BasePydanticVectorStore):
    """LlamaIndex VectorStore backed by ZeroDB.

    Usage::

        from llama_index.vector_stores.zerodb import ZeroDBVectorStore
        from llama_index.core import VectorStoreIndex, StorageContext

        store = ZeroDBVectorStore(
            api_key="your-zerodb-api-key",
            namespace="my-namespace",
        )
        storage_context = StorageContext.from_defaults(vector_store=store)
        index = VectorStoreIndex.from_documents(docs, storage_context=storage_context)
    """

    stores_text: bool = True
    flat_metadata: bool = True

    api_key: str
    namespace: str
    base_url: str = "https://api.ainative.studio"

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    @classmethod
    def class_name(cls) -> str:
        return "ZeroDBVectorStore"

    def add(self, nodes: List[BaseNode], **kwargs: Any) -> List[str]:
        ids = []
        for node in nodes:
            doc_id = node.node_id or str(uuid.uuid4())
            embedding = node.get_embedding()

            text_node = cast(TextNode, node)
            requests.post(
                f"{self.base_url}/api/v1/public/vectors/upsert",
                headers=self._headers(),
                json={
                    "id": doc_id,
                    "namespace": self.namespace,
                    "content": text_node.get_content(),
                    "vector": embedding,
                    "metadata": node.metadata,
                },
            ).raise_for_status()
            ids.append(doc_id)
        return ids

    def delete(self, ref_doc_id: str, **delete_kwargs: Any) -> None:
        requests.delete(
            f"{self.base_url}/api/v1/public/vectors/{ref_doc_id}",
            headers=self._headers(),
            params={"namespace": self.namespace},
        )

    def query(
        self, query: VectorStoreQuery, **kwargs: Any
    ) -> VectorStoreQueryResult:
        payload: Dict[str, Any] = {
            "namespace": self.namespace,
            "top_k": query.similarity_top_k,
        }
        if query.query_embedding:
            payload["vector"] = query.query_embedding
        elif query.query_str:
            payload["query"] = query.query_str

        resp = requests.post(
            f"{self.base_url}/api/v1/public/vectors/search",
            headers=self._headers(),
            json=payload,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])

        nodes, similarities, ids = [], [], []
        for r in results:
            node = TextNode(
                text=r.get("content", ""),
                id_=r.get("id", str(uuid.uuid4())),
                metadata=r.get("metadata", {}),
            )
            nodes.append(node)
            similarities.append(r.get("score", 0.0))
            ids.append(r.get("id", ""))

        return VectorStoreQueryResult(nodes=nodes, similarities=similarities, ids=ids)
