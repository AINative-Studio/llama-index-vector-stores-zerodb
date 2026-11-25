"""Tests for ZeroDBVectorStore. Refs #9827.

Covers the real instantiation bug reported in core#9827: the published
0.1.0 package raised

    TypeError: Can't instantiate abstract class ZeroDBVectorStore without
    an implementation for abstract method 'client'

because llama_index.core.vector_stores.types.BasePydanticVectorStore
declares `client` as a required abstract property, and ZeroDBVectorStore
never implemented it (only add/delete/query were implemented).
"""

import httpx
import pytest

from llama_index_zerodb import ZeroDBVectorStore
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.types import VectorStoreQuery


def make_store(**overrides) -> ZeroDBVectorStore:
    kwargs = {
        "api_key": "test-api-key",
        "project_id": "test-project-id",
    }
    kwargs.update(overrides)
    return ZeroDBVectorStore(**kwargs)


class TestInstantiation:
    """Reproduces the exact quickstart from the package README/issue."""

    def test_instantiates_per_documented_quickstart(self):
        """This is the exact call from the README quickstart and the bug
        report. Before the fix this raised TypeError: Can't instantiate
        abstract class ZeroDBVectorStore without an implementation for
        abstract method 'client'.
        """
        vector_store = ZeroDBVectorStore(
            api_key="your-api-key",
            project_id="your-project-id",
        )
        assert vector_store is not None

    def test_stores_text_and_flat_metadata_defaults(self):
        store = make_store()
        assert store.stores_text is True
        assert store.flat_metadata is True


class TestClientProperty:
    """The actual missing abstract member that broke instantiation."""

    def test_client_property_exists_and_is_not_abstract(self):
        store = make_store()
        # Accessing .client must not raise — this is what the abstract
        # method machinery blocked before the fix even existed.
        assert store.client is not None

    def test_client_property_returns_httpx_client(self):
        store = make_store()
        assert isinstance(store.client, httpx.Client)

    def test_client_property_matches_internal_get_client(self):
        store = make_store()
        assert store.client is store._get_client()

    def test_client_property_reuses_open_client(self):
        store = make_store()
        first = store.client
        second = store.client
        assert first is second

    def test_client_property_recreates_closed_client(self):
        store = make_store()
        first = store.client
        first.close()
        second = store.client
        assert second is not first
        assert not second.is_closed


class TestAddAndQuery:
    """Basic add/query operations against a mocked ZeroDB backend,
    matching this repo's existing mock-httpx test convention."""

    def test_add_posts_embed_and_store_and_returns_ids(self, monkeypatch):
        store = make_store()

        captured = {}

        def fake_post(self, url, json=None, **kwargs):
            captured["url"] = url
            captured["json"] = json
            request = httpx.Request("POST", "https://api.ainative.studio" + url)
            return httpx.Response(
                200,
                json={"vector_ids": ["vec-1", "vec-2"]},
                request=request,
            )

        monkeypatch.setattr(httpx.Client, "post", fake_post)

        nodes = [
            TextNode(text="ZeroDB is an AI-native vector database", id_="n1"),
            TextNode(text="Semantic search finds meaning, not keywords", id_="n2"),
        ]
        ids = store.add(nodes)

        assert ids == ["vec-1", "vec-2"]
        assert captured["url"] == "/api/v1/projects/test-project-id/embeddings/embed-and-store"
        assert captured["json"]["texts"] == [
            "ZeroDB is an AI-native vector database",
            "Semantic search finds meaning, not keywords",
        ]
        assert captured["json"]["namespace"] == "default"

    def test_query_posts_search_and_returns_nodes(self, monkeypatch):
        store = make_store()

        def fake_post(self, url, json=None, **kwargs):
            request = httpx.Request("POST", "https://api.ainative.studio" + url)
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "vec-1",
                            "document": "ZeroDB is an AI-native vector database",
                            "metadata": {"node_id": "n1"},
                            "similarity": 0.92,
                        }
                    ]
                },
                request=request,
            )

        monkeypatch.setattr(httpx.Client, "post", fake_post)

        result = store.query(VectorStoreQuery(query_str="What is ZeroDB?", similarity_top_k=5))

        assert len(result.nodes) == 1
        assert result.nodes[0].get_content() == "ZeroDB is an AI-native vector database"
        assert result.similarities == [0.92]
        assert result.ids == ["vec-1"]

    def test_query_with_only_embedding_returns_empty(self):
        """No query text but an embedding is provided: the store takes the
        early-return branch (server-side embedding generation only, not
        part of the #9827 scope) instead of calling the backend."""
        store = make_store()
        result = store.query(
            VectorStoreQuery(query_str=None, query_embedding=[0.1, 0.2, 0.3])
        )
        assert result.nodes == []
        assert result.similarities == []
        assert result.ids == []
