# llama-index-vector-stores-zerodb

[LlamaIndex](https://llamaindex.ai) vector store plugin for [ZeroDB](https://ainative.studio/products/zerodb) — free embeddings and full RAG support.

## Install

```bash
pip install llama-index-vector-stores-zerodb
```

## Quick Start

```python
from llama_index.vector_stores.zerodb import ZeroDBVectorStore
from llama_index.core import VectorStoreIndex, StorageContext, SimpleDirectoryReader

# Load documents
documents = SimpleDirectoryReader("./data").load_data()

# Create ZeroDB vector store
store = ZeroDBVectorStore(
    api_key="your-zerodb-api-key",
    namespace="my-docs",
)
storage_context = StorageContext.from_defaults(vector_store=store)

# Build index
index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)

# Query
query_engine = index.as_query_engine()
response = query_engine.query("What is ZeroDB?")
print(response)
```

## License

MIT — [AINative Studio](https://ainative.studio)
