"""The baseline: top-1 similarity retrieval with ChromaDB over the same guideline text."""
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .data import GRAPH, NODES


def guideline_chunks():
    """The five node texts joined and split into chunks of 1,000 characters with an overlap of 200."""
    text = "\n\n".join(GRAPH[n]["text"] for n in NODES)
    return RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_text(text)


def top1(query_embeddings, chunk_embeddings, chunks):
    """Index of the most similar chunk (cosine) for each query."""
    import chromadb
    from chromadb.config import Settings
    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    name = "guideline"
    if name in [getattr(c, "name", c) for c in client.list_collections()]:
        client.delete_collection(name)
    collection = client.create_collection(name, metadata={"hnsw:space": "cosine"})
    collection.add(ids=[str(i) for i in range(len(chunks))], documents=chunks, embeddings=chunk_embeddings.tolist())
    return [int(r[0]) for r in collection.query(query_embeddings=query_embeddings.tolist(), n_results=1)["ids"]]
