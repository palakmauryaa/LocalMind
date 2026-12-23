import chromadb
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "chroma_db"

client = chromadb.PersistentClient(path=str(DB_PATH))

collection = client.get_or_create_collection(
    name="localmind_documents",
    embedding_function=None
)
def store_chunks(ids, chunks, embeddings, metadata):
    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadata
    )
def retrieve_chunks(query_embedding, k=3):
    count = collection.count()

    if count == 0:
        return None

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(k, count)
    )

    return results