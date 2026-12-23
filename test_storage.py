from rag_service import build_index, load_index

pages = [
    {
        "page": 1,
        "text": "LocalMind is a privacy-focused AI assistant."
    }
]

index, chunks = build_index(pages)

print("Index created successfully")

saved_index, saved_chunks = load_index()

print("Saved vectors:", saved_index.ntotal)
print("Saved chunks:", len(saved_chunks))