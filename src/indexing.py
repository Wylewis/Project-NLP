import json
import pickle

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config


def load_chunks_ner():
    with open(config.CHUNKS_NER, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def embed_passages(model, chunks, batch_size=64):
    texts = [f"passage: {c['text']}" for c in chunks]
    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )


def embed_query(model, query):
    vec = model.encode([f"query: {query}"], convert_to_numpy=True, normalize_embeddings=True)
    return vec


def build_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))
    return index


def save_index(index, chunks, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_dir / "index.faiss"))
    mapping = [
        {
            "chunk_id": c["chunk_id"],
            "text": c["text"],
            "entities": c.get("entities", {}),
            "metadata": {
                "article_id": c["article_id"],
                "url": c["url"],
                "title": c["title"],
                "date": c["date"],
                "category": c["category"],
                "author": c["author"],
                "chunk_index": c["chunk_index"],
                "total_chunks": c["total_chunks"],
            },
        }
        for c in chunks
    ]
    with open(out_dir / "mapping.pkl", "wb") as f:
        pickle.dump(mapping, f)


def load_index(index_dir):
    index = faiss.read_index(str(index_dir / "index.faiss"))
    with open(index_dir / "mapping.pkl", "rb") as f:
        mapping = pickle.load(f)
    return index, mapping


def search(model, index, mapping, query, k=5):
    qvec = embed_query(model, query).astype(np.float32)
    scores, idxs = index.search(qvec, k)
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx == -1:
            continue
        results.append({**mapping[idx], "score": float(score)})
    return results


def main():
    chunks = load_chunks_ner()
    print(f"Chunks a embeber: {len(chunks)}")

    model = SentenceTransformer(config.EMBED_MODEL)
    embeddings = embed_passages(model, chunks)
    print(f"Embeddings: {embeddings.shape}")

    index = build_index(embeddings)
    save_index(index, chunks, config.FAISS_INDEX_DIR)
    print(f"Índice guardado en {config.FAISS_INDEX_DIR} (ntotal={index.ntotal})")

    # criterio de aceptación: índice recargable + búsqueda de prueba
    index2, mapping2 = load_index(config.FAISS_INDEX_DIR)
    results = search(model, index2, mapping2, "elecciones en Bolivia", k=5)
    print("\nBúsqueda de prueba: 'elecciones en Bolivia'")
    for r in results:
        print(f"  score={r['score']:.4f} | {r['metadata']['title']} ({r['metadata']['date']})")


if __name__ == "__main__":
    main()
