import json
import pickle

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config


def load_chunks_ner():
    """
    Carga los chunks enriquecidos con entidades desde el archivo JSONL 
    generado en el paso anterior (NER).
    
    Returns:
        list: Lista de diccionarios, cada uno representa un chunk con 
                su texto, entidades, metadatos, etc.
    """

    with open(config.CHUNKS_NER, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def embed_passages(model, chunks, batch_size=64):
    """
    Genera embeddings para los textos de los chunks usando el modelo 
    SentenceTransformer, con el prefijo "passage: ".
    
    Args:
        model (SentenceTransformer): Modelo de embeddings cargado.
        chunks (list): Lista de diccionarios con la clave 'text'.
        batch_size (int): Tamaño de lote para el encode.
        
    Returns:
        np.ndarray: Matriz de embeddings de forma (n_chunks, dim_embedding).
                    Los vectores están normalizados (norma L2 = 1) para 
                    permitir búsqueda por similitud coseno mediante producto escalar.
    """

    texts = [f"passage: {c['text']}" for c in chunks]
    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )


def embed_query(model, query):
    """
    Genera el embedding para una consulta (query), también con el prefijo 
    "query: " para mantener consistencia con el entrenamiento del modelo.
    
    Args:
        model (SentenceTransformer): Modelo de embeddings.
        query (str): Texto de la pregunta o búsqueda.
        
    Returns:
        np.ndarray: Vector de embedding normalizado, de forma (1, dim).
    """

    vec = model.encode([f"query: {query}"], convert_to_numpy=True, normalize_embeddings=True)
    return vec


def build_index(embeddings):
    """
    Construye un índice FAISS de tipo IndexFlatIP (producto escalar interno).
    Como los vectores están normalizados, el producto escalar es equivalente 
    a la similitud coseno.
    
    Args:
        embeddings (np.ndarray): Matriz de embeddings de los pasajes.
        
    Returns:
        faiss.Index: Índice FAISS listo para buscar.
    """

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))
    return index


def save_index(index, chunks, out_dir):
    """
    Guarda el índice FAISS en un archivo .faiss y el mapeo de metadatos 
    de los chunks en un archivo .pkl (pickle) para poder recuperar la 
    información asociada a cada vector.
    
    Args:
        index (faiss.Index): Índice construido.
        chunks (list): Lista de diccionarios con la información de cada chunk.
        out_dir (pathlib.Path): Directorio donde se almacenarán los archivos.
    """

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
    """
    Carga un índice FAISS y su mapeo asociado desde un directorio.
    
    Args:
        index_dir (pathlib.Path): Directorio que contiene index.faiss y mapping.pkl.
        
    Returns:
        tuple: (index, mapping) donde index es el objeto FAISS y mapping es 
                la lista de diccionarios con los metadatos de cada chunk.
    """

    index = faiss.read_index(str(index_dir / "index.faiss"))
    with open(index_dir / "mapping.pkl", "rb") as f:
        mapping = pickle.load(f)
    return index, mapping


def search(model, index, mapping, query, k=5):
    """
    Realiza una búsqueda por similitud coseno (producto escalar) sobre el índice.
    
    Args:
        model (SentenceTransformer): Modelo para embedizar la consulta.
        index (faiss.Index): Índice FAISS ya cargado.
        mapping (list): Mapeo con los metadatos de los chunks.
        query (str): Texto de la consulta.
        k (int): Número de resultados a recuperar.
        
    Returns:
        list: Lista de diccionarios, cada uno con la información del chunk 
            recuperado y su puntuación de similitud (score).
    """

    qvec = embed_query(model, query).astype(np.float32)
    scores, idxs = index.search(qvec, k)
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx == -1:
            continue
        results.append({**mapping[idx], "score": float(score)})
    return results


def main():
    """
    Función principal, proceso de construcción del índice FAISS:
    1. Carga los chunks con entidades (desde JSONL).
    2. Carga el modelo SentenceTransformer definido en config.
    3. Genera embeddings para todos los chunks (con prefijo "passage: ").
    4. Construye el índice FAISS y lo guarda junto con el mapeo.
    5. Realiza una prueba de carga y búsqueda con una consulta de ejemplo
        para verificar que todo funciona correctamente.
    """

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
