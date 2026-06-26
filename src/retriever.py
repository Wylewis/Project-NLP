import re

import spacy
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import config
import indexing

RRF_K = 60                  # Parámetro K para suavizar el ranking (usado en 1/(k+rank))
DENSE_CANDIDATES = 100      # Número de candidatos a recuperar con el índice denso antes de fusionar

# Expresión regular para tokenización: captura palabras (letras/números) en cualquier idioma
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text):
    """
    Tokeniza un texto extrayendo todas las palabras (alfanuméricas) y convirtiendo a minúsculas.
    Esta tokenización se usa tanto para BM25 como para la extracción de entidades.

    Args:
        text (str): Texto a tokenizar.

    Returns:
        list[str]: Lista de tokens en minúscula.
    """

    return _TOKEN_RE.findall(text.lower())


def extract_query_entities(nlp, query):
    """
    Extrae entidades nombradas de tipo PER (persona), ORG (organización) y LOC (ubicación)
    de la consulta usando spaCy.

    Args:
        nlp: Pipeline de spaCy cargado.
        query (str): Consulta del usuario.

    Returns:
        set[str]: Conjunto de textos de entidades en minúscula.
    """

    doc = nlp(query)
    return {e.text.lower() for e in doc.ents if e.label_ in ("PER", "ORG", "LOC")}


def chunk_has_entity(chunk_entities, query_entities):
    """
    Determina si algún chunk (fragmento de texto) contiene alguna de las entidades
    de la consulta. La comparación es flexible: igualdad exacta o subcadena (una dentro de otra).

    Args:
        chunk_entities (dict): Diccionario con claves PER, ORG, LOC y listas de entidades del chunk.
        query_entities (set): Conjunto de entidades extraídas de la consulta.

    Returns:
        bool: True si el chunk tiene al menos una entidad de la consulta, False en caso contrario.
    """

    if not query_entities:
        return False
    
    # Aplanamos todas las entidades del chunk (PER + ORG + LOC) en un solo conjunto
    all_chunk_entities = {e for vals in chunk_entities.values() for e in vals}
    for qe in query_entities:
        for ce in all_chunk_entities:
            if qe == ce or qe in ce or ce in qe:
                return True
    return False


def rrf_scores(*ranked_idx_lists, k=RRF_K):
    """
    Calcula los puntajes de Reciprocal Rank Fusion (RRF) a partir de múltiples listas
    de índices rankeados (cada lista es un orden de relevancia de mayor a menor).

    La fórmula: score = sum( 1 / (k + rank + 1) ) para cada lista donde aparece el ítem.

    Args:
        *ranked_idx_lists: Listas de índices (enteros) en orden de ranking (primero el más relevante).
        k (int): Parámetro de suavizado (por defecto RRF_K).

    Returns:
        dict[int, float]: Diccionario con índice -> puntaje RRF acumulado.
    """

    scores = {}
    for ranked in ranked_idx_lists:
        for rank, idx in enumerate(ranked):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return scores


class Retriever:
    """
    Clase que encapsula el sistema de recuperación híbrido:
        - Índice denso (FAISS) con embeddings de SentenceTransformer.
        - Índice BM25 (basado en tokenización).
        - Fusión mediante RRF y boost por entidades.
    """
    def __init__(self):
        self.index, self.mapping = indexing.load_index(config.FAISS_INDEX_DIR)
        self.embed_model = SentenceTransformer(config.EMBED_MODEL)
        self.nlp = spacy.load(config.SPACY_MODEL, disable=config.SPACY_DISABLE)

        corpus_tokens = [tokenize(c["text"]) for c in self.mapping]
        self.bm25 = BM25Okapi(corpus_tokens)

    def _bm25_ranked(self, query, n):
        """
        Recupera los top-n índices usando BM25 (puntuación de coincidencia de términos).

        Args:
            query (str): Consulta del usuario.
            n (int): Número de resultados a devolver.

        Returns:
            list[int]: Lista de índices de los chunks más relevantes según BM25.
        """

        scores = self.bm25.get_scores(tokenize(query))
        return list(scores.argsort()[::-1][:n])

    def _dense_ranked(self, query, n):
        """
        Recupera los top-n índices usando búsqueda por similitud coseno en el espacio
        de embeddings (índice FAISS con producto interno normalizado).

        Args:
            query (str): Consulta del usuario.
            n (int): Número de resultados a devolver.

        Returns:
            list[int]: Lista de índices de los chunks más similares según el embedding.
        """

        qvec = indexing.embed_query(self.embed_model, query)
        _, idxs = self.index.search(qvec.astype("float32"), n)
        return [int(i) for i in idxs[0] if i != -1]

    def retrieve(self, query, k=5, mode="hybrid"):
        """
        Método principal de recuperación. Soporta tres modos:
            - "bm25": solo BM25.
            - "dense": solo denso.
            - "hybrid": fusión RRF de ambos.

        Además, aplica un boost a los chunks que contienen entidades de la consulta
        (para favorecer resultados con coincidencia de entidades).

        Args:
            query (str): Consulta del usuario.
            k (int): Número de resultados finales a devolver.
            mode (str): Modo de recuperación ("bm25", "dense", "hybrid").

        Returns:
            list[dict]: Lista de hasta k chunks, cada uno con los campos del mapeo
                        más 'score' (puntaje final) y 'entity_boosted' (booleano).
        """

        n_candidates = max(k, DENSE_CANDIDATES)

        if mode == "bm25":
            fused = rrf_scores(self._bm25_ranked(query, n_candidates))
        elif mode == "dense":
            fused = rrf_scores(self._dense_ranked(query, n_candidates))
        elif mode == "hybrid":
            fused = rrf_scores(
                self._bm25_ranked(query, n_candidates),
                self._dense_ranked(query, n_candidates),
            )
        else:
            raise ValueError(f"mode desconocido: {mode}")

        query_entities = extract_query_entities(self.nlp, query)
        ENTITY_BOOST = 1.0
        for idx in fused:
            if chunk_has_entity(self.mapping[idx]["entities"], query_entities):
                fused[idx] += ENTITY_BOOST

        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [
            {**self.mapping[idx], "score": round(score, 4), "entity_boosted": score >= ENTITY_BOOST}
            for idx, score in ranked
        ]


_default_retriever = None


def get_retriever():
    """
    Devuelve la instancia singleton del Retriever. La primera vez que se llama,
    se construye (lo que implica cargar modelos e índices en memoria).

    Returns:
        Retriever: Instancia única del retriever.
    """

    global _default_retriever
    if _default_retriever is None:
        _default_retriever = Retriever()
    return _default_retriever


def retrieve(query, k=5, mode="hybrid"):
    """
    Función de conveniencia para recuperar documentos sin necesidad de instanciar
    el retriever manualmente.

    Args:
        query (str): Consulta.
        k (int): Número de resultados.
        mode (str): Modo de recuperación.

    Returns:
        list[dict]: Lista de chunks recuperados (misma estructura que Retriever.retrieve).
    """

    return get_retriever().retrieve(query, k=k, mode=mode)


def _demo_query(r, query, mode="hybrid", k=5):
    """
    Función interna de demostración: imprime las entidades detectadas y los resultados
    de la recuperación para una consulta dada.

    Args:
        r (Retriever): Instancia del retriever.
        query (str): Consulta de prueba.
        mode (str): Modo de recuperación.
        k (int): Número de resultados.
    """
    
    entities = extract_query_entities(r.nlp, query)
    print(f"=== '{query}' (mode={mode}) | entidades detectadas: {entities or '{}'} ===")
    for res in r.retrieve(query, k=k, mode=mode):
        print(f"  score={res['score']:.4f} boost={res['entity_boosted']} | {res['metadata']['title']}")
    print()


if __name__ == "__main__":
    r = get_retriever()

    _demo_query(r, "fútbol boliviano torneo clausura", mode="hybrid")
    _demo_query(r, "elecciones en Bolivia", mode="hybrid")
    _demo_query(r, "Evo Morales", mode="hybrid")
    _demo_query(r, "Evo Morales", mode="bm25")
    _demo_query(r, "Evo Morales", mode="dense")
