import re

import spacy
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import config
import indexing
from enrich_ner import DISABLE as SPACY_DISABLE

RRF_K = 60
DENSE_CANDIDATES = 100

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text):
    return _TOKEN_RE.findall(text.lower())


def extract_query_entities(nlp, query):
    doc = nlp(query)
    return {e.text.lower() for e in doc.ents if e.label_ in ("PER", "ORG", "LOC")}


def chunk_has_entity(chunk_entities, query_entities):
    if not query_entities:
        return False
    all_chunk_entities = {e for vals in chunk_entities.values() for e in vals}
    for qe in query_entities:
        for ce in all_chunk_entities:
            if qe == ce or qe in ce or ce in qe:
                return True
    return False


def rrf_scores(*ranked_idx_lists, k=RRF_K):
    scores = {}
    for ranked in ranked_idx_lists:
        for rank, idx in enumerate(ranked):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return scores


class Retriever:
    def __init__(self):
        self.index, self.mapping = indexing.load_index(config.FAISS_INDEX_DIR)
        self.embed_model = SentenceTransformer(config.EMBED_MODEL)
        self.nlp = spacy.load(config.SPACY_MODEL, disable=SPACY_DISABLE)

        corpus_tokens = [tokenize(c["text"]) for c in self.mapping]
        self.bm25 = BM25Okapi(corpus_tokens)

    def _bm25_ranked(self, query, n):
        scores = self.bm25.get_scores(tokenize(query))
        return list(scores.argsort()[::-1][:n])

    def _dense_ranked(self, query, n):
        qvec = indexing.embed_query(self.embed_model, query)
        _, idxs = self.index.search(qvec.astype("float32"), n)
        return [int(i) for i in idxs[0] if i != -1]

    def retrieve(self, query, k=5, mode="hybrid"):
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
    global _default_retriever
    if _default_retriever is None:
        _default_retriever = Retriever()
    return _default_retriever


def retrieve(query, k=5, mode="hybrid"):
    return get_retriever().retrieve(query, k=k, mode=mode)


def _demo_query(r, query, mode="hybrid", k=5):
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
