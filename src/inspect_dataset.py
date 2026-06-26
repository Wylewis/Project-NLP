import json
from collections import Counter

import config

# Lista de campos que se espera que tenga cada artículo del dataset.
REQUIRED_ARTICLE_FIELDS = ["id", "body", "url", "title", "date", "author", "category_label"]


def load_jsonl(path):
    """
    Lee un archivo en formato JSONL (JSON Lines) y lo convierte en una lista de diccionarios.

    Args:
        path (str): Ruta al archivo .jsonl

    Returns:
        list: Lista de diccionarios, uno por línea del archivo.
    """

    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    """
    Función principal que realiza un análisis estadístico y de calidad del dataset.

    Flujo:
    1. Carga los artículos (ARTICLES) y los chunks (CHUNKS) desde sus respectivos JSONL.
    2. Verifica qué campos obligatorios están ausentes en cada artículo (missing_fields).
    3. Calcula métricas básicas: porcentaje de artículos con fecha, porcentaje con etiquetas (tags),
        distribución de categorías (category_label) y número de chunks huérfanos (aquellos cuyo
        article_id no existe en la lista de artículos).
    4. Imprime las estadísticas en formato JSON bonito.
    5. Realiza aserciones para garantizar la integridad del dataset:
        - Número exacto de artículos (11561) y chunks (18491).
        - No debe haber chunks huérfanos.
    6. Guarda el reporte de estadísticas en un archivo JSON dentro de REPORTS_DIR.
    """

    articles = load_jsonl(config.ARTICLES)
    chunks = load_jsonl(config.CHUNKS)

    article_ids = {a["id"] for a in articles}

    missing_fields = Counter()
    for a in articles:
        for field in REQUIRED_ARTICLE_FIELDS:
            if not a.get(field):
                missing_fields[field] += 1

    with_date = sum(1 for a in articles if a.get("date"))
    with_tags = sum(1 for a in articles if a.get("tags"))

    category_dist = Counter(a.get("category_label", "?") for a in articles)

    orphan_chunks = [c for c in chunks if c.get("article_id") not in article_ids]

    stats = {
        "n_articles": len(articles),
        "n_chunks": len(chunks),
        "fields_present": REQUIRED_ARTICLE_FIELDS,                      # listado de campos que se verificaron
        "missing_fields": dict(missing_fields),                         # cuántos artículos carecen de cada campo
        "pct_with_date": round(100 * with_date / len(articles), 2),
        "pct_with_tags": round(100 * with_tags / len(articles), 2),
        "category_distribution": dict(category_dist.most_common()),     # ordenado de más a menos frecuente
        "n_orphan_chunks": len(orphan_chunks),
    }

    print(json.dumps(stats, indent=2, ensure_ascii=False))

    # Se espera que el dataset tenga exactamente 11561 artículos
    assert len(articles) == 11561, f"esperaba 11561 artículos, hay {len(articles)}"

    # Se espera que el dataset tenga exactamente 18491 chunks
    assert len(chunks) == 18491, f"esperaba 18491 chunks, hay {len(chunks)}"

    # No se permiten chunks huérfanos (todos deben referenciar a un artículo existente)
    assert len(orphan_chunks) == 0, f"hay {len(orphan_chunks)} chunks huérfanos"

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.REPORTS_DIR / "dataset_stats.json"
    out_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReporte guardado en {out_path}")


if __name__ == "__main__":
    main()
