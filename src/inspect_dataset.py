import json
from collections import Counter

import config

REQUIRED_ARTICLE_FIELDS = ["id", "body", "url", "title", "date", "author", "category_label"]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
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
        "fields_present": REQUIRED_ARTICLE_FIELDS,
        "missing_fields": dict(missing_fields),
        "pct_with_date": round(100 * with_date / len(articles), 2),
        "pct_with_tags": round(100 * with_tags / len(articles), 2),
        "category_distribution": dict(category_dist.most_common()),
        "n_orphan_chunks": len(orphan_chunks),
    }

    print(json.dumps(stats, indent=2, ensure_ascii=False))

    assert len(articles) == 11561, f"esperaba 11561 artículos, hay {len(articles)}"
    assert len(chunks) == 18491, f"esperaba 18491 chunks, hay {len(chunks)}"
    assert len(orphan_chunks) == 0, f"hay {len(orphan_chunks)} chunks huérfanos"

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.REPORTS_DIR / "dataset_stats.json"
    out_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReporte guardado en {out_path}")


if __name__ == "__main__":
    main()
