import argparse
import csv
import json
import random
from collections import defaultdict

import config

VALIDATION_SAMPLE_SIZE = 300
SPLIT_RATIO = {"train": 4500 / 6000, "val": 750 / 6000, "test": 750 / 6000}


def load_qa_all():
    return json.loads(config.QA_ALL.read_text(encoding="utf-8"))


def export_validation_sample(qa_all, out_path, n=VALIDATION_SAMPLE_SIZE, seed=42):
    rng = random.Random(seed)
    sample = rng.sample(qa_all, min(n, len(qa_all)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "question", "answer", "context", "correcta", "extractiva", "pregunta_clara"])
        for qa in sample:
            writer.writerow(
                [
                    qa["id"],
                    qa["question"],
                    qa["answers"]["text"][0],
                    qa["context"],
                    "",
                    "",
                    "",
                ]
            )
    return len(sample)


def compute_quality_stats(csv_path):
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    reviewed = [r for r in rows if r.get("correcta", "").strip()]
    if not reviewed:
        return {
            "status": "pendiente",
            "mensaje": f"Ningún registro de {csv_path} tiene la columna 'correcta' completada todavía.",
            "filas_totales": len(rows),
        }

    def rate(col):
        vals = [r[col].strip().lower() for r in reviewed if r.get(col, "").strip()]
        positives = sum(1 for v in vals if v in ("1", "si", "sí", "true", "x"))
        return {"n": len(vals), "tasa": round(positives / len(vals), 4) if vals else None}

    return {
        "status": "completo",
        "filas_totales": len(rows),
        "filas_revisadas": len(reviewed),
        "correcta": rate("correcta"),
        "extractiva": rate("extractiva"),
        "pregunta_clara": rate("pregunta_clara"),
    }


def split_by_article(qa_all, seed=42):
    by_article = defaultdict(list)
    for qa in qa_all:
        article_id = qa["id"].rsplit("_", 1)[0]
        by_article[article_id].append(qa)

    article_ids = list(by_article.keys())
    rng = random.Random(seed)
    rng.shuffle(article_ids)

    total = len(qa_all)
    test_target = round(total * SPLIT_RATIO["test"])
    val_target = round(total * SPLIT_RATIO["val"])

    splits = {"test": [], "val": [], "train": []}
    for article_id in article_ids:
        pairs = by_article[article_id]
        if len(splits["test"]) < test_target:
            splits["test"].extend(pairs)
        elif len(splits["val"]) < val_target:
            splits["val"].extend(pairs)
        else:
            splits["train"].extend(pairs)

    return splits


def assert_no_article_leakage(splits):
    article_sets = {
        name: {qa["id"].rsplit("_", 1)[0] for qa in qas} for name, qas in splits.items()
    }
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = article_sets[a] & article_sets[b]
        assert not overlap, f"fuga de artículos entre {a} y {b}: {overlap}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compute-quality", action="store_true", help="Solo recalcula reports/qa_quality.json a partir del CSV ya revisado")
    args = parser.parse_args()

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = config.ROOT / "notebooks" / "validacion_humana.csv"

    if args.compute_quality:
        stats = compute_quality_stats(csv_path)
        (config.REPORTS_DIR / "qa_quality.json").write_text(
            json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        return

    qa_all = load_qa_all()
    print(f"qa_all.json: {len(qa_all)} pares")

    n_exported = export_validation_sample(qa_all, csv_path)
    print(f"Muestra de validación exportada: {n_exported} filas -> {csv_path}")

    quality_stats = compute_quality_stats(csv_path)
    (config.REPORTS_DIR / "qa_quality.json").write_text(
        json.dumps(quality_stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"reports/qa_quality.json: {quality_stats['status']}")

    splits = split_by_article(qa_all)
    assert_no_article_leakage(splits)

    config.QA_TRAIN.write_text(json.dumps(splits["train"], indent=2, ensure_ascii=False), encoding="utf-8")
    config.QA_VAL.write_text(json.dumps(splits["val"], indent=2, ensure_ascii=False), encoding="utf-8")
    config.QA_TEST.write_text(json.dumps(splits["test"], indent=2, ensure_ascii=False), encoding="utf-8")

    sizes = {k: len(v) for k, v in splits.items()}
    print(f"Splits -> train={sizes['train']} val={sizes['val']} test={sizes['test']} (total={sum(sizes.values())})")
    print("Sin solapamiento de artículos entre splits: OK")


if __name__ == "__main__":
    main()
