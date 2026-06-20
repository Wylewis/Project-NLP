import argparse
import csv
import json
import random
from collections import defaultdict

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from tqdm import tqdm

import config

VALIDATION_SAMPLE_SIZE = 300
SPLIT_RATIO = {"train": 4500 / 6000, "val": 750 / 6000, "test": 750 / 6000}

JUDGE_SYSTEM_PROMPT = """Eres un evaluador estricto de un dataset de QA extractivo de noticias \
bolivianas en español. Te paso CONTEXTO, PREGUNTA y RESPUESTA. Evaluá dos criterios:

1. "correcta": ¿la RESPUESTA contesta efectivamente la PREGUNTA, según el CONTEXTO? (1=sí, 0=no)
2. "pregunta_clara": ¿la PREGUNTA está bien formada, es clara y no ambigua, se entiende sin \
ambigüedad qué está preguntando? (1=sí, 0=no)

Sé estricto: si la respuesta es parcial, irrelevante, o la pregunta es confusa o mal formada, marcá 0.

Devolvé SOLO este JSON, sin texto adicional: {"correcta": 0_o_1, "pregunta_clara": 0_o_1}"""


def check_extractive_boundary(context, answer, answer_start):
    """Verifica que el span no corte una palabra a la mitad (límite de palabra limpio)."""
    if context[answer_start : answer_start + len(answer)] != answer:
        return False
    end = answer_start + len(answer)
    before_ok = answer_start == 0 or not context[answer_start - 1].isalnum()
    after_ok = end == len(context) or not context[end].isalnum()
    return before_ok and after_ok


@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    retry=retry_if_exception_type((json.JSONDecodeError, ValueError, KeyError)),
)
def judge_pair(client, context, question, answer):
    response = client.chat.completions.create(
        model=config.QA_GEN_MODEL,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"CONTEXTO:\n{context}\n\nPREGUNTA: {question}\n\nRESPUESTA: {answer}",
            },
        ],
        temperature=0,
    )
    text = response.choices[0].message.content.strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    verdict = json.loads(text)
    return int(bool(verdict["correcta"])), int(bool(verdict["pregunta_clara"]))


def auto_review(csv_path):
    """Revisión automatizada (LLM-as-judge + chequeo determinístico de límites de palabra).
    NO es una revisión humana real: es un proxy automatizado, documentado como tal en
    reports/qa_quality.json."""
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fieldnames = rows[0].keys()

    client = config.get_llm_client()
    for row in tqdm(rows, desc="auto-review"):
        answer_start = row["context"].find(row["answer"])
        row["extractiva"] = "1" if answer_start != -1 and check_extractive_boundary(row["context"], row["answer"], answer_start) else "0"
        try:
            correcta, pregunta_clara = judge_pair(client, row["context"], row["question"], row["answer"])
        except Exception as e:
            tqdm.write(f"[fallo judge] id={row['id']}: {e}")
            correcta, pregunta_clara = "", ""
        row["correcta"] = str(correcta)
        row["pregunta_clara"] = str(pregunta_clara)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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
        "metodo": "automatizado (LLM-as-judge mistralai/mistral-nemo para 'correcta'/'pregunta_clara'; "
        "chequeo determinístico de límites de palabra para 'extractiva'). NO es revisión humana real.",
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
    parser.add_argument("--auto-review", action="store_true", help="Completa las columnas correcta/extractiva/pregunta_clara con un proxy automatizado (LLM-as-judge), no humano")
    args = parser.parse_args()

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = config.ROOT / "notebooks" / "validacion_humana.csv"

    if args.auto_review:
        auto_review(csv_path)
        stats = compute_quality_stats(csv_path)
        (config.REPORTS_DIR / "qa_quality.json").write_text(
            json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        return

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
