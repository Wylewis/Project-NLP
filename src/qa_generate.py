import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from tqdm import tqdm

import config
from text_utils import find_literal_answer # función auxiliar que busca una respuesta en el texto

SYSTEM_PROMPT = """Eres un anotador de datasets de QA extractivo (estilo SQuAD) para periodismo boliviano.

Generá EXACTAMENTE 3 preguntas en español sobre el artículo que te paso.

Reglas estrictas para las respuestas:
1. Cada respuesta debe ser una subcadena copiada CARÁCTER POR CARÁCTER del artículo: mismas
   mayúsculas/minúsculas, mismos acentos, mismas abreviaturas y puntuación. No reformules, no
   resumas, no combines palabras de distintas frases, no agregues ni quites palabras.
2. Preferí respuestas cortas y concretas (un nombre, una fecha, una cifra, un cargo, una frase
   corta de una sola oración), nunca un resumen ni un párrafo completo.
3. Si no encontrás una respuesta que cumpla la regla 1, no inventes esa pregunta: elegí otro dato
   del artículo que sí puedas copiar literal.

Devuelve SOLO un JSON válido, sin markdown ni texto adicional, con este formato exacto:
[{"question": "...", "answer": "..."}, {"question": "...", "answer": "..."}, {"question": "...", "answer": "..."}]"""


def load_jsonl(path):
    """
    Lee un archivo JSONL y devuelve una lista de diccionarios.

    Args:
        path (Path): Ruta al archivo .jsonl

    Returns:
        list: Lista de objetos (diccionarios) del archivo.
    """

    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def stratified_sample(articles, n, seed=42):
    """
    Realiza un muestreo estratificado por categoría (category_label) de los artículos.
    Mantiene la proporción de cada categoría en la muestra, redondeando para obtener
    exactamente `n` elementos.

    Args:
        articles (list): Lista de artículos (cada uno con 'category_label').
        n (int): Número total de artículos a muestrear.
        seed (int): Semilla para reproducibilidad.

    Returns:
        list: Lista de artículos seleccionados (mezclados aleatoriamente).
    """

    by_cat = defaultdict(list)
    for a in articles:
        by_cat[a["category_label"]].append(a)

    total = len(articles)
    n = min(n, total)
    raw = {c: len(items) / total * n for c, items in by_cat.items()}
    counts = {c: int(raw[c]) for c in by_cat}
    deficit = n - sum(counts.values())
    by_fraction = sorted(by_cat, key=lambda c: raw[c] - counts[c], reverse=True)
    for c in by_fraction[:deficit]:
        counts[c] += 1

    rng = random.Random(seed)
    sample = []
    for c, items in by_cat.items():
        k = min(counts.get(c, 0), len(items))
        sample.extend(rng.sample(items, k))
    rng.shuffle(sample)
    return sample

# Decorador de reintentos para llamadas a la API del LLM
@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, min=2, max=60))
def call_llm(client, body):
    """
    Llama al LLM (modelo de chat) para generar preguntas y respuestas a partir del cuerpo del artículo.
    Se reintenta hasta 5 veces con espera exponencial (2s, 4s, 8s, ... hasta 60s) ante fallos transitorios.

    Args:
        client: Cliente de OpenAI (u otro compatible).
        body (str): Texto del artículo.

    Returns:
        str: Respuesta cruda del LLM (contenido de texto).
    """

    response = client.chat.completions.create(
        model=config.QA_GEN_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT}, # prompt del sistema (definido en config)
            {"role": "user", "content": body},
        ],
        temperature=0.3, # baja temperatura para reducir variabilidad
    )
    return response.choices[0].message.content


def parse_pairs(raw_content):
    """
    Extrae y parsea una lista JSON del contenido generado por el LLM.
    Maneja casos donde el LLM envuelve la respuesta en bloques de código (```json ... ```)
    o donde hay texto adicional alrededor.

    Args:
        raw_content (str): Salida cruda del LLM.

    Returns:
        list: Lista de pares (diccionarios con 'question' y 'answer').

    Raises:
        ValueError: Si la respuesta no es una lista JSON válida.
    """

    text = raw_content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    pairs = json.loads(text)
    if not isinstance(pairs, list):
        raise ValueError("respuesta no es una lista JSON")
    return pairs

# Decorador de reintentos específico para errores de parseo (JSON o ValueError)
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type((json.JSONDecodeError, ValueError)),
)
def generate_pairs(client, body):
    """
    Genera pares de pregunta-respuesta llamando al LLM y parseando la salida.
    Reintenta hasta 3 veces si el parseo falla (porque el LLM no devolvió JSON válido).

    Args:
        client: Cliente del LLM.
        body (str): Texto del artículo.

    Returns:
        list: Lista de pares (diccionarios con 'question' y 'answer').
    """

    content = call_llm(client, body)
    return parse_pairs(content)


def load_done_article_ids(ndjson_path):
    """
    Carga los IDs de artículos ya procesados desde el archivo de salida (ndjson).
    Sirve para reanudar la generación sin perder progreso.

    Args:
        ndjson_path (Path): Ruta al archivo ndjson de salida.

    Returns:
        set: Conjunto de IDs de artículos que ya tienen pares generados.
    """

    if not ndjson_path.exists():
        return set()
    done = set()
    with open(ndjson_path, encoding="utf-8") as f:
        for line in f:
            done.add(json.loads(line)["article_id"])
    return done


def build_squad(ndjson_path):
    """
    Convierte el archivo ndjson (con pares QA) al formato SQuAD 2.0 (similar al de Hugging Face).
    Cada ejemplo tiene 'id', 'context', 'question' y 'answers' (con 'text' y 'answer_start').

    Args:
        ndjson_path (Path): Ruta al archivo con filas QA.

    Returns:
        list: Lista de ejemplos en formato SQuAD.
    """

    squad = []
    with open(ndjson_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            squad.append(
                {
                    "id": row["qa_id"],
                    "context": row["context"],
                    "question": row["question"],
                    "answers": {
                        "text": [row["answer"]],
                        "answer_start": [row["answer_start"]],
                    },
                }
            )
    return squad


def repair_boundaries(ndjson_path):
    """Re-aplica find_literal_answer (con snap a límites de palabra) sobre pares ya
    generados, sin volver a llamar al LLM. Corrige casos como 'el 22 de marzo' dentro
    de 'del 22 de marzo' (faltaba la 'd') o '7' dentro de '78'."""
    rows = [json.loads(line) for line in open(ndjson_path, encoding="utf-8")]
    fixed = 0
    repaired_rows = []
    for row in rows:
        start, literal = find_literal_answer(row["context"], row["answer"])
        if start == -1:
            tqdm.write(f"[descartado en reparación] qa_id={row['qa_id']}: ya no se encuentra el answer")
            continue
        if literal != row["answer"] or start != row["answer_start"]:
            fixed += 1
        row["answer"] = literal
        row["answer_start"] = start
        repaired_rows.append(row)

    with open(ndjson_path, "w", encoding="utf-8") as out:
        for row in repaired_rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Reparados: {fixed} / {len(rows)} filas (límites de palabra). Descartados: {len(rows) - len(repaired_rows)}.")


def main():
    """
    Función principal que orquesta la generación del dataset QA.

    Flujo:
    1. Parsea argumentos de línea de comandos:
        - --n-articles: número de artículos a muestrear (muestreo estratificado).
        - --pairs-per-article: cuántos pares generar por artículo (se usa en el prompt del sistema).
        - --ndjson-out: archivo de salida intermedio (ndjson).
        - --final-out: archivo final en formato SQuAD (JSON).
        - --stats-out: archivo de estadísticas (JSON).
        - --repair-boundaries: modo reparación (sin LLM) para corregir límites de palabras.
    2. Si se activa --repair-boundaries:
        - Llama a repair_boundaries para corregir los pares existentes.
        - Reconstruye el archivo SQuAD final y actualiza estadísticas.
        - Termina.
    3. Si no, carga los artículos, aplica muestreo estratificado.
    4. Carga los IDs ya procesados para reanudar.
    5. Para cada artículo pendiente:
        - Llama al LLM (con reintentos) para generar pares.
        - Valida cada par: pregunta y respuesta no vacías, y que la respuesta se encuentre en el contexto
            (usando find_literal_answer, que maneja límites de palabras).
        - Guarda los pares válidos en el ndjson.
    6. Al finalizar, convierte el ndjson a formato SQuAD, calcula estadísticas (distribución por categoría)
        y guarda todo.
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--n-articles", type=int, default=config.QA_SAMPLE_ARTICLES)
    parser.add_argument("--pairs-per-article", type=int, default=config.QA_PAIRS_PER_ARTICLE)
    parser.add_argument("--ndjson-out", type=Path, default=config.DATA_DIR / "qa_all.ndjson")
    parser.add_argument("--final-out", type=Path, default=config.QA_ALL)
    parser.add_argument("--stats-out", type=Path, default=config.REPORTS_DIR / "qa_gen_stats.json")
    parser.add_argument("--repair-boundaries", action="store_true", help="Repara pares ya generados (sin llamar al LLM) y regenera qa_all.json + stats")
    args = parser.parse_args()

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.repair_boundaries:
        repair_boundaries(args.ndjson_out)
        squad = build_squad(args.ndjson_out)
        args.final_out.write_text(json.dumps(squad, indent=2, ensure_ascii=False), encoding="utf-8")
        pairs_per_category = Counter()
        for row_line in open(args.ndjson_out, encoding="utf-8"):
            pairs_per_category[json.loads(row_line)["category_label"]] += 1
        stats = json.loads(args.stats_out.read_text(encoding="utf-8")) if args.stats_out.exists() else {}
        stats["pairs_total_accepted"] = len(squad)
        stats["pairs_per_category"] = dict(pairs_per_category.most_common())
        args.stats_out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSQuAD final -> {args.final_out}")
        return

    articles = load_jsonl(config.ARTICLES)
    sample = stratified_sample(articles, args.n_articles)

    done_ids = load_done_article_ids(args.ndjson_out)
    todo = [a for a in sample if a["id"] not in done_ids]
    print(f"Muestra: {len(sample)} artículos | ya procesados: {len(done_ids)} | pendientes: {len(todo)}")

    client = config.get_llm_client()
    generated = 0
    discarded = 0
    failed_articles = 0

    with open(args.ndjson_out, "a", encoding="utf-8") as out:
        for article in tqdm(todo, desc="QA gen"):
            body = article["body"]
            try:
                pairs = generate_pairs(client, body)
            except Exception as e:
                failed_articles += 1
                tqdm.write(f"[fallo] article_id={article['id']}: {e}")
                continue

            for i, pair in enumerate(pairs):
                question = pair.get("question", "").strip()
                answer = pair.get("answer", "").strip()
                if not question or not answer:
                    discarded += 1
                    continue
                start, literal_answer = find_literal_answer(body, answer)
                if start == -1:
                    discarded += 1
                    continue
                generated += 1
                row = {
                    "qa_id": f"{article['id']}_{i}",
                    "article_id": article["id"],
                    "category_label": article["category_label"],
                    "context": body,
                    "question": question,
                    "answer": literal_answer,
                    "answer_start": start,
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()

    squad = build_squad(args.ndjson_out)
    args.final_out.write_text(json.dumps(squad, indent=2, ensure_ascii=False), encoding="utf-8")

    pairs_per_category = Counter()
    for row_line in open(args.ndjson_out, encoding="utf-8"):
        pairs_per_category[json.loads(row_line)["category_label"]] += 1

    stats = {
        "articles_sampled": len(sample),
        "articles_failed": failed_articles,
        "pairs_generated": generated,
        "pairs_discarded_non_extractive": discarded,
        "pairs_total_accepted": len(squad),
        "pairs_per_category": dict(pairs_per_category.most_common()),
    }
    args.stats_out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\nSQuAD final -> {args.final_out}")
    print(f"Stats -> {args.stats_out}")


if __name__ == "__main__":
    main()
