import argparse
import json
import random

from langchain_community.embeddings import HuggingFaceEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.llms import llm_factory
from ragas.metrics import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
from tqdm import tqdm

import config
from rag_pipeline import generate_answer
from retriever import get_retriever

CONFIGS = {
    "baseline": "bm25",     # Recuperación basada en BM25 (solo palabras clave)
    "dense": "dense",       # Recuperación con embeddings densos (semántico)
    "hybrid": "hybrid",     # Combinación de BM25 y denso (híbrido)
}


def load_qa_test():
    """
    Carga el conjunto de preguntas/respuestas de prueba desde el archivo configurado.
    
    Returns:
        list: Lista de diccionarios, cada uno con 'question' y 'answers'.
    """

    return json.loads(config.QA_TEST.read_text(encoding="utf-8"))


def sample_questions(qa_test, n, seed=42):
    """
    Toma una muestra aleatoria (con semilla fija para reproducibilidad) 
    de 'n' preguntas del conjunto de prueba.
    
    Args:
        qa_test (list): Lista de preguntas de prueba.
        n (int): Número de preguntas a muestrear.
        seed (int): Semilla para el generador aleatorio.
    
    Returns:
        list: Subconjunto aleatorio de tamaño n (o el total si hay menos).
    """

    rng = random.Random(seed)
    return rng.sample(qa_test, min(n, len(qa_test)))


def build_eval_rows(sample, mode, k=config.TOP_K):
    """
    Para cada pregunta en la muestra, recupera contexto, genera una respuesta
    y construye una fila con los datos necesarios para la evaluación RAGAS.
    
    Args:
        sample (list): Lista de preguntas (cada una con 'question' y 'answers').
        mode (str): Modo de recuperación ('bm25', 'dense' o 'hybrid').
        k (int): Número de fragmentos (chunks) a recuperar.
    
    Returns:
        list: Lista de diccionarios con las claves requeridas por RAGAS:
                - user_input: la pregunta original
                - response: la respuesta generada por el RAG pipeline
                - retrieved_contexts: lista de textos de los chunks recuperados
                - reference: la respuesta de referencia (ground truth)
    """

    retriever = get_retriever()
    rows = []
    for qa in tqdm(sample, desc=f"generando respuestas ({mode})"):
        question = qa["question"]
        reference = qa["answers"]["text"][0]
        chunks = retriever.retrieve(question, k=k, mode=mode)
        result = generate_answer(question, chunks)
        rows.append(
            {
                "user_input": question,
                "response": result["respuesta"],
                "retrieved_contexts": [c["text"] for c in chunks],
                "reference": reference,
            }
        )
    return rows


def run_ragas(rows):
    """
    Ejecuta el conjunto de métricas de RAGAS sobre las filas generadas.
    
    Args:
        rows (list): Lista de diccionarios con user_input, response, 
                        retrieved_contexts y reference.
    
    Returns:
        pandas.DataFrame: DataFrame con las puntuaciones por cada métrica.
    """

    client = config.get_llm_client()
    llm = llm_factory(model=config.QA_GEN_MODEL, provider="openai", client=client)
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBED_MODEL)

    dataset = EvaluationDataset.from_list(rows)
    result = evaluate(
        dataset,
        metrics=[Faithfulness(), AnswerRelevancy(), ContextRecall(), ContextPrecision()],
        llm=llm,
        embeddings=embeddings,
    )
    return result.to_pandas()


def main():
    """
    Función principal, proceso de evaluación comparativa.
    
    Pasos:
    1. Parsear argumentos de línea de comandos (número de preguntas, configuraciones a probar, rutas de salida).
    2. Cargar el conjunto de preguntas de prueba y muestrear 'n' preguntas.
    3. Para cada configuración (baseline, dense, hybrid):
        - Recuperar contexto y generar respuestas para las preguntas muestreadas.
        - Ejecutar RAGAS sobre esas respuestas.
        - Guardar las métricas promedio.
    4. Escribir los resultados en un archivo JSON y una tabla Markdown.
    5. Imprimir la tabla en consola.
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--n-questions", type=int, default=50)
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS.keys()), choices=list(CONFIGS.keys()))
    parser.add_argument("--results-out", default=str(config.REPORTS_DIR / "ragas_results.json"))
    parser.add_argument("--table-out", default=str(config.REPORTS_DIR / "ragas_table.md"))
    args = parser.parse_args()

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    qa_test = load_qa_test()
    sample = sample_questions(qa_test, args.n_questions)
    print(f"Evaluando {len(sample)} preguntas de qa_test.json sobre configs: {args.configs}")

    all_results = {}
    metric_cols = ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]

    for name in args.configs:
        mode = CONFIGS[name]
        print(f"\n=== Config: {name} (retriever mode={mode}) ===")
        rows = build_eval_rows(sample, mode)
        df = run_ragas(rows)
        means = {col: round(float(df[col].dropna().mean()), 4) for col in metric_cols if col in df.columns}
        all_results[name] = {"n": len(rows), **means}
        print(json.dumps(all_results[name], indent=2, ensure_ascii=False))

    with open(args.results_out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    table_lines = [
        "| Config | Retriever | n | Faithfulness | Answer Relevancy | Context Recall | Context Precision |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in args.configs:
        r = all_results[name]
        table_lines.append(
            f"| {name} | {CONFIGS[name]} | {r['n']} | {r.get('faithfulness', '-')} | "
            f"{r.get('answer_relevancy', '-')} | {r.get('context_recall', '-')} | {r.get('context_precision', '-')} |"
        )
    table_md = "\n".join(table_lines)
    with open(args.table_out, "w", encoding="utf-8") as f:
        f.write(table_md + "\n")

    print(f"\nResultados -> {args.results_out}")
    print(f"Tabla -> {args.table_out}\n")
    print(table_md)


if __name__ == "__main__":
    main()
