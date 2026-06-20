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
    "baseline": "bm25",
    "dense": "dense",
    "hybrid": "hybrid",
}


def load_qa_test():
    return json.loads(config.QA_TEST.read_text(encoding="utf-8"))


def sample_questions(qa_test, n, seed=42):
    rng = random.Random(seed)
    return rng.sample(qa_test, min(n, len(qa_test)))


def build_eval_rows(sample, mode, k=config.TOP_K):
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
