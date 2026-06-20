# El Deber NLP Suite — QA + RAG sobre noticias bolivianas

Proyecto académico de NLP: dataset QA extractivo sintético + pipeline RAG
(retriever híbrido BM25+FAISS con filtro de entidades NER) sobre un corpus de
~11 500 artículos de noticias bolivianas de El Deber.

> **Uso restringido.** El corpus original (`eldeber-dataset/`) es propiedad de
> El Deber y se distribuye únicamente con fines académicos — **no
> redistribuir públicamente**. Por eso no está versionado en este repo (ver
> `.gitignore`) y cualquier dataset/modelo derivado que se publique debe
> quedar **privado/gated**. Ver detalle en `PLANNING.md` (sección FASE 8).

## Estructura

```
eldeber-dataset/    Corpus original (no versionado salvo README.md y samples/)
data/               Artefactos generados (NER, QA, índice FAISS, splits) — no versionados
reports/            Métricas y tablas de cada fase (versionados, livianos)
src/                Scripts de cada fase
app.py              Demo Gradio
notebooks/          Validación humana (CSV)
```

## Setup

Requiere [`uv`](https://docs.astral.sh/uv/) y el corpus `eldeber-dataset/`
(no incluido en el repo — pedirlo aparte).

```bash
uv sync
uv run python -m spacy download es_core_news_lg
cp .env.example .env   # completar OPENROUTER_API_KEY (ver más abajo)
```

### Variables de entorno (`.env`)

| Variable | Descripción |
|---|---|
| `OPENROUTER_API_KEY` | Key de [OpenRouter](https://openrouter.ai) (genera QA y respuestas RAG vía `mistralai/mistral-nemo`) |
| `LLM_PROVIDER` | `openrouter` (default) o `ollama` (fallback local, gratis, requiere `ollama` instalado) |
| `QA_GEN_MODEL` / `RAG_GEN_MODEL` | Modelo a usar en OpenRouter (default `mistralai/mistral-nemo`) |
| `GEN_MODEL_OLLAMA` | Modelo local de Ollama si `LLM_PROVIDER=ollama` (default `llama3.1:8b`) |

## Reproducir el pipeline (en orden — cada fase depende de la anterior)

```bash
uv run python src/inspect_dataset.py          # FASE 0 — verifica el dataset
uv run python src/enrich_ner.py               # FASE 1 — NER sobre los chunks (~13 min CPU)
uv run python src/qa_generate.py              # FASE 2 — genera ~5000 pares QA (llamadas LLM, horas)
uv run python src/qa_validate_split.py        # FASE 3 — splits train/val/test + muestra de validación
uv run python src/indexing.py                 # FASE 4 — embeddings + índice FAISS (GPU recomendada)
uv run python src/retriever.py                # FASE 5 — demo del retriever híbrido
uv run python src/rag_pipeline.py             # FASE 6 — demo del pipeline RAG con citación
uv run python src/evaluate_ragas.py --n-questions 20   # FASE 7 — evaluación RAGAS (3 configs)
uv run python app.py                          # Demo Gradio (http://localhost:7860)
```

`src/qa_generate.py` y `src/evaluate_ragas.py` hacen llamadas reales a LLM
(costo y tiempo no triviales) — ver `--n-articles`/`--n-questions` para correr
con muestras chicas antes de escalar.

## Preparar el dataset para Hugging Face (sin subirlo)

```bash
uv run python src/prepare_hf_dataset.py
```

Genera `data/hf_dataset/` (formato `datasets.DatasetDict`) + tarjeta del
dataset. El script imprime el comando exacto de `push_to_hub(..., private=True)`
para subirlo manualmente con tu propio `HF_TOKEN` cuando quieras publicarlo.

## Resultados

Ver `PLANNING.md` para el detalle de cada fase y `reports/` para las métricas
reales (estadísticas del dataset, calidad del QA generado, tabla comparativa
RAGAS de los 3 retrievers).
