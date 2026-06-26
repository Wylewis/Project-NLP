# El Deber NLP Suite — QA + RAG

Proyecto académico de NLP sobre un corpus de **11 561 artículos de noticias
bolivianas de El Deber (2020–2026)**. Construye un dataset QA extractivo
sintético en formato SQuAD y un pipeline RAG con retriever híbrido
(BM25 + FAISS + NER) y generación con citación de fuentes.

- **Demo desplegada:** https://huggingface.co/spaces/LewisZel/eldeber-nlp-demo (privado)
- **Dataset QA en HF:** https://huggingface.co/datasets/LewisZel/eldeber-qa (privado)
- **Repo GitHub:** https://github.com/Wylewis/Project-NLP (privado)

> **Uso restringido.** El corpus es propiedad de El Deber y se usa únicamente
> con fines académicos. El repo es privado — no redistribuir públicamente.

---

## Estructura del proyecto

```
NLP/
├── eldeber-dataset/
│   ├── eldeber_dataset.jsonl     # 11 561 artículos (id, title, body, date, author, category, tags)
│   ├── eldeber_dataset.csv       # mismos artículos en formato tabular
│   ├── eldeber_chunks.jsonl      # 18 491 chunks ~500 palabras con overlap 100
│   ├── samples/                  # primeras 5 filas de cada archivo
│   └── README.md                 # licencia y restricciones del corpus
│
├── data/
│   ├── chunks_ner.jsonl          # chunks + entidades PER/ORG/LOC (salida FASE 1)
│   ├── qa_all.json               # 5 175 pares QA formato SQuAD (salida FASE 2)
│   ├── qa_all.ndjson             # checkpoint incremental de generación QA
│   ├── qa_train.json             # 3 880 pares — entrenamiento
│   ├── qa_val.json               # 647 pares  — validación
│   ├── qa_test.json              # 648 pares  — benchmark RAG
│   └── faiss_index/
│       ├── index.faiss           # índice vectorial FAISS (18 491 embeddings)
│       └── mapping.pkl           # mapeo índice → chunk completo con metadata
│
├── src/
│   ├── config.py                 # rutas, modelos, constantes, clientes LLM
│   ├── inspect_dataset.py        # FASE 0 — verifica y reporta estadísticas del corpus
│   ├── enrich_ner.py             # FASE 1 — etiquetado NER sobre chunks con spaCy
│   ├── qa_generate.py            # FASE 2 — generación QA extractivo con LLM
│   ├── qa_validate_split.py      # FASE 3 — validación de calidad + splits
│   ├── text_utils.py             # utilidades de span extraction (word boundaries)
│   ├── indexing.py               # FASE 4 — embeddings multilingual-e5-base + índice FAISS
│   ├── retriever.py              # FASE 5 — retriever híbrido BM25+FAISS+NER (RRF)
│   ├── rag_pipeline.py           # FASE 6 — pipeline RAG con citación de fuentes
│   ├── evaluate_ragas.py         # FASE 7 — evaluación RAGAS (Faithfulness, AR, CR, CP)
│   └── prepare_hf_dataset.py     # FASE 8 — empaqueta y sube a Hugging Face Datasets
│
├── reports/
│   ├── dataset_stats.json        # estadísticas del corpus (FASE 0)
│   ├── qa_gen_stats.json         # estadísticas de generación QA (FASE 2)
│   ├── qa_quality.json           # métricas de calidad del dataset (FASE 3)
│   ├── ragas_results.json        # resultados RAGAS numéricos (FASE 7)
│   └── ragas_table.md            # tabla comparativa de los 3 retrievers (FASE 7)
│
├── notebooks/
│   └── validacion_humana.csv     # 300 pares QA para revisión manual de calidad
│
├── app.py                        # demo Gradio (retriever + RAG interactivo)
├── requirements.txt              # dependencias para HF Spaces
├── pyproject.toml                # dependencias del proyecto (uv)
├── .env.example                  # plantilla de variables de entorno
├── INFORME.md                    # informe técnico completo con resultados reales
├── PLANNING.md                   # documento de ejecución por fases con checkboxes
└── RESUMEN_EQUIPO.md             # guía por integrante (E1–E6)
```

---

## Setup

### Requisitos

- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/) — gestor de paquetes y entornos virtuales
- GPU opcional (acelera FASE 4 de ~30 min a ~5 min)

### Instalación

```bash
git clone https://github.com/Wylewis/Project-NLP.git
cd Project-NLP

# Instalar dependencias (crea .venv automáticamente)
uv sync

# Descargar modelo NER en español
uv run python -m spacy download es_core_news_lg

# Configurar variables de entorno
cp .env.example .env
# Editar .env con las keys reales (ver tabla abajo)
```

### Variables de entorno (`.env`)

| Variable | Descripción | Default |
|---|---|---|
| `OPENROUTER_API_KEY` | API key de [OpenRouter](https://openrouter.ai) — requerida para FASE 2, 6 y 7 | — |
| `LLM_PROVIDER` | `openrouter` o `ollama` (fallback local gratuito) | `openrouter` |
| `QA_GEN_MODEL` | Modelo OpenRouter para generación QA | `mistralai/mistral-nemo` |
| `RAG_GEN_MODEL` | Modelo OpenRouter para respuestas RAG | `mistralai/mistral-nemo` |
| `GEN_MODEL_OLLAMA` | Modelo Ollama si `LLM_PROVIDER=ollama` | `llama3.1:8b` |
| `OLLAMA_BASE_URL` | URL del servidor Ollama local | `http://localhost:11434/v1` |
| `HF_TOKEN` | Token de Hugging Face — requerido solo para FASE 8 | — |

---

## Correr el pipeline completo

Las fases deben ejecutarse **en orden** — cada una depende de la anterior.
Las FASEs 2 y 7 hacen llamadas reales a LLM (costo y tiempo no triviales).
Los artefactos ya generados están en `data/` — no es necesario regenerarlos.

```bash
# FASE 0 — Inspección y verificación del corpus
# Verifica esquema, cuenta artículos/chunks, genera reports/dataset_stats.json
uv run python src/inspect_dataset.py

# FASE 1 — Enriquecimiento NER de chunks (~13 min en CPU)
# Lee eldeber_chunks.jsonl, agrega campo entities {PER,ORG,LOC}, escribe data/chunks_ner.jsonl
uv run python src/enrich_ner.py

# FASE 2 — Generación del dataset QA (llamadas LLM — horas, costo real)
# Muestreo estratificado 2000 artículos, 3 pares/artículo, formato SQuAD v1.1
# Usar --n-articles 10 para probar antes de escalar
uv run python src/qa_generate.py --n-articles 2000 --pairs-per-article 3 \
    --ndjson-out data/qa_all.ndjson --final-out data/qa_all.json \
    --stats-out reports/qa_gen_stats.json

# FASE 3 — Validación de calidad + splits train/val/test
# Exporta 300 pares a notebooks/validacion_humana.csv, divide por artículo sin fuga
uv run python src/qa_validate_split.py
uv run python src/qa_validate_split.py --auto-review notebooks/validacion_humana.csv
uv run python src/qa_validate_split.py --compute-quality

# FASE 4 — Embeddings + índice FAISS (~5 min en GPU, ~30 min en CPU)
# Embeddings con intfloat/multilingual-e5-base, índice IndexFlatIP (coseno)
uv run python src/indexing.py

# FASE 5 — Demo del retriever híbrido
# Verifica BM25 + FAISS + NER boost en los 3 modos (bm25/dense/hybrid)
uv run python src/retriever.py

# FASE 6 — Demo del pipeline RAG con citación
# Genera respuesta + fuentes reales para una consulta de prueba
uv run python src/rag_pipeline.py

# FASE 7 — Evaluación RAGAS (llamadas LLM — ~3.3 horas para 20x3 configs)
# Compara baseline/dense/hybrid en Faithfulness, AnswerRelevancy, ContextRecall, ContextPrecision
uv run python src/evaluate_ragas.py --n-questions 20 --configs baseline dense hybrid \
    --results-out reports/ragas_results.json --table-out reports/ragas_table.md

# FASE 8 — Empaquetar dataset para Hugging Face
uv run python src/prepare_hf_dataset.py --push LewisZel/eldeber-qa
```

---

## Levantar la demo local

```bash
uv run python app.py
# Abre http://localhost:7860
```

La interfaz permite escribir una pregunta, seleccionar el modo de retriever
(Híbrido / Denso / Léxico) y ver la respuesta generada con las fuentes citadas.
El checkbox "Mostrar chunks" expone los fragmentos recuperados para debug.

---

## Resultados

### Dataset QA

| Métrica | Valor |
|---|---|
| Artículos muestreados | 2 000 / 11 561 |
| Pares generados y aceptados | **5 175** |
| 100% extractivos (substring exacto) | ✔ |
| Split train / val / test | 3 880 / 647 / 648 |

### Evaluación RAGAS (n=20 preguntas por configuración)

| Config | Retriever | Faithfulness | Answer Relevancy | Context Recall | Context Precision |
|---|---|---|---|---|---|
| Baseline | BM25 | 0.700 | 0.740 | **0.925** | 0.756 |
| Dense | FAISS | 0.645 | 0.788 | 0.900 | 0.751 |
| Híbrido | BM25+FAISS+NER | 0.618 | **0.795** | 0.850 | **0.773** |

Ver `INFORME.md` para análisis completo y bugs encontrados/corregidos en cada fase.
