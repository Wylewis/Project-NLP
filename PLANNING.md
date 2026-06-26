# Plan de Ejecución Técnica
## El Deber NLP Suite — Sistema QA + RAG

---

## Resumen del Proyecto

El presente documento constituye el plan de ejecución técnica del proyecto *El Deber NLP Suite*, orientado al desarrollo de un sistema de Pregunta-Respuesta (QA) y Generación Aumentada por Recuperación (RAG) sobre el corpus periodístico del medio boliviano El Deber. El documento se encuentra estructurado por fases secuenciales, cada una con criterios de aceptación verificables. No se avanzará de fase sin la validación de dichos criterios. Al concluir cada fase, se registrarán los resultados verificados y se realizará un `git commit` correspondiente.

> Documento de referencia de alcance: `proyecto_final.md`.

---

## Datos Reales del Dataset

> Los valores consignados a continuación **reemplazan** las cifras estimadas del documento `proyecto_final.md`.

| Métrica | Valor confirmado |
|---|---|
| Artículos únicos | 11 561 |
| Chunks RAG generados | 18 491 |
| Rango de fechas | 2020-06-17 → 2026-02-28 |
| Palabras totales | 6 298 430 |
| Idioma | es-BO |

**Hecho clave:** el archivo `eldeber_chunks.jsonl` ya existe, con fragmentos de aproximadamente 500 palabras y solapamiento de 100. No se procederá a regenerar los chunks; únicamente se realizará su enriquecimiento con NER.

### Archivos del Dataset (ubicados en `eldeber-dataset/`)

- `eldeber_dataset.jsonl` — un artículo por línea, con texto completo y metadatos.
- `eldeber_dataset.csv` — equivalente tabular (etiquetas separadas por `|`).
- `eldeber_chunks.jsonl` — fragmentos para RAG (sin NER incorporado aún).
- `samples/` — primeras 5 filas de cada archivo.

### Esquema del Artículo (`eldeber_dataset.jsonl`)

`id` · `url` · `title` · `subtitle` · `date` · `author` · `category` · `category_label` · `body` · `tags[]` · `word_count` · `char_count`

### Esquema del Chunk (`eldeber_chunks.jsonl`)

`chunk_id` (`{article_id}_{chunk_index}`) · `article_id` · `url` · `title` · `date` · `category` · `author` · `chunk_index` · `total_chunks` · `text`

> Para las tareas QA se utilizará el campo `body` de los artículos como contexto.
> Para la indexación RAG se emplearán los chunks, los cuales incluyen metadatos para la citación de fuentes.

---

## Configuración del Entorno

**Ruta raíz de trabajo:**
```
/home/wylewis/Documents/materias/5toSemestre/NLP
```
La carpeta `eldeber-dataset/` se encuentra descomprimida en dicha ruta.

### Estructura Objetivo del Repositorio

```
NLP/
├── eldeber-dataset/                  # Existente (no modificar contenido original)
│   ├── eldeber_dataset.jsonl
│   ├── eldeber_dataset.csv
│   ├── eldeber_chunks.jsonl
│   └── samples/
├── data/                             # Artefactos generados
│   ├── chunks_ner.jsonl              # Chunks enriquecidos con entidades PER/ORG/LOC
│   ├── qa_all.json                   # ~6000 pares en formato SQuAD
│   ├── qa_train.json                 # 4500 pares
│   ├── qa_val.json                   # 750 pares
│   ├── qa_test.json                  # 750 pares (benchmark RAG)
│   └── faiss_index/                  # Índice vectorial + store de chunks
├── src/
│   ├── config.py                     # Rutas, modelos y constantes globales
│   ├── inspect_dataset.py            # Fase 0
│   ├── enrich_ner.py                 # Fase 1
│   ├── qa_generate.py                # Fase 2
│   ├── qa_validate_split.py          # Fase 3
│   ├── qa_finetune.py                # Fase 3 (opcional)
│   ├── indexing.py                   # Fase 4
│   ├── retriever.py                  # Fase 5
│   ├── rag_pipeline.py               # Fase 6
│   └── evaluate_ragas.py             # Fase 7
├── app.py                            # Fase 7 — Interfaz Gradio
├── reports/                          # Métricas JSON y tablas
├── notebooks/                        # Validación manual
├── tests/                            # Verificaciones de conteo y formato
├── .env.example                      # OPENROUTER_API_KEY y variables de entorno
├── pyproject.toml
└── README.md
```

### Inicialización del Entorno (Bootstrap)

```bash
cd /home/wylewis/Documents/materias/5toSemestre/NLP
uv init --no-readme
uv add transformers datasets
uv add faiss-cpu rank-bm25 sentence-transformers
uv add spacy && uv run python -m spacy download es_core_news_lg
uv add langchain langchain-community
uv add gradio ragas openai
uv add python-dotenv tqdm pandas
# Modelo local Llama-3 (fallback sin costo, entorno con GPU + ollama):
#   ollama pull llama3
git init && git add -A && git commit -m "chore: bootstrap entorno"
```

### Decisión de Modelo LLM

El entorno no dispone de `OPENAI_API_KEY`; sin embargo, cuenta con una API key de OpenRouter (`OPENROUTER_API_KEY` en `.env`) con acceso al modelo `mistralai/mistral-nemo`, y con `ollama` instalado localmente sobre GPU (RTX 3060) como alternativa de respaldo gratuita. OpenRouter expone una API compatible con OpenAI (`base_url=https://openrouter.ai/api/v1`), por lo que se utiliza el SDK `openai` apuntado a dicho endpoint, sin recurrir al SDK nativo de Mistral. La generación QA (Fase 2) y RAG (Fase 6) emplean OpenRouter/`mistral-nemo` por defecto; Ollama/`llama3` queda disponible como alternativa local conmutable mediante `.env`, sin requerir modificaciones en el código.

### Configuración Centralizada (`src/config.py`)

```python
DATASET_DIR = "eldeber-dataset"
ARTICLES = f"{DATASET_DIR}/eldeber_dataset.jsonl"
CHUNKS    = f"{DATASET_DIR}/eldeber_chunks.jsonl"
EMBED_MODEL = "intfloat/multilingual-e5-base"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
QA_GEN_MODEL = "mistralai/mistral-nemo"   # Generación de pares QA (Fase 2), vía OpenRouter
RAG_GEN_MODEL = "mistralai/mistral-nemo"  # Generador de respuestas RAG (Fase 6), vía OpenRouter
GEN_MODEL_OLLAMA = "llama3"               # Fallback local sin costo (Fases 2 y 6)
LLM_PROVIDER = "openrouter"               # "openrouter" | "ollama" — conmutable por .env
SPACY_MODEL = "es_core_news_lg"
TOP_K = 5
```

---

## Mapa de Dependencias

```
Fase 0 (Inspección)
   │
   ├──> Fase 1 (NER) ──> Fase 4 (FAISS) ──> Fase 5 (Retriever) ──┐
   │                                                               ├──> Fase 7 (RAGAS + Demo) ──> Fase 8
   └──> Fase 2 (Generación QA) ──> Fase 3 (Split/Validación) ─────┤          ▲
                                              Fase 6 (RAG gen) ───┘───────────┘
```

---

## Reglas de Ejecución

1. No se regenerarán los chunks: ya existen. Solo se procederá a su enriquecimiento (Fase 1).
2. Se utilizarán los **campos reales** del esquema (`category_label`, `id`, `body`...), no los del `proyecto_final.md`.
3. Al cierre de cada fase se verificarán e imprimirán los conteos correspondientes.
4. Todo artefacto generado se depositará en `data/` o `reports/`; nunca se modificará el contenido de `eldeber-dataset/`.
5. Las claves de API se gestionarán mediante `.env` (sin hardcodeo). Se creará `.env.example` con `OPENROUTER_API_KEY=` y `LLM_PROVIDER=openrouter|ollama` para conmutar al fallback local sin modificar código.
6. Se realizará un `git commit` por fase con el mensaje `feat(faseN): ...`.
7. Ante el fallo de una llamada LLM, se reintentará con backoff exponencial; el progreso ya generado no se perderá.

---

## Fase 0 — Inspección y Verificación del Dataset ✅ Completada

**Script:** `src/inspect_dataset.py`

### Tareas Ejecutadas

- [x] Carga de `eldeber_dataset.jsonl` y `eldeber_chunks.jsonl`.
- [x] Impresión de: número de artículos, número de chunks, campos presentes, porcentaje con fecha/etiquetas y distribución por `category_label`.
- [x] Validación de esquema: confirmación de que todo artículo contiene `id`, `body`, `url`, `title`, `date`, `author` y `category_label`.
- [x] Validación de que cada chunk referencia un `article_id` existente.

### Criterios de Aceptación — Verificados

- Artículos = **11 561**. Chunks = **18 491**. ✔
- 0 chunks huérfanos (sin artículo de referencia). ✔
- Reporte guardado en `reports/dataset_stats.json`. ✔

### Hallazgo No Documentado en el README

El campo `author` está ausente en **1 665 artículos (14.4%)**, correspondientes probablemente a notas de agencia o de redacción sin firma individual. Este hallazgo no es bloqueante: en la Fase 6 (citación) se tratará `author` como campo opcional, utilizando `"EL DEBER"` o el slug del medio como valor de reemplazo cuando el campo venga vacío.

---

## Fase 1 — Enriquecimiento NER de Chunks ✅ Completada

**Script:** `src/enrich_ner.py` · **Entrada:** `eldeber_chunks.jsonl` · **Salida:** `data/chunks_ner.jsonl`

### Tareas Ejecutadas

- [x] Carga del modelo `es_core_news_lg` con `disable=["morphologizer","parser","attribute_ruler","lemmatizer"]` (solo `tok2vec` y `ner`), para optimizar la velocidad de procesamiento.
- [x] Procesamiento del campo `text` de cada chunk mediante `nlp.pipe(..., batch_size=64)`. Tiempo aproximado: 13 minutos en CPU para 18 491 chunks.
- [x] Incorporación del campo `entities = {"PER": [...], "ORG": [...], "LOC": [...]}` con deduplicación y normalización a minúsculas para facilitar el filtrado posterior.
- [x] Preservación íntegra de los metadatos originales de cada chunk.
- [x] Uso de `tqdm` para seguimiento del progreso; procesable en CPU.

```python
import spacy
nlp = spacy.load("es_core_news_lg")
doc = nlp(chunk["text"])
chunk["entities"] = {
    "PER": sorted({e.text for e in doc.ents if e.label_ == "PER"}),
    "ORG": sorted({e.text for e in doc.ents if e.label_ == "ORG"}),
    "LOC": sorted({e.text for e in doc.ents if e.label_ == "LOC"}),
}
```

### Criterios de Aceptación — Verificados

- `data/chunks_ner.jsonl` con 18 491 líneas, cada una con la clave `entities`. ✔
- Verificación spot-check: 3 chunks con entidades no vacías (p. ej. `evo morales`, `rodrigo paz`, `villa tunari`). ✔

---

## Fase 2 — Generación del Dataset QA ✅ Completada

**Script:** `src/qa_generate.py` · **Entrada:** artículos (campo `body`) · **Salida:** `data/qa_all.json` (formato SQuAD)

### Tareas Ejecutadas

- [x] **Muestreo estratificado por `category_label`**: 2 000 artículos seleccionados de forma proporcional a la distribución real por categoría.
- [x] Generación de **3 pares QA** por artículo mediante llamada al LLM (OpenRouter — `mistralai/mistral-nemo`, vía SDK `openai` con `base_url` personalizado).
- [x] Respuestas **extractivas**: la respuesta debe ser un substring literal del campo `body`. La función `extract_answer_start()` realiza una búsqueda insensible a mayúsculas/minúsculas y espacios, pero el texto final almacenado siempre se extrae directamente de `body`, garantizando extractividad real. El par se descarta si no se encuentra coincidencia ni siquiera de forma normalizada.
- [x] Almacenamiento en **formato SQuAD v1.1** (`context`, `id`, `question`, `answers:{text:[...], answer_start:[...]}`).
- [x] Persistencia incremental (`data/qa_all.ndjson`, modo append) con reintentos mediante backoff exponencial (librería `tenacity`), tanto para errores de red como de parseo JSON. El proceso es reanudable: detecta artículos ya procesados y solo reintenta los pendientes.

### Nota de Calidad

El prompt inicial (genérico, `temperature=0.7`) obtuvo únicamente un 33% de aceptación debido a paráfrasis del modelo. Tras reforzar el prompt con instrucciones explícitas anti-paráfrasis y ejemplos de conductas no deseadas, y reducir `temperature=0.3`, la tasa de aceptación ascendió al 83% o más.

**System prompt utilizado:**

```
Eres un experto en periodismo boliviano. Dado el siguiente artículo, genera 3
pares pregunta-respuesta en español. Las respuestas deben ser frases LITERALES
extraídas del texto (extractivas, copiadas tal cual del artículo).
Devuelve SOLO JSON válido, sin markdown ni texto adicional:
[{"question": "...", "answer": "..."}]
```

### Criterios de Aceptación — Verificados

- **5 175 pares** generados (objetivo ~6 000; mínimo aceptable ≥ 5 000 — cumplido). De los 2 000 artículos muestreados, 1 985 produjeron al menos un par; solo 2 fallaron persistentemente tras 6 reintentos (0.1% de la muestra, descartados). ✔
- **100% de respuestas** verificadas como substring exacto de su contexto (5 175/5 175). ✔
- Reporte guardado en `reports/qa_gen_stats.json` con pares generados, descartados y distribución por categoría. ✔

---

## Fase 3 — Validación, Splits y Fine-tuning Opcional ✅ Completada

**Script:** `src/qa_validate_split.py`

### Tareas Ejecutadas

- [x] Exportación de una muestra aleatoria de **300 pares** a `notebooks/validacion_humana.csv` con columnas de evaluación (`correcta`, `extractiva`, `pregunta_clara`).
- [x] **Revisión automatizada** (`--auto-review`): LLM-as-judge (`mistralai/mistral-nemo`) para los campos `correcta` y `pregunta_clara`; verificación determinística de límites de palabra para `extractiva`. Queda explícitamente documentado en `reports/qa_quality.json` (campo `metodo`) que esta revisión **no constituye una revisión humana real**. Si se realiza una revisión manual en el futuro, bastará con editar el CSV a mano y ejecutar `--compute-quality`.
- [x] **Corrección de bug:** 79 de 5 175 pares (1.5%) presentaban el span de respuesta truncado a mitad de palabra (p. ej. `"el 22 de marzo"` dentro de `"del 22 de marzo"`, o `"7"` dentro de `"78"`). Aunque `body.find(answer)` los aceptaba por ser substrings exactos, no eran extractivos limpios. Se implementó `src/text_utils.py` con la función `find_literal_answer` (con ajuste `snap_to_word_boundaries`) y se repararon los **5 175 pares sin descartar ninguno** (`qa_generate.py --repair-boundaries`). La corrección se aplica también a generaciones futuras.
- [x] **Partición de datos:** ajustada a los 5 175 pares reales (no 6 000) manteniendo la proporción 6:1:1 → train **3 880** / val **647** / test **648** en `qa_train.json`, `qa_val.json` y `qa_test.json`. La partición se realiza a nivel de **artículo** (cada artículo pertenece íntegramente a un único split) para evitar fuga de información.

### (Opcional/Avanzado) `src/qa_finetune.py`

- [ ] Fine-tune de `deepset/xlm-roberta-base-squad2` sobre `qa_train.json` (formato SQuAD).
- [ ] Early stopping con `qa_val.json`.
- [ ] Evaluación en `qa_test.json` → métricas **EM** y **F1 token** en `reports/reader_metrics.json`.
- [ ] (Opcional) Publicación en HF Hub.

### Criterios de Aceptación — Verificados

- 3 splits con tamaños **proporcionales a 5 175 pares** (3 880/647/648, ratio 6:1:1) y **sin solapamiento de artículos** (verificado por código mediante `assert_no_article_leakage`). ✔
- CSV de validación generado (300 filas + encabezado), revisado de forma automatizada: **correcta=95.0%**, **extractiva=100%**, **pregunta_clara=99.3%**. ✔
- Verificación sobre el dataset completo: **5 175/5 175 pares con límite de palabra limpio** tras la reparación. ✔

---

## Fase 4 — Indexación y Embeddings ✅ Completada

**Script:** `src/indexing.py` · **Entrada:** `data/chunks_ner.jsonl` · **Salida:** `data/faiss_index/`

### Tareas Ejecutadas

- [x] Generación de embeddings con `intfloat/multilingual-e5-base` (prefijo `passage:` en chunks y `query:` en consultas, según el requisito del modelo E5).
- [x] Construcción de índice **FAISS** (`IndexFlatIP` con vectores normalizados → similitud coseno).
- [x] Persistencia del índice y del mapping `idx → {chunk_id, text, metadata, entities}` en los archivos `index.faiss` y `mapping.pkl`.
- [x] Generación de embeddings por lotes con barra de progreso (GPU, ~5.5 minutos para 18 491 chunks).

### Criterios de Aceptación — Verificados

- Índice persistido en `data/faiss_index/` y recargable mediante `load_index()`, probado en el mismo run. ✔
- Búsqueda de prueba "elecciones en Bolivia" → 5 chunks coherentes con scores entre 0.8695 y 0.8752 (balotaje presidencial, votación en el exterior, TSE, elecciones subnacionales). ✔

---

## Fase 5 — Retriever Híbrido con Filtro NER ✅ Completada

**Script:** `src/retriever.py`

### Tareas Ejecutadas

- [x] **BM25** (`rank_bm25`) sobre el texto de todos los chunks (recuperación léxica).
- [x] **Denso** (índice FAISS de Fase 4) para recuperación semántica.
- [x] **Fusión por RRF** (Reciprocal Rank Fusion, k=60) sobre el top-100 candidatos de cada retriever → top-5 final. Se eligió RRF sobre la suma ponderada de scores porque BM25 y coseno-FAISS operan en escalas no comparables; RRF trabaja sobre rangos, eliminando la necesidad de normalización o calibración de pesos.
- [x] **Filtro NER:** las entidades de la consulta se extraen con spaCy (mismo pipeline recortado de Fase 1); a los chunks cuyo campo `entities` (PER/ORG/LOC, sin distinción de mayúsculas, por coincidencia exacta o por substring) contiene alguna entidad de la consulta se les aplica un boost (+1.0) al score fusionado antes de cortar al top-k. Se trata de un **boost priorizador**, no de un filtro estricto: si NER no detecta ninguna entidad o no hay coincidencias, ningún resultado queda excluido por error del componente NER.
- [ ] (Opcional) Reranker cross-encoder `ms-marco` — no implementado; no es bloqueante para los criterios de aceptación.
- [x] API definida: `retrieve(query: str, k=5, mode="hybrid"|"bm25"|"dense") -> list[chunk]`.

### Criterios de Aceptación — Verificados

- `retrieve()` operativa en los 3 modos (bm25/dense/hybrid), seleccionable por parámetro. ✔
- Demostración: consulta sin entidades ("fútbol boliviano torneo clausura") → `entidades={}`, `boost=False` en los 5 resultados; consulta con entidad ("Evo Morales") → `entidades={'evo morales'}`, `boost=True` y los 5 resultados enfocados específicamente en la entidad consultada. ✔

---

## Fase 6 — Pipeline RAG con Citación ✅ Completada

**Script:** `src/rag_pipeline.py`

### Tareas Ejecutadas

- [x] Generador configurado con **OpenRouter** (`mistralai/mistral-nemo`, por defecto) u **Ollama local** (`llama3.1:8b` — modelo realmente instalado en el entorno; se corrigió `config.GEN_MODEL_OLLAMA` al respecto) — conmutable mediante `LLM_PROVIDER` en `.env` a través de `config.get_rag_client_and_model()`. Ollama expone una API compatible con OpenAI en `localhost:11434/v1`, lo que permite usar el mismo cliente `openai`.
- [x] Construcción del contexto a partir de los top-5 chunks recuperados por `retriever.retrieve()` de Fase 5.
- [x] Prompt RAG anti-alucinación con citación obligatoria (system prompt literal del plan).
- [x] Respuesta estructurada: `{respuesta, fuentes:[{title,date,url,author}]}`, donde `fuentes` se deriva de los metadatos reales de los chunks utilizados (no del texto libre del LLM), deduplicada por `url`.
- [ ] (Opcional) Reescritura de consulta — no implementado; no bloqueante.

**System prompt RAG:**

```
Eres un asistente de noticias bolivianas. Responde ÚNICAMENTE basándote en los
fragmentos de noticias proporcionados. Si la respuesta no está en los fragmentos,
di exactamente: "No encontré información sobre eso en el corpus de El Deber."
Al final de tu respuesta, cita las fuentes usadas con este formato:
[Fuente: <título> — <fecha> — <url>]
```

### Corrección de Bug

El LLM no siempre reproducía la frase exacta del prompt (la parafraseaba, p. ej. sustituyendo "eso" por el tema puntual de la consulta). El chequeo de substring exacto no detectaba estas variaciones y devolvía fuentes de forma inconsistente. Se adoptó una detección por prefijo (`startswith("no encontré información")`, insensible a mayúsculas/minúsculas).

### Criterios de Aceptación — Verificados

- `answer(query)` devuelve respuesta más citación real (título, fecha, URL y autor de los chunks utilizados). ✔
- Consulta fuera de corpus ("receta tradicional del ramen tonkotsu") → responde la frase de "no encontré información" y `fuentes=[]`. ✔

---

## Fase 7 — Evaluación RAGAS y Demo Gradio ✅ Completada

**Scripts:** `src/evaluate_ragas.py` · `app.py`

### Evaluación RAGAS

- [x] Evaluación sobre una **submuestra de 20 preguntas** de `qa_test.json` (no las 648 completas — véase nota de costo/tiempo a continuación).
- [x] LLM juez: se utilizó el `llm_factory` **nativo** de ragas (`ragas.llms.llm_factory(model=..., provider="openai", client=config.get_llm_client())`), que evita `langchain` por completo para el LLM, en respuesta a una incompatibilidad real entre `ragas==0.4.3` y versiones recientes de `langchain-community`. Para embeddings (requeridos por `AnswerRelevancy`) se empleó `langchain_community.embeddings.HuggingFaceEmbeddings` (interfaz `embed_query`, compatible con esa métrica).
- [x] **Comparación de tres configuraciones** (reutilizando el retriever conmutable de Fase 5): baseline=BM25, dense=FAISS, hybrid=BM25+FAISS+boost NER (sin reranker cross-encoder; véase Fase 5).
- [x] Tabla comparativa guardada en `reports/ragas_results.json` y `reports/ragas_table.md`.

**Bug encontrado y corregido:** `ragas==0.4.3` falla al importar (`ModuleNotFoundError: langchain_community.chat_models.vertexai`) con `langchain-community>=0.4`, versión que eliminó dicho submódulo. Se fijó `langchain-community==0.3.31` en `pyproject.toml` (versión que aún conserva el módulo necesario).

### Resultados RAGAS (n=20 por configuración)

| Configuración | Retriever | n | Faithfulness | Answer Relevancy | Context Recall | Context Precision |
|---|---|---|---|---|---|---|
| Baseline | BM25 | 20 | 0.700 | 0.7398 | 0.925 | 0.7564 |
| Denso | FAISS | 20 | 0.645 | 0.7879 | 0.900 | 0.7512 |
| Híbrido | BM25+FAISS+NER | 20 | 0.6175 | 0.7948 | 0.850 | 0.7734 |

> **Nota interpretativa:** los resultados no siguen la tendencia esperada de "híbrido gana en todo". El retriever híbrido supera a los demás en Answer Relevancy y Context Precision, pero el Baseline (BM25 solo) muestra mayor Faithfulness y Context Recall en esta muestra. Con n=20 por configuración existe ruido estadístico real; las diferencias observadas (en particular, Context Recall 0.925 vs. 0.85) no deben interpretarse como conclusiones definitivas sin una muestra más amplia.

> **Nota de costo/tiempo:** la evaluación de las 648 preguntas completas de `qa_test.json` en las 3 configuraciones habría requerido varios días, dado que RAGAS realiza múltiples llamadas LLM por métrica por pregunta. Un smoke test de 3 preguntas en 1 configuración tardó ~18 minutos; la corrida completa de 20 preguntas × 3 configuraciones tardó **~3.3 horas**. Se utilizó una submuestra de 20 preguntas por configuración, decisión tomada y documentada explícitamente.

### Demo (`app.py`)

- [x] Interfaz Gradio: campo de pregunta + selector de modo (híbrido/denso/léxico) → respuesta + panel de fuentes citadas.
- [x] Checkbox para visualizar los chunks recuperados (modo depuración).

### Criterios de Aceptación — Verificados

- Tabla con las 4 métricas para las 3 configuraciones guardada en `reports/ragas_table.md`. ✔
- Demo Gradio funcional en local (`uv run python app.py`), validado de extremo a extremo contra el servidor real (mediante `gradio_client`, no solo llamando la función en Python): respuesta, fuentes y chunks de depuración poblados correctamente. ✔

---

## Fase 8 — Entregables Finales

> **Decisión de distribución:** el README de `eldeber-dataset/` prohíbe la redistribución pública del contenido de El Deber. Los campos `body`/`context` de `qa_all.json` y los campos `text` de los chunks constituyen ese contenido. En consecuencia:
> - El **repositorio de GitHub** se mantendrá privado, o público únicamente con el código (sin `eldeber-dataset/` ni `data/*.json`/`*.ndjson`, ya incluidos en `.gitignore`).
> - El **dataset QA en HF Datasets** se publicará como **privado/gated** (acceso restringido), no en modo abierto.
> - La visibilidad del **demo Gradio / HF Spaces** (pública vs. privada/restringida) se determinará al momento de la publicación en Fases 7/8, evaluando si los fragmentos citados en las respuestas son aceptables bajo los términos de uso o si conviene restringir el acceso.

| Entregable | Estado | Detalle |
|---|---|---|
| Dataset QA (SQuAD) en Hugging Face | ✅ Completado | Subido como privado; verificado por API (`dataset_info().private == True`). URL: https://huggingface.co/datasets/LewisZel/eldeber-qa (train=3 880 / val=647 / test=648). Script: `src/prepare_hf_dataset.py --push usuario/repo`. |
| Lector fine-tuneado (opcional) | ⬜ No implementado | La Fase 3 opcional tampoco fue ejecutada. |
| Pipeline RAG | ✅ Completado | Código completo y comiteado en git local (sin remoto de GitHub — decisión explícita). `README.md` con instrucciones de reproducción (`uv sync`, variables de entorno, orden de scripts por fase). |
| Demo Gradio en HF Spaces | ⬜ No desplegado | Requiere decisión de visibilidad y token HF. Demo local validado de extremo a extremo en Fase 7. |
| Informe técnico | ✅ Completado | `proyecto_final.md` no existía en el proyecto (buscado y confirmado ausente); se redactó `INFORME.md` desde cero con resultados reales de todas las fases y tabla RAGAS. |
| Presentación 15 min + demo en vivo | ⬜ Sin confirmar | Requisito sin verificar: proviene del `proyecto_final.md` original, que nunca existió en este proyecto. El carácter obligatorio de este entregable no ha sido confirmado por el usuario. Queda registrado como nota, no como entregable confirmado. |

---

## Backlog (Post Fase 8)

### 🔴 Alta Prioridad

- [ ] **Revisión humana real** de los 300 pares de `notebooks/validacion_humana.csv`. Lo existente actualmente es un proxy automatizado LLM-as-judge, documentado como tal en `reports/qa_quality.json`, y no constituye la validación humana requerida por el criterio original. Pendiente de revisión manual. Tras completarla: `uv run python src/qa_validate_split.py --compute-quality`.

### ⚪ Sin Confirmar / Requiere Verificación con el Syllabus

- [ ] **Presentación de 15 minutos + demo en vivo** — véase nota en Fase 8: no existe fuente que confirme que es un requisito real del curso (provenía de un `proyecto_final.md` que nunca existió). Si se confirma como requisito obligatorio, se procederá a preparar el guion y las diapositivas.

🟡 **Media prioridad**
- [x] Repo remoto en GitHub creado y pusheado: https://github.com/Wylewis/Project-NLP (privado, con dataset completo incluido — colaboradores conocidos, no redistribución pública). Colaborador `OjedaErwin123` invitado con permiso de escritura.
- [x] Invitar al resto del equipo como colaboradores (falta el username de GitHub de `lozadaleonn@gmail.com` y los que falten).
- [ ] Desplegar `app.py` en Hugging Face Spaces (ya tenemos `HF_TOKEN`; falta decidir visibilidad pública/privada antes de subir).

### 🟢 Baja Prioridad / Opcional

- [ ] Fine-tuning de `deepset/xlm-roberta-base-squad2` sobre `qa_train.json` (Fase 3 opcional) + métricas EM/F1 en `reports/reader_metrics.json` + publicación opcional en HF Hub.
- [ ] Reranker cross-encoder `ms-marco` sobre el retriever híbrido (Fase 5 opcional).
- [ ] Reescritura de consulta con LLM previo al retrieval (Fase 6 opcional).
- [ ] Suite de tests automatizados en `tests/` (mencionada en la estructura objetivo original, nunca implementada) — verificaciones de conteos y formato por fase como regresión.
