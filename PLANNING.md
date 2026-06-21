# PLANNING — El Deber NLP Suite (QA + RAG)

> **Para Claude Code.** Documento de ejecución técnico. Fuente de alcance: `proyecto_final.md`.
> Trabaja **fase por fase**, en orden. No avances de fase sin cumplir sus **criterios de aceptación**.
> Al terminar cada fase: marca los checkboxes, imprime los conteos verificados y haz `git commit`.

---

## 0. Datos reales del dataset (confirmados por README)

> ⚠️ Estos valores **sobrescriben** los del `proyecto_final.md` (que tenía cifras estimadas distintas).

| Métrica | Valor real |
|---|---|
| Artículos únicos | **11 561** |
| Chunks RAG ya generados | **18 491** |
| Rango fechas | 2020-06-17 → 2026-02-28 |
| Palabras totales | 6 298 430 |
| Idioma | es-BO |

**Hecho clave:** `eldeber_chunks.jsonl` **YA EXISTE** (chunks ~500 palabras, overlap 100). **NO regenerar chunks.** Solo falta **enriquecerlos con NER**.

### Archivos del dataset (en `eldeber-dataset/`)
- `eldeber_dataset.jsonl` — 1 artículo/línea, texto completo + metadatos.
- `eldeber_dataset.csv` — igual, tabular (tags separados por `|`).
- `eldeber_chunks.jsonl` — fragmentos para RAG (sin NER aún).
- `samples/` — primeras 5 filas de cada archivo.

### Esquema artículo (`eldeber_dataset.jsonl`)
`id` · `url` · `title` · `subtitle` · `date` · `author` · `category` · `category_label` · `body` · `tags[]` · `word_count` · `char_count`

### Esquema chunk (`eldeber_chunks.jsonl`)
`chunk_id` (`{article_id}_{chunk_index}`) · `article_id` · `url` · `title` · `date` · `category` · `author` · `chunk_index` · `total_chunks` · `text`

> **Para QA** usar `body` de los artículos como contexto.
> **Para RAG** indexar los chunks (ya traen metadata para citar fuente).

---

## 1. Entorno

**Ruta raíz de trabajo:**
```
/home/wylewis/Documents/materias/5toSemestre/NLP
```
La carpeta `eldeber-dataset/` ya está descomprimida ahí dentro.

### Estructura objetivo del repo

```
NLP/
├── eldeber-dataset/                  # YA EXISTE (no tocar contenido original)
│   ├── eldeber_dataset.jsonl
│   ├── eldeber_dataset.csv
│   ├── eldeber_chunks.jsonl
│   └── samples/
├── data/                             # artefactos generados
│   ├── chunks_ner.jsonl              # chunks + entidades PER/ORG/LOC
│   ├── qa_all.json                   # ~6000 pares (SQuAD)
│   ├── qa_train.json                 # 4500
│   ├── qa_val.json                   # 750
│   ├── qa_test.json                  # 750 (benchmark RAG)
│   └── faiss_index/                  # índice + store de chunks
├── src/
│   ├── config.py                     # rutas, modelos, constantes
│   ├── inspect_dataset.py            # FASE 0
│   ├── enrich_ner.py                 # FASE 1
│   ├── qa_generate.py                # FASE 2
│   ├── qa_validate_split.py          # FASE 3
│   ├── qa_finetune.py                # FASE 3 (opcional)
│   ├── indexing.py                   # FASE 4
│   ├── retriever.py                  # FASE 5
│   ├── rag_pipeline.py               # FASE 6
│   └── evaluate_ragas.py             # FASE 7
├── app.py                            # FASE 7 — Gradio
├── reports/                          # métricas json + tablas
├── notebooks/                        # validación humana
├── tests/                            # checks de conteo/formato
├── .env.example                      # OPENROUTER_API_KEY, etc.
├── pyproject.toml
└── README.md
```

### Bootstrap

```bash
cd /home/wylewis/Documents/materias/5toSemestre/NLP
uv init --no-readme
uv add transformers datasets
uv add faiss-cpu rank-bm25 sentence-transformers
uv add spacy && uv run python -m spacy download es_core_news_lg
uv add langchain langchain-community
uv add gradio ragas openai
uv add python-dotenv tqdm pandas
# Llama-3 local (fallback sin costo, ya hay GPU + ollama instalados):
#   ollama pull llama3
git init && git add -A && git commit -m "chore: bootstrap entorno"
```

> **Decisión de modelo LLM:** el entorno no tiene `OPENAI_API_KEY`, pero sí hay
> una **API key de OpenRouter** (`OPENROUTER_API_KEY` en `.env`) dando acceso a
> `mistralai/mistral-nemo`, y `ollama` instalado localmente con GPU (RTX 3060)
> como respaldo gratuito. OpenRouter expone una **API compatible con OpenAI**
> (`base_url=https://openrouter.ai/api/v1`), así que se usa el SDK `openai`
> apuntado a ese endpoint — no el SDK nativo de Mistral. Generación QA (FASE 2)
> y RAG (FASE 6) usan OpenRouter/`mistral-nemo` por defecto; Ollama/`llama3`
> queda como fallback local conmutable por `.env`, sin tocar código.

`src/config.py` debe centralizar:
```python
DATASET_DIR = "eldeber-dataset"
ARTICLES = f"{DATASET_DIR}/eldeber_dataset.jsonl"
CHUNKS    = f"{DATASET_DIR}/eldeber_chunks.jsonl"
EMBED_MODEL = "intfloat/multilingual-e5-base"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
QA_GEN_MODEL = "mistralai/mistral-nemo"   # generación de pares QA (FASE 2), vía OpenRouter
RAG_GEN_MODEL = "mistralai/mistral-nemo"  # generador de respuestas RAG (FASE 6), vía OpenRouter
GEN_MODEL_OLLAMA = "llama3"               # fallback local sin costo (FASE 2/6)
LLM_PROVIDER = "openrouter"               # "openrouter" | "ollama" — conmutable por .env
SPACY_MODEL = "es_core_news_lg"
TOP_K = 5
```

---

## FASE 0 — Inspección y verificación del dataset ✅ COMPLETADA
**Script:** `src/inspect_dataset.py`

- [x] Cargar `eldeber_dataset.jsonl` y `eldeber_chunks.jsonl`.
- [x] Imprimir: nº artículos, nº chunks, campos presentes, % con fecha/tags, distribución por `category_label`.
- [x] Validar esquema: que todo artículo tenga `id, body, url, title, date, author, category_label`.
- [x] Validar que cada chunk referencia un `article_id` existente.

**Criterio de aceptación — verificado:**
- Artículos = **11 561**. Chunks = **18 491**. ✔
- 0 chunks huérfanos (article_id sin artículo). ✔
- Reporte guardado en `reports/dataset_stats.json`. ✔

**Hallazgo no documentado en el README:** `author` falta en **1665 artículos (14.4%)**
(probablemente notas de agencia/redacción sin firma individual). No es bloqueante:
tratar `author` como opcional en FASE 6 (citación) — usar `"EL DEBER"` o el slug del
medio como fallback al construir la cita si `author` viene vacío.

---

## FASE 1 — Enriquecimiento NER de chunks (E3) ✅ COMPLETADA
**Script:** `src/enrich_ner.py` · **Entrada:** `eldeber_chunks.jsonl` · **Salida:** `data/chunks_ner.jsonl`

- [x] Cargar `es_core_news_lg` (con `disable=["morphologizer","parser","attribute_ruler","lemmatizer"]`, solo `tok2vec`+`ner`, para acelerar).
- [x] Procesar `text` de cada chunk con `nlp.pipe(..., batch_size=64)` (rápido, por lotes). ~13 min en CPU para 18 491 chunks.
- [x] Añadir campo `entities = {"PER": [...], "ORG": [...], "LOC": [...]}` (dedup, normalizado a minúsculas para filtrado).
- [x] Conservar TODA la metadata original del chunk.
- [x] Usar `tqdm`; procesable en CPU.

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

**Criterio de aceptación — verificado:**
- `data/chunks_ner.jsonl` con 18 491 líneas, cada una con clave `entities`. ✔
- Spot-check: 3 chunks con entidades no vacías (p. ej. `evo morales`, `rodrigo paz`, `villa tunari`). ✔

---

## FASE 2 — Generación dataset QA (E1) ✅ COMPLETADA
**Script:** `src/qa_generate.py` · **Entrada:** artículos (`body`) · **Salida:** `data/qa_all.json` (SQuAD)

- [x] **Muestreo estratificado por `category_label`**: 2 000 artículos proporcionales a la distribución real.
- [x] Para cada artículo, llamar al LLM (**OpenRouter** — `mistralai/mistral-nemo`, vía SDK `openai` con `base_url` propio) pidiendo **3 pares** QA.
- [x] Respuestas **extractivas**: substring literal de `body`. `extract_answer_start()` hace match case/espacio-insensible pero el texto final guardado SIEMPRE se recorta directamente de `body` (garantiza extractividad real, no solo búsqueda exacta); se **descarta** el par si no hay match ni siquiera normalizado.
- [x] Guardado en **formato SQuAD v1.1** (`context`, `id`, `question`, `answers:{text:[...], answer_start:[...]}`).
- [x] Persistencia incremental (`data/qa_all.ndjson`, append) + reintentos con backoff (tenacity) tanto para errores de red como de parseo JSON; resumible (detecta artículos ya procesados y solo reintenta pendientes).

**Nota de calidad real:** el prompt inicial (genérico, temperature=0.7) tuvo solo 33% de aceptación
por paráfrasis del modelo. Se reforzó el prompt (instrucciones explícitas anti-paráfrasis,
ejemplos de qué NO hacer) y se bajó `temperature=0.3` → subió a 83%+ de aceptación.

**SYSTEM prompt:**
```
Eres un experto en periodismo boliviano. Dado el siguiente artículo, genera 3
pares pregunta-respuesta en español. Las respuestas deben ser frases LITERALES
extraídas del texto (extractivas, copiadas tal cual del artículo).
Devuelve SOLO JSON válido, sin markdown ni texto adicional:
[{"question": "...", "answer": "..."}]
```

**Criterio de aceptación — verificado:**
- **5 175 pares** (objetivo ~6 000, mínimo aceptable ≥ 5 000 — cumplido). 1985/2000 artículos con ≥1 par; solo 2 artículos fallaron persistentemente tras 6 reintentos combinados (0.1% de la muestra, descartados). ✔
- **100 % de respuestas verificadas** como substring exacto de su contexto (5175/5175). ✔
- `reports/qa_gen_stats.json`: pares generados, descartados, pares/categoría. ✔

---

## FASE 3 — Validación + splits (+ fine-tuning opcional) (E2) ✅ COMPLETADA
**Script:** `src/qa_validate_split.py`

- [x] Exportar muestra aleatoria de **300 pares** a `notebooks/validacion_humana.csv` con columnas para marcar (`correcta`, `extractiva`, `pregunta_clara`).
- [x] **Revisión automatizada** (`--auto-review`, LLM-as-judge `mistralai/mistral-nemo` para `correcta`/`pregunta_clara` + chequeo determinístico de límite de palabra para `extractiva`) — **NO es revisión humana real**, queda documentado así en `reports/qa_quality.json` (campo `metodo`). Si en algún momento se hace la revisión humana real, basta con editar a mano el CSV y correr `--compute-quality`.
- [x] **Bug encontrado y corregido**: 79/5175 pares (1.5%) tenían el span de respuesta cortado a mitad de palabra (ej. `"el 22 de marzo"` dentro de `"del 22 de marzo"`, o `"7"` dentro de `"78"`) — `body.find(answer)` los aceptaba por ser substring exacto, pero no eran extractivos limpios. Se agregó `src/text_utils.py` (`find_literal_answer` con `snap_to_word_boundaries`) y se repararon **sin descartar ningún par** (`qa_generate.py --repair-boundaries`); ahora aplica también a futuras generaciones.
- [x] **Splits**: tamaños **ajustados a 5175 pares reales** (no 6000) manteniendo la proporción 6:1:1 → train **3880** / val **647** / test **648** en `qa_train.json`, `qa_val.json`, `qa_test.json`. Split a nivel **artículo** (asignación completa del artículo a un único split) para evitar fuga.

### (Opcional/avanzado) `src/qa_finetune.py`
- [ ] Fine-tune `deepset/xlm-roberta-base-squad2` sobre `qa_train.json` (formato SQuAD).
- [ ] Early stopping con `qa_val.json`.
- [ ] Evaluar en `qa_test.json` → métricas **EM** y **F1 token** en `reports/reader_metrics.json`.
- [ ] (Opcional) Subir a HF Hub.

**Criterio de aceptación — verificado:**
- 3 splits con tamaños **proporcionales a 5175 pares** (3880/647/648, ratio 6:1:1) y **sin solapamiento de artículos** (verificado por código, `assert_no_article_leakage`). ✔
- CSV de validación generado (300 filas + header), revisado de forma automatizada: **correcta=95.0%**, **extractiva=100%**, **pregunta_clara=99.3%**. ✔
- Verificado además sobre el dataset completo (no solo la muestra): **5175/5175 pares con límite de palabra limpio** tras la reparación. ✔

---

## FASE 4 — Indexación / Embeddings (E3) ✅ COMPLETADA
**Script:** `src/indexing.py` · **Entrada:** `data/chunks_ner.jsonl` · **Salida:** `data/faiss_index/`

- [x] Embeddings con `intfloat/multilingual-e5-base` (prefijo `passage:` en chunks, `query:` en consultas — requisito del modelo E5).
- [x] Construir índice **FAISS** (`IndexFlatIP` con vectores normalizados → coseno).
- [x] Guardar índice + mapping `idx → {chunk_id, text, metadata, entities}` (`index.faiss` + `mapping.pkl`).
- [x] Embeber por lotes con barra de progreso (GPU, ~5.5 min para 18 491 chunks).

**Criterio de aceptación — verificado:**
- Índice persistido (`data/faiss_index/`) y recargable (`load_index()` probado en el mismo run). ✔
- Búsqueda de prueba "elecciones en Bolivia" → 5 chunks coherentes, scores 0.8695–0.8752 (balotaje presidencial, votación en el exterior, TSE, elecciones subnacionales). ✔

---

## FASE 5 — Retriever híbrido + filtro NER (E4) ✅ COMPLETADA
**Script:** `src/retriever.py`

- [x] **BM25** (`rank_bm25`) sobre el texto de todos los chunks (léxico).
- [x] **Denso** (FAISS de FASE 4) (semántico).
- [x] **Fusión**: **RRF** (Reciprocal Rank Fusion, k=60) sobre el top-100 candidatos de cada retriever → top-5. Se eligió RRF sobre suma ponderada de scores porque BM25 y coseno-FAISS viven en escalas no comparables; RRF solo usa rangos, evitando tener que normalizar/calibrar pesos.
- [x] **Filtro NER**: entidades de la consulta extraídas con spaCy (mismo pipeline recortado de FASE 1); a los chunks cuyo `entities` (PER/ORG/LOC, case-insensitive, match exacto o por substring) contiene alguna entidad de la consulta se les suma un boost (+1.0) al score fusionado antes de cortar a top-k. Es un **boost priorizador**, no un filtro duro: si el NER no detecta nada o no hay coincidencias, no se excluye ningún resultado por error de NER.
- [ ] (Opcional) Reranker cross-encoder `ms-marco` — no implementado, no es bloqueante para el criterio de aceptación.
- [x] API: `retrieve(query: str, k=5, mode="hybrid"|"bm25"|"dense") -> list[chunk]`.

**Criterio de aceptación — verificado:**
- `retrieve()` operativa en los 3 modos (bm25/dense/hybrid), config seleccionable por parámetro. ✔
- Demo (`src/retriever.py` como script): consulta sin entidad ("fútbol boliviano torneo clausura") → `entidades={}`, `boost=False` en los 5 resultados. Consulta con entidad ("Evo Morales") → `entidades={'evo morales'}`, `boost=True` y los 5 resultados quedan enfocados específicamente en Evo Morales. ✔

---

## FASE 6 — Pipeline RAG + citación (E5) ✅ COMPLETADA
**Script:** `src/rag_pipeline.py`

- [x] Generador: **OpenRouter** (`mistralai/mistral-nemo`, config por defecto) o **Ollama local** (`llama3.1:8b` — el modelo de Ollama realmente instalado en este entorno no es `llama3`, se corrigió `config.GEN_MODEL_OLLAMA`) — conmutable por `LLM_PROVIDER` en `.env` vía `config.get_rag_client_and_model()` (Ollama expone API compatible con OpenAI en `localhost:11434/v1`, mismo cliente `openai`).
- [x] Construir contexto con los top-5 chunks recuperados (`retriever.retrieve()` de FASE 5).
- [x] Prompt RAG anti-alucinación + citación obligatoria (system prompt literal del plan).
- [x] Devolver `{respuesta, fuentes:[{title,date,url,author}]}` — `fuentes` se deriva de la metadata real de los chunks usados (no del texto libre del LLM), deduplicada por `url`.
- [ ] (Opcional) Reescritura de consulta — no implementado, no bloqueante.

**SYSTEM prompt RAG:**
```
Eres un asistente de noticias bolivianas. Responde ÚNICAMENTE basándote en los
fragmentos de noticias proporcionados. Si la respuesta no está en los fragmentos,
di exactamente: "No encontré información sobre eso en el corpus de El Deber."
Al final de tu respuesta, cita las fuentes usadas con este formato:
[Fuente: <título> — <fecha> — <url>]
```

**Criterio de aceptación — verificado:**
- `answer(query)` devuelve respuesta + cita real (título/fecha/url/autor de los chunks usados). ✔
- Pregunta fuera de corpus ("receta tradicional del ramen tonkotsu") → responde la frase de "no encontré información" y `fuentes=[]`. ✔
- **Bug encontrado y corregido**: el LLM no siempre reproduce la frase EXACTA del prompt (parafrasea "eso" por el tema puntual, ej. "No encontré información sobre la receta tradicional del ramen... "), así que el chequeo de substring exacto no lo detectaba y devolvía fuentes igual (inconsistente). Se cambió a detección por prefijo (`startswith("no encontré información")`, case-insensitive).

---

## FASE 7 — Evaluación RAGAS + Demo Gradio (E6) ✅ COMPLETADA
**Scripts:** `src/evaluate_ragas.py` · `app.py`

### RAGAS
- [x] Sobre una **submuestra de 20 preguntas** de `qa_test.json` (no las 648 completas — ver nota de costo/tiempo abajo): generar respuestas RAG y evaluar con RAGAS — **Faithfulness**, **Answer Relevancy**, **Context Recall**, **Context Precision**.
- [x] LLM-juez: en vez de `ChatOpenAI`+`LangchainLLMWrapper` (lo que rompía por una incompatibilidad real entre `ragas==0.4.3` y `langchain-community` recientes — ver bug abajo), se usó el `llm_factory` **nativo** de ragas (`ragas.llms.llm_factory(model=..., provider="openai", client=config.get_llm_client())`), que evita `langchain` por completo para el LLM. Para embeddings (que sí necesita `AnswerRelevancy`) se usó `langchain_community.embeddings.HuggingFaceEmbeddings` (interfaz `embed_query`, compatible con esa métrica).
- [x] **Comparadas las 3 configuraciones** (reusando el retriever conmutable de FASE 5): baseline=BM25, dense=FAISS, hybrid=BM25+FAISS+boost NER (sin reranker cross-encoder, no implementado — ver FASE 5).
- [x] Tabla comparativa guardada en `reports/ragas_results.json` + `reports/ragas_table.md`.

**Bug real encontrado y corregido:** `ragas==0.4.3` rompe al importar (`ModuleNotFoundError: langchain_community.chat_models.vertexai`) con `langchain-community>=0.4`, que eliminó ese submódulo. Se fijó `langchain-community==0.3.31` en `pyproject.toml` (versión que aún lo conserva) para poder usar `ragas` en absoluto.

**Resultado real (n=20 por config, vs. F1 de referencia ~0.35/0.45/0.55 del plan original — RAGAS no produce F1, así que esa columna se reemplaza por las 4 métricas reales):**

| Config | Retriever | n | Faithfulness | Answer Relevancy | Context Recall | Context Precision |
|---|---|---|---|---|---|---|
| Baseline | BM25 | 20 | 0.700 | 0.7398 | 0.925 | 0.7564 |
| Dense | FAISS | 20 | 0.645 | 0.7879 | 0.900 | 0.7512 |
| Híbrido | BM25+FAISS+NER | 20 | 0.6175 | 0.7948 | 0.850 | 0.7734 |

**Nota honesta:** el resultado real **no** sigue la tendencia "híbrido gana en todo" que asumía el plan original. Híbrido gana en Answer Relevancy y Context Precision, pero Baseline (BM25 solo) tiene mejor Faithfulness y Context Recall en esta muestra. Con n=20 por config hay ruido estadístico real — estas diferencias (especialmente Context Recall 0.925 vs 0.85) no deberían interpretarse como una conclusión fuerte sin una muestra más grande.

**Nota de costo/tiempo:** evaluar las 648 preguntas completas de `qa_test.json` en las 3 configs habría tardado días (RAGAS hace múltiples llamadas LLM por métrica por pregunta, no 1). Un smoke test de 3 preguntas/1 config tardó ~18 min; la corrida completa de 20 preguntas × 3 configs tardó **~3.3 horas**. Se usó una submuestra de 20/config, decisión tomada con el usuario, documentada aquí para que quede claro que no es el test set completo.

### Demo (`app.py`)
- [x] UI Gradio: caja de pregunta + selector de modo (híbrido/denso/léxico) → respuesta + panel de fuentes citadas.
- [x] Checkbox para mostrar chunks recuperados (debug).

**Criterio de aceptación — verificado:**
- Tabla con las 4 métricas para las 3 configs (arriba, `reports/ragas_table.md`). ✔
- Demo Gradio levanta en local (`uv run python app.py`) y responde: validado end-to-end contra el servidor real corriendo (vía `gradio_client`, no solo llamando la función en Python) — respuesta + fuentes + chunks de debug poblados correctamente. ✔

---

## FASE 8 — Entregables finales

> **Decisión de distribución:** el README de `eldeber-dataset/` prohíbe redistribuir
> públicamente el contenido de El Deber (los `body`/`context` de `qa_all.json` y los
> `text` de los chunks son ese contenido). Por eso:
> - **Repo de GitHub**: privado, o público solo con el código (sin `eldeber-dataset/`,
>   sin `data/*.json`/`*.ndjson` — ya están en `.gitignore`).
> - **Dataset QA en HF Datasets**: subir como **privado/gated** (acceso restringido,
>   no público), no en modo abierto.
> - **Demo Gradio / HF Spaces**: visibilidad (pública vs. privada/restringida a
>   colaboradores) a decidir en el momento de publicarla en FASE 7/8, evaluando si las
>   citas que devuelve (fragmentos cortos) son aceptables o conviene restringir acceso.

- [x] **Dataset QA (SQuAD)** → **subido a Hugging Face Datasets**, privado, verificado por API (`dataset_info().private == True`): https://huggingface.co/datasets/LewisZel/eldeber-qa (train=3880/val=647/test=648). `src/prepare_hf_dataset.py --push usuario/repo`.
- [ ] **(Opcional) Lector** fine-tuneado → no implementado (FASE 3 opcional tampoco se hizo).
- [x] **Pipeline RAG**: código completo y comiteado en git **local** (sin remoto de GitHub — decisión explícita del usuario en esta sesión). `README.md` con instrucciones de reproducción (`uv sync`, variables de entorno, orden de scripts por fase) ya escrito.
- [ ] **Demo Gradio** en Hugging Face Spaces — no desplegado (requiere cuenta/token HF y decisión de visibilidad). Demo local validado end-to-end en FASE 7.
- [x] **Informe técnico**: `proyecto_final.md` no existía en el proyecto (buscado y confirmado ausente) → se escribió `INFORME.md` desde cero con resultados reales de todas las fases + tabla RAGAS.
- [ ] **Presentación** 15 min + demo en vivo — **requisito sin confirmar**: viene del `proyecto_final.md` original, que nunca existió en este proyecto (buscado y confirmado ausente al inicio de la sesión). El usuario no tiene certeza de si su curso lo exige realmente. Queda como nota, no como entregable confirmado.

---

## Backlog (post FASE 8)

🔴 **Alta prioridad**
- [ ] Revisión humana **real** de los 300 pares de `notebooks/validacion_humana.csv` (lo que hay hoy es un proxy automatizado LLM-as-judge, documentado como tal en `reports/qa_quality.json`, no es la "validación humana" que pide el rubro original). Decisión del usuario: queda pendiente para revisión humana real (no la hace Claude). Tras revisarlo a mano: `uv run python src/qa_validate_split.py --compute-quality`.

⚪ **Sin confirmar / requiere verificación con el syllabus real del curso**
- [ ] **Presentación** de 15 min + demo en vivo — ver nota en FASE 8: no hay fuente que confirme que es un requisito real de este curso (venía de un `proyecto_final.md` que nunca existió). Si resulta ser un requisito real, avisar para preparar guion/slides.

🟡 **Media prioridad**
- [x] Repo remoto en GitHub creado y pusheado: https://github.com/Wylewis/Project-NLP (privado, con dataset completo incluido — colaboradores conocidos, no redistribución pública). Colaborador `OjedaErwin123` invitado con permiso de escritura.
- [ ] Invitar al resto del equipo como colaboradores (falta el username de GitHub de `lozadaleonn@gmail.com` y los que falten).
- [ ] Desplegar `app.py` en Hugging Face Spaces (ya tenemos `HF_TOKEN`; falta decidir visibilidad pública/privada antes de subir).

🟢 **Baja prioridad / opcional** (ninguno bloquea criterios de aceptación ya cumplidos)
- [ ] Fine-tuning de `deepset/xlm-roberta-base-squad2` sobre `qa_train.json` (FASE 3 opcional) + métricas EM/F1 en `reports/reader_metrics.json` + opcional subir a HF Hub.
- [ ] Reranker cross-encoder `ms-marco` sobre el retriever híbrido (FASE 5 opcional).
- [ ] Reescritura de consulta con LLM antes del retrieval (FASE 6 opcional).
- [ ] Suite de tests automatizados en `tests/` (mencionada en la estructura objetivo original, nunca implementada) — conteos/formato por fase como regresión.

---

## Mapa de dependencias (no romper el orden)

```
FASE 0 (inspección)
   │
   ├──> FASE 1 (NER) ──> FASE 4 (FAISS) ──> FASE 5 (retriever) ──┐
   │                                                              ├──> FASE 7 (RAGAS + demo) ──> FASE 8
   └──> FASE 2 (QA gen) ──> FASE 3 (split/val) ───────────────────┤        ▲
                                                  FASE 6 (RAG gen)─┘────────┘
```

## Reglas para Claude Code
1. Nunca regenerar chunks: ya existen. Solo enriquecer (FASE 1).
2. Usar los **campos reales** del esquema (`category_label`, `id`, `body`...), no los del `proyecto_final.md`.
3. Verificar conteos al cierre de cada fase e imprimirlos.
4. Todo artefacto generado va a `data/` o `reports/`; nunca modificar `eldeber-dataset/`.
5. Claves/API en `.env` (no hardcodear). Crear `.env.example` con `OPENROUTER_API_KEY=` (y `LLM_PROVIDER=openrouter|ollama` para conmutar a fallback local sin código).
6. `git commit` por fase con mensaje `feat(faseN): ...`.
7. Si una llamada LLM falla, reintentar con backoff; nunca perder progreso ya generado.
