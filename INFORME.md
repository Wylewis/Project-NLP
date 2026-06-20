# Informe técnico — El Deber NLP Suite (QA + RAG)

> Resultados reales medidos durante el desarrollo (no estimaciones). Fuente de
> verdad: `reports/*.json`, `PLANNING.md` (con checkboxes y verificaciones por
> fase). Este documento reemplaza al `proyecto_final.md` original (no existía
> en el proyecto al momento de escribir este informe).

## 1. Resumen ejecutivo

Se construyó un dataset de QA extractivo sintético (5175 pares, estilo SQuAD)
y un pipeline RAG completo (retriever híbrido BM25+FAISS con filtro de
entidades NER + generación con citación) sobre un corpus de 11 561 artículos
de noticias bolivianas de El Deber (2020–2026). Se evaluó el pipeline con
RAGAS comparando 3 configuraciones de retriever sobre una submuestra del test
set.

## 2. Dataset base

| Métrica | Valor |
|---|---|
| Artículos únicos | 11 561 |
| Chunks para RAG | 18 491 |
| Rango de fechas | 2020-06-17 → 2026-02-28 |
| Palabras totales | 6 298 430 |
| Artículos con fecha | 99.87% |
| Artículos con tags | 91.64% |
| Artículos con `author` | 85.6% (14.4% sin firma individual — agencia/redacción) |
| Chunks huérfanos (sin artículo) | 0 |

Verificado con `src/inspect_dataset.py` → `reports/dataset_stats.json`.

## 3. Enriquecimiento NER (FASE 1)

Los 18 491 chunks se procesaron con spaCy (`es_core_news_lg`, pipeline
recortado a `tok2vec`+`ner` por velocidad), extrayendo entidades PER/ORG/LOC
deduplicadas y normalizadas a minúsculas. Tiempo: ~13 min en CPU. 100% de los
chunks quedaron con la clave `entities` (verificado).

## 4. Generación del dataset QA (FASE 2)

- Muestreo estratificado por categoría: 2000 artículos (proporcional a la
  distribución real de `category_label`).
- LLM: `mistralai/mistral-nemo` vía OpenRouter, 3 pares QA solicitados por
  artículo (~6000 candidatos).
- **Resultado real: 5175 pares aceptados** (≥5000 mínimo aceptable del plan,
  cerca del objetivo de 6000). 2/2000 artículos fallaron persistentemente
  (0.1%, descartados).
- **100% de las respuestas verificadas como substring exacto** de su contexto.

### Hallazgo de calidad — paráfrasis del LLM

El prompt inicial (genérico, `temperature=0.7`) solo lograba **33% de
aceptación** porque el modelo parafraseaba en vez de copiar literal (ej.
inventaba mayúsculas, omitía abreviaturas). Se reforzó el prompt con reglas
explícitas anti-paráfrasis y se bajó `temperature=0.3` → la aceptación subió a
**83%+**.

### Bug encontrado y corregido — respuestas cortadas a mitad de palabra

`body.find(answer)` aceptaba matches que técnicamente eran substring exacto
pero arrancaban/terminaban a mitad de palabra (ej. `"el 22 de marzo"` dentro de
`"del 22 de marzo"`, perdiendo la "d"; `"7"` dentro de `"78"`). Afectaba a
**79/5175 pares (1.5%)**. Se corrigió extendiendo el span a límites de palabra
(`src/text_utils.py::find_literal_answer`), **sin descartar ningún par**.

## 5. Validación y splits (FASE 3)

- **Revisión de calidad** sobre una muestra aleatoria de 300 pares:
  **automatizada vía LLM-as-judge** (`mistral-nemo` para `correcta`/
  `pregunta_clara`, chequeo determinístico de límite de palabra para
  `extractiva`) — **no es revisión humana real**, se documenta así por
  transparencia metodológica.

| Criterio | Tasa |
|---|---|
| Correcta | 95.0% |
| Extractiva | 100% |
| Pregunta clara | 99.3% |

- **Splits** (a nivel artículo, sin fuga): train=3880 / val=647 / test=648
  (ratio 6:1:1, ajustado a los 5175 pares reales en vez de los 6000 asumidos
  originalmente).

## 6. Indexación (FASE 4)

Embeddings con `intfloat/multilingual-e5-base` (prefijos `passage:`/`query:`)
sobre los 18 491 chunks, índice FAISS `IndexFlatIP` (coseno vía normalización).
~5.5 min en GPU (RTX 3060). Búsqueda de prueba ("elecciones en Bolivia")
devolvió 5 chunks coherentes (scores 0.87–0.88).

## 7. Retriever híbrido (FASE 5)

- BM25 (`rank_bm25`) + denso (FAISS), fusionados por **RRF** (k=60) sobre
  el top-100 de cada uno.
- Filtro NER implementado como **boost priorizador** (+1.0 al score
  fusionado), no como filtro duro, para no arriesgar resultados vacíos.
- Demo verificado: consulta sin entidad → sin boost en ningún resultado;
  consulta con entidad ("Evo Morales") → boost activo y resultados
  específicamente enfocados en esa entidad.

## 8. Pipeline RAG (FASE 6)

`answer(query)` recupera top-5 chunks, genera respuesta con citación
obligatoria (system prompt anti-alucinación) vía OpenRouter o Ollama local
(conmutable por `.env`), y devuelve fuentes estructuradas (`title`, `date`,
`url`, `author`) derivadas de la metadata real de los chunks usados — no del
texto libre del LLM, para garantizar que la cita sea siempre real.

Verificado: pregunta dentro del corpus → respuesta + 5 fuentes reales.
Pregunta fuera del corpus → frase de "no encontré información" + `fuentes=[]`.

## 9. Evaluación RAGAS (FASE 7)

Se evaluaron 3 configuraciones de retriever sobre una **submuestra de 20
preguntas** de `qa_test.json` (no las 648 completas: evaluar el test set
completo en las 3 configs habría tardado días, dado que RAGAS hace varias
llamadas LLM por métrica por pregunta — un smoke test de 3 preguntas/1 config
ya tardó ~18 min; la corrida completa de 20×3 tardó ~3.3 horas).

| Config | Retriever | n | Faithfulness | Answer Relevancy | Context Recall | Context Precision |
|---|---|---|---|---|---|---|
| Baseline | BM25 | 20 | 0.700 | 0.7398 | 0.925 | 0.7564 |
| Dense | FAISS | 20 | 0.645 | 0.7879 | 0.900 | 0.7512 |
| Híbrido | BM25+FAISS+NER | 20 | 0.6175 | 0.7948 | 0.850 | 0.7734 |

**El resultado real no confirma la hipótesis inicial** de que el híbrido
domina en todas las métricas. Híbrido gana en *Answer Relevancy* y *Context
Precision*; Baseline (BM25 solo) tiene mejor *Faithfulness* y *Context
Recall* en esta muestra. Con n=20 por config hay ruido estadístico real — no
se debe sobre-interpretar como una conclusión definitiva sin una muestra
mayor.

### Bug de dependencias encontrado y corregido

`ragas==0.4.3` no podía ni importarse con la versión reciente de
`langchain-community` (`ModuleNotFoundError: langchain_community.chat_models.
vertexai`, submódulo eliminado en versiones nuevas). Se fijó
`langchain-community==0.3.31` en `pyproject.toml`. Además, para reducir la
dependencia de `langchain`, el LLM-juez de RAGAS usa el `llm_factory` nativo
del paquete (sin `LangchainLLMWrapper`); solo el modelo de embeddings de
`AnswerRelevancy` usa `langchain_community` (necesita la interfaz
`embed_query`).

## 10. Demo (Gradio)

`app.py`: pregunta + selector de modo de retriever (híbrido/denso/léxico) +
checkbox de chunks recuperados (debug) → respuesta + fuentes citadas.
Validado end-to-end contra el servidor real corriendo (vía `gradio_client`,
golpeando el endpoint HTTP real, no solo llamando la función Python
directamente).

## 11. Decisiones de distribución (FASE 8)

El corpus de El Deber prohíbe redistribución pública. Por lo tanto:

- El dataset QA y los chunks con NER **no están versionados en git**
  (`.gitignore`); solo se versiona código + reportes livianos.
- El dataset QA se preparó localmente en formato Hugging Face
  (`src/prepare_hf_dataset.py` → `data/hf_dataset/`) con su tarjeta de
  dataset, pero **no se subió** — requiere un `HF_TOKEN` que no estaba
  disponible en este entorno. El comando exacto de subida (con
  `private=True`) queda documentado en el propio script y en `README.md`.
- El repositorio se mantiene **solo local** (sin remoto de GitHub) por
  decisión explícita del usuario en esta sesión.
- Pendiente para una sesión futura: subir el dataset a HF Datasets (privado),
  crear el repo de GitHub (privado o público sin datos), y desplegar el demo
  en HF Spaces (visibilidad a confirmar).

## 12. Trabajo opcional no realizado

- Fine-tuning de `deepset/xlm-roberta-base-squad2` sobre `qa_train.json`
  (FASE 3, opcional/avanzado) — no implementado.
- Reranker cross-encoder `ms-marco` sobre el retriever híbrido (FASE 5,
  opcional) — no implementado.
- Reescritura de consulta antes del retrieval (FASE 6, opcional) — no
  implementado.

Ninguno de estos bloquea los criterios de aceptación de sus respectivas fases.
