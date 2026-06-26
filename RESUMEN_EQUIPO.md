# El Deber NLP Suite — Resumen por Equipo

> Documento de referencia para todos los integrantes. Explica **qué se hizo,
> por qué y cómo** en cada fase, con resultados reales medidos.
> Fuente de verdad técnica: `PLANNING.md` (con checkboxes) e `INFORME.md`.

---

## Visión general del proyecto

Se construyó un sistema completo de **Pregunta-Respuesta (QA) + Recuperación
Aumentada con Generación (RAG)** sobre un corpus de **11 561 artículos de
noticias bolivianas de El Deber (2020–2026)**.

```
CORPUS DE NOTICIAS
(eldeber-dataset/)
        │
        ├─ [E3 Alejandro] FASE 1 → NER: etiquetar personas/org/lugares en cada chunk
        │                              ↓
        │                       chunks_ner.jsonl
        │                              ↓
        │           [E4 Leandro] FASE 4 → Embeddings + índice FAISS
        │                                       ↓
        │                              data/faiss_index/
        │                                       ↓
        │              [E5 Jose Alfredo] FASE 5 → Retriever híbrido (BM25 + FAISS + NER)
        │                               FASE 6 → Pipeline RAG con citación
        │
        ├─ [E1 Steven]  FASE 2 → Generar 5175 pares QA con LLM
        │                              ↓
        │                         qa_all.json
        │                              ↓
        │               [E2 Nicole] FASE 3 → Validar + dividir en train/val/test
        │                                       ↓
        │                          qa_train / qa_val / qa_test
        │
        └─────────────────── [E6 Diego] FASE 7 → Evaluación RAGAS + Demo Gradio
                                         FASE 8 → Entregables (HF Dataset, Informe, README)
```

### Dataset base (verificado con `src/inspect_dataset.py`)

| Métrica | Valor |
|---|---|
| Artículos únicos | 11 561 |
| Chunks para RAG | 18 491 |
| Rango de fechas | 2020-06-17 → 2026-02-28 |
| Palabras totales | 6 298 430 |
| Idioma | Español boliviano (es-BO) |
| Artículos con fecha | 99.87% |
| Artículos con tags | 91.64% |
| Artículos con autor | 85.6% (14.4% son notas de agencia/redacción) |

### Stack tecnológico

| Componente | Tecnología |
|---|---|
| Gestor de paquetes | `uv` (reemplaza pip+virtualenv) |
| LLM principal | `mistralai/mistral-nemo` vía OpenRouter |
| LLM fallback local | `llama3.1:8b` vía Ollama |
| NER | spaCy `es_core_news_lg` |
| Embeddings | `intfloat/multilingual-e5-base` (HuggingFace) |
| Índice vectorial | FAISS `IndexFlatIP` |
| BM25 | `rank-bm25` |
| Evaluación | RAGAS v0.4.3 |
| Demo | Gradio |
| Dataset público | Hugging Face Datasets (privado) |

---

## E1 — Steven | QA: Generación (FASE 2)

### ¿Qué se hizo?

Se generó automáticamente un dataset de **5 175 pares pregunta-respuesta** en
formato SQuAD v1.1 usando noticias bolivianas como contexto. Cada par tiene:
- `question`: pregunta en español sobre el artículo
- `answer`: fragmento literal del artículo (copiado tal cual, no parafraseado)
- `context`: el cuerpo completo del artículo
- `answer_start`: posición de inicio de la respuesta dentro del contexto

### ¿Por qué SQuAD v1.1?

Es el formato estándar para QA extractivo. Permite usar el dataset para
entrenamiento y evaluación de modelos lectores (ej. RoBERTa-SQuAD). La respuesta
siempre es un span del contexto, no texto generado libremente.

### Script y cómo correrlo

```bash
# Generar (ya corrido, no volver a lanzar sobre los 2000 artículos sin querer)
uv run python src/qa_generate.py \
    --n-articles 2000 \
    --pairs-per-article 3 \
    --ndjson-out data/qa_all.ndjson \
    --final-out data/qa_all.json \
    --stats-out reports/qa_gen_stats.json
```

**Archivos clave:**
- `src/qa_generate.py` — script principal
- `src/config.py` — modelos, API keys, rutas
- `src/text_utils.py` — función de validación de spans
- `data/qa_all.json` — output final (SQuAD)
- `data/qa_all.ndjson` — checkpoint incremental (no borrar)
- `reports/qa_gen_stats.json` — estadísticas de la corrida

### LLM usado

`mistralai/mistral-nemo` vía **OpenRouter** (API compatible con OpenAI).
Se usa el SDK `openai` apuntando a `https://openrouter.ai/api/v1`:

```python
from openai import OpenAI
client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1"
)
```

El prompt le pide al modelo 3 pares QA en JSON para cada artículo.

### Resultados reales

| Métrica | Valor |
|---|---|
| Artículos procesados | 1 998 / 2 000 (2 fallaron persistentemente — 0.1%) |
| Pares candidatos totales | ~5 985 |
| Pares aceptados | **5 175** |
| Pares descartados (respuesta no es substring del texto) | ~810 |
| Tasa de aceptación final | ~86% |

**Distribución por categoría (top 5):**

| Categoría | Pares |
|---|---|
| País | 925 |
| Santa Cruz | 579 |
| Deportes | 556 |
| Sociales | 503 |
| Economía | 463 |

### Bug encontrado y corregido: prompt inicial con 33% de aceptación

El primer prompt genérico con `temperature=0.7` generaba respuestas donde el
LLM **parafraseaba** en vez de copiar literalmente (ej. "el 22 de marzo"
→ "el 22 de Marzo", cambiando la mayúscula; o directamente inventaba frases).
Solo el 33% de los pares pasaba la validación de substring exacto.

**Solución:** se reescribió el prompt con reglas anti-paráfrasis explícitas y
se bajó `temperature=0.3`. La aceptación subió a **83%+**.

### Bug encontrado y corregido: respuestas cortadas a mitad de palabra

`str.find(answer)` encontraba la posición correcta pero a veces la respuesta
empezaba/terminaba dentro de una palabra:
- `"el 22 de marzo"` dentro de `"**d**el 22 de marzo"` → perdía la "d"
- `"7"` dentro de `"**7**8"` → capturaba solo el primer dígito

Afectaba a **79 / 5 175 pares (1.5%)**. Se creó `src/text_utils.py` con
`find_literal_answer()` + `snap_to_word_boundaries()` para ajustar el span a
límites de palabra. Se repararon los 79 pares sin descartar ninguno
(`qa_generate.py --repair-boundaries`).

---

## E2 — Nicole | QA: Validación y lector (FASE 3)

### ¿Qué se hizo?

Se tomaron los 5 175 pares de FASE 2 y se:
1. **Validó la calidad** sobre una muestra de 300 pares (revisión automatizada)
2. **Dividió** en 3 splits sin fuga de artículos: train / val / test

### Script y cómo correrlo

```bash
# Exportar muestra de 300 pares a CSV
uv run python src/qa_validate_split.py

# Correr revisión automática (LLM-as-judge)
uv run python src/qa_validate_split.py --auto-review notebooks/validacion_humana.csv

# Calcular estadísticas de calidad desde el CSV
uv run python src/qa_validate_split.py --compute-quality

# Hacer los splits (se hace al final de main())
uv run python src/qa_validate_split.py
```

**Archivos clave:**
- `src/qa_validate_split.py` — script principal
- `notebooks/validacion_humana.csv` — 300 pares para revisión manual/automática
- `data/qa_train.json` — 3 880 pares (entrenamiento)
- `data/qa_val.json` — 647 pares (validación)
- `data/qa_test.json` — 648 pares (benchmark RAG, FASE 7)
- `reports/qa_quality.json` — métricas de calidad

### Validación de calidad (300 pares muestreados)

Se revisan 3 criterios por par:

| Criterio | Descripción | Método |
|---|---|---|
| `correcta` | ¿La respuesta es factualmente correcta? | LLM-as-judge (`mistral-nemo`) |
| `extractiva` | ¿La respuesta es un span limpio del texto? | Chequeo determinístico de límites de palabra |
| `pregunta_clara` | ¿La pregunta es comprensible? | LLM-as-judge (`mistral-nemo`) |

**⚠️ Importante:** la revisión automática **NO es revisión humana real**. Queda
documentada como "automatizada" en `reports/qa_quality.json` (campo `metodo`).

**Resultados obtenidos:**

| Criterio | Tasa |
|---|---|
| Correcta | **95.0%** |
| Extractiva | **100%** |
| Pregunta clara | **99.3%** |

### Pendiente: revisión humana real

El CSV `notebooks/validacion_humana.csv` tiene columnas `correcta`,
`extractiva`, `pregunta_clara` para editar a mano (poner `1`/`0`). Una vez
revisado manualmente, correr:

```bash
uv run python src/qa_validate_split.py --compute-quality
```

Esto sobreescribe `reports/qa_quality.json` con los números reales.

### Splits (división train/val/test)

La división se hace a **nivel de artículo** (todos los pares de un artículo van
al mismo split) para evitar que el modelo "recuerde" el contexto de entrenamiento
al evaluarse. Proporción 6:1:1 ajustada a los 5 175 pares reales:

| Split | Pares | Uso |
|---|---|---|
| `qa_train.json` | 3 880 | Entrenar modelos lectores (fine-tuning opcional) |
| `qa_val.json` | 647 | Ajustar hiperparámetros durante entrenamiento |
| `qa_test.json` | 648 | Evaluación final RAG (FASE 7) — NO usar antes |

---

## E3 — Alejandro | NER: Etiquetado (FASE 1)

### ¿Qué se hizo?

Se procesaron los 18 491 chunks del corpus con **spaCy** para extraer entidades
nombradas (personas, organizaciones, lugares) y guardarlas como metadatos en
cada chunk. Esto permite al retriever dar prioridad a chunks que mencionan las
mismas entidades que aparecen en la consulta del usuario.

### ¿Por qué NER en los chunks y no en los artículos?

El sistema RAG trabaja a nivel de **chunk** (fragmentos de ~500 palabras). El
retrieval recupera chunks, no artículos completos. Para que el boost NER
funcione en FASE 5, las entidades tienen que estar en el mismo objeto que se
recupera.

### Script y cómo correrlo

```bash
# Ya corrido (13 min en CPU). No volver a lanzar sin querer.
uv run python src/enrich_ner.py
```

**Archivos clave:**
- `src/enrich_ner.py` — script principal
- `eldeber-dataset/eldeber_chunks.jsonl` — entrada (18 491 chunks, NO modificar)
- `data/chunks_ner.jsonl` — salida (mismos chunks + campo `entities`)

### Modelo NER

`es_core_news_lg` de spaCy — modelo grande en español, entrenado en noticias.
Para maximizar velocidad, se desactivan los componentes del pipeline que no se
necesitan:

```python
import spacy
nlp = spacy.load("es_core_news_lg",
    disable=["morphologizer", "parser", "attribute_ruler", "lemmatizer"])
# Solo quedan activos: tok2vec + ner
```

Procesa todos los chunks en lotes (`batch_size=64`) con barra de progreso.
Tiempo: **~13 minutos en CPU**.

### Esquema de salida por chunk

Cada línea de `data/chunks_ner.jsonl` es igual al chunk original de
`eldeber_chunks.jsonl` pero con un campo extra:

```json
{
  "chunk_id": "12345_0",
  "article_id": "12345",
  "title": "...",
  "text": "...",
  "entities": {
    "PER": ["evo morales", "luis arce"],
    "ORG": ["gobierno", "asamblea legislativa"],
    "LOC": ["bolivia", "santa cruz", "la paz"]
  }
}
```

Las entidades están **deduplicadas y en minúsculas** para facilitar el match
case-insensitive en el retriever.

### Tipos de entidades extraídas

| Label | Qué detecta | Ejemplo |
|---|---|---|
| `PER` | Personas | `"evo morales"`, `"jeanine áñez"` |
| `ORG` | Organizaciones | `"gobierno"`, `"asamblea"`, `"bancada"` |
| `LOC` | Lugares | `"bolivia"`, `"santa cruz"`, `"cochabamba"` |

### Resultado verificado

- 18 491 chunks procesados, 18 491 con campo `entities` → **100%** ✔
- Spot-check manual: se verificaron 3 chunks con entidades no vacías
  (`"evo morales"`, `"rodrigo paz"`, `"villa tunari"`) ✔

---

## E4 — Leandro | NER: Modelo / Indexación (FASE 4)

### ¿Qué se hizo?

Se convirtieron los 18 491 chunks en **vectores numéricos (embeddings)** y se
construyó un índice FAISS para hacer búsqueda semántica eficiente. Este índice
es el componente "denso" del retriever híbrido de FASE 5.

### ¿Qué son los embeddings y para qué sirven?

Un embedding es una representación numérica de un texto (vector de 768
dimensiones). Textos con significado similar tienen vectores cercanos en el
espacio. Esto permite recuperar chunks relevantes para una consulta **incluso si
no comparten palabras exactas** (búsqueda semántica vs. búsqueda léxica de BM25).

### Script y cómo correrlo

```bash
# Ya corrido (~5.5 min en GPU RTX 3060). No volver a lanzar sin querer.
uv run python src/indexing.py
```

**Archivos clave:**
- `src/indexing.py` — script principal
- `data/chunks_ner.jsonl` — entrada (de FASE 1)
- `data/faiss_index/index.faiss` — el índice vectorial (binario)
- `data/faiss_index/mapping.pkl` — mapeo `índice → chunk completo`

### Modelo de embeddings

**`intfloat/multilingual-e5-base`** — modelo multilingüe de HuggingFace,
optimizado para recuperación de información. Requiere prefijos especiales:

```python
# Para chunks del corpus (indexación):
texto = "passage: " + chunk["text"]

# Para consultas del usuario (búsqueda):
texto = "query: " + consulta_usuario
```

Sin estos prefijos el modelo funciona peor. Están implementados en
`indexing.py::embed_passages()` y `indexing.py::embed_query()`.

### FAISS: IndexFlatIP

Se usa **`IndexFlatIP`** (Inner Product) con vectores **normalizados a L2**.
Esto es equivalente a coseno de similitud pero más eficiente de calcular.

```python
import faiss, numpy as np

embeddings = model.encode(textos)        # shape: (N, 768)
faiss.normalize_L2(embeddings)           # normalizar in-place
index = faiss.IndexFlatIP(768)           # 768 = dimensión del modelo
index.add(embeddings)                    # agregar todos los chunks
```

Score = 1.0 → chunks idénticos. Score > 0.8 → muy relevantes.

### API de búsqueda

```python
from src.indexing import load_index, search

index, mapping = load_index("data/faiss_index")
resultados = search(model, index, mapping, query="elecciones en Bolivia", k=5)
# Devuelve: lista de chunks con su score de similitud
```

### Resultado verificado

- Índice con 18 491 vectores guardado y recargado correctamente ✔
- Búsqueda de prueba "elecciones en Bolivia" → 5 chunks coherentes
  con scores **0.8695 – 0.8752** (TSE, balotaje, votación exterior) ✔

---

## E5 — Jose Alfredo | RAG: Backend (FASES 5 y 6)

### ¿Qué se hizo?

Se construyeron los dos módulos centrales del sistema RAG:
1. **FASE 5 — Retriever híbrido:** recupera los chunks más relevantes para una consulta
2. **FASE 6 — Pipeline RAG:** genera una respuesta en lenguaje natural basada en esos chunks, con citas reales

### FASE 5: Retriever híbrido (`src/retriever.py`)

#### Tres modos de recuperación

| Modo | Técnica | Qué busca |
|---|---|---|
| `bm25` | BM25 (léxico) | Palabras exactas — preciso en nombres propios/fechas |
| `dense` | FAISS (semántico) | Significado — encuentra sinónimos y conceptos |
| `hybrid` | BM25 + FAISS + NER boost | Combina ambos + prioriza entidades mencionadas |

#### Fusión RRF (Reciprocal Rank Fusion)

BM25 y FAISS producen scores en escalas completamente distintas (BM25 puede
dar 12.4, FAISS da 0.87) → no se pueden sumar directamente. En cambio, se usan
solo los **rangos** de cada lista:

```
score_RRF(chunk) = Σ  1 / (k + rango_en_lista_i)
                  listas
```

Con k=60. Esto combina BM25 y FAISS sin necesidad de normalizar ni calibrar pesos.
Se toman el top-100 de cada retriever y se fusionan → top-5 final.

#### Boost NER

La consulta del usuario se procesa con spaCy para extraer entidades. A los
chunks que contienen esas mismas entidades (match case-insensitive) se les
suma **+1.0 al score fusionado** antes de cortar a top-5.

**Importante:** es un boost, NO un filtro. Si NER no detecta nada o no hay
matches, todos los chunks reciben score sin boost (nadie es excluido).

```python
# Ejemplo de uso
from src.retriever import retrieve

chunks = retrieve("¿Qué pasó con Evo Morales?", k=5, mode="hybrid")
# Devuelve lista de chunks, los que mencionan "evo morales" tienen score más alto
```

### FASE 6: Pipeline RAG (`src/rag_pipeline.py`)

#### Flujo completo

```
consulta del usuario
        ↓
   retriever.retrieve(query, k=5, mode="hybrid")
        ↓
   5 chunks relevantes
        ↓
   build_context(chunks)  → texto con los fragmentos numerados
        ↓
   LLM (mistral-nemo / llama3.1:8b)
   + system prompt anti-alucinación
        ↓
   respuesta en lenguaje natural
        ↓
   dedup_sources(chunks)  → fuentes reales de la metadata
        ↓
   {respuesta, fuentes: [{title, date, url, author}]}
```

#### System prompt anti-alucinación

```
Eres un asistente de noticias bolivianas. Responde ÚNICAMENTE basándote en los
fragmentos de noticias proporcionados. Si la respuesta no está en los fragmentos,
di exactamente: "No encontré información sobre eso en el corpus de El Deber."
Al final de tu respuesta, cita las fuentes usadas con este formato:
[Fuente: <título> — <fecha> — <url>]
```

Las fuentes en el output (`fuentes`) vienen de la **metadata real de los chunks**
(título, fecha, url, autor del artículo original), no del texto libre del LLM.
Esto garantiza que las citas siempre sean correctas.

#### Bug encontrado y corregido: detección de "no encontrado"

El LLM no siempre reproduce la frase exacta del prompt. En vez de
`"No encontré información sobre **eso**..."`, escribía
`"No encontré información sobre **la receta del ramen**..."`. El chequeo
exacto `NOT_FOUND_PHRASE in respuesta` fallaba y devolvía fuentes igual
(inconsistente: dice "no encontré" pero devuelve fuentes).

**Solución:** se cambió a detección por prefijo:
```python
if respuesta.lower().startswith("no encontré información"):
    return {"respuesta": respuesta, "fuentes": []}
```

#### API pública

```python
from src.rag_pipeline import answer

resultado = answer("¿Qué pasó con las elecciones en Bolivia en 2020?")
print(resultado["respuesta"])   # texto de la respuesta
print(resultado["fuentes"])     # [{title, date, url, author}, ...]
```

#### Proveedor LLM conmutable por `.env`

```bash
# Usar OpenRouter (por defecto)
LLM_PROVIDER=openrouter

# Usar Ollama local (gratis, sin API key)
LLM_PROVIDER=ollama
GEN_MODEL_OLLAMA=llama3.1:8b
```

---

## E6 — Diego | RAG: Evaluación + UI (FASES 7 y 8)

### ¿Qué se hizo?

1. **FASE 7:** Evaluación objetiva del retriever con RAGAS + demo interactiva Gradio
2. **FASE 8:** Todos los entregables finales (dataset en HF, informe, README, repo GitHub)

### FASE 7a: Evaluación RAGAS (`src/evaluate_ragas.py`)

#### ¿Qué mide RAGAS?

RAGAS evalúa el pipeline RAG completo con 4 métricas, cada una midiendo un
aspecto distinto (scores de 0 a 1, más alto = mejor):

| Métrica | ¿Qué mide? |
|---|---|
| **Faithfulness** | ¿La respuesta se basa SOLO en los chunks recuperados? (sin alucinar) |
| **Answer Relevancy** | ¿La respuesta responde lo que se preguntó? |
| **Context Recall** | ¿Los chunks recuperados contienen la info necesaria para responder? |
| **Context Precision** | ¿Los chunks recuperados son todos relevantes (sin ruido)? |

RAGAS usa un LLM-juez interno para calcular estas métricas: hace múltiples
llamadas a la API por pregunta por métrica — por eso es muy costoso en tiempo
(~18 min para 3 preguntas en 1 config; ~3.3 horas para 20 preguntas × 3 configs).

#### Comparación de 3 configuraciones de retriever

```bash
uv run python src/evaluate_ragas.py \
    --n-questions 20 \
    --configs baseline dense hybrid \
    --results-out reports/ragas_results.json \
    --table-out reports/ragas_table.md
```

#### Resultados reales (n=20 preguntas por config)

| Config | Retriever | Faithfulness | Answer Relevancy | Context Recall | Context Precision |
|---|---|---|---|---|---|
| Baseline | BM25 | 0.700 | 0.7398 | **0.925** | 0.7564 |
| Dense | FAISS | 0.645 | 0.7879 | 0.900 | 0.7512 |
| **Híbrido** | BM25+FAISS+NER | 0.6175 | **0.7948** | 0.850 | **0.7734** |

**Interpretación honesta:** el híbrido no gana en todo (contrario a lo esperado
en el plan). BM25 tiene mejor Context Recall y Faithfulness. Híbrido gana en
Answer Relevancy y Context Precision. Con n=20 hay ruido estadístico real —
no se debe sobreinterpretar sin una muestra mayor.

#### Bug de dependencias encontrado y corregido

`ragas==0.4.3` no se podía ni importar con `langchain-community>=0.4`:
```
ModuleNotFoundError: No module named 'langchain_community.chat_models.vertexai'
```
Ese submódulo fue eliminado en versiones nuevas. **Solución:** se fijó
`langchain-community==0.3.31` en `pyproject.toml`.

Para el LLM-juez se usa `ragas.llms.llm_factory` (nativo, sin langchain).
Para embeddings de `AnswerRelevancy` se usa `langchain_community.embeddings.HuggingFaceEmbeddings`
(necesita la interfaz `embed_query` que el wrapper nativo de ragas no expone).

### FASE 7b: Demo Gradio (`app.py`)

```bash
uv run python app.py
# Abre http://localhost:7860 en el navegador
```

La interfaz tiene:
- **Caja de texto**: escribir la pregunta
- **Selector de modo**: Híbrido / Denso (FAISS) / Léxico (BM25)
- **Checkbox "mostrar chunks"**: ver los fragmentos recuperados (debug)
- **Output**: respuesta en lenguaje natural + fuentes citadas (título, fecha, URL, autor)

Validado end-to-end conectando al servidor real vía `gradio_client` (API HTTP),
no solo llamando las funciones Python directamente.

### FASE 8: Entregables finales

#### Dataset en Hugging Face Datasets

```bash
uv run python src/prepare_hf_dataset.py --push LewisZel/eldeber-qa
```

Dataset subido como **privado** en: https://huggingface.co/datasets/LewisZel/eldeber-qa

| Split | Pares |
|---|---|
| train | 3 880 |
| validation | 647 |
| test | 648 |

#### Repo en GitHub

Repo privado con todo el código + datos (dataset incluido):
https://github.com/Wylewis/Project-NLP

Colaboradores con acceso de escritura: Steven, Nicole, Alejandro, Leandro, Diego.

#### Documentación generada

| Archivo | Contenido |
|---|---|
| `README.md` | Instrucciones de setup y reproducción paso a paso |
| `INFORME.md` | Informe técnico completo con resultados reales de todas las fases |
| `PLANNING.md` | Documento de ejecución técnico con checkboxes por fase |
| `reports/ragas_table.md` | Tabla comparativa de retrievers |
| `reports/qa_gen_stats.json` | Estadísticas de generación QA |
| `reports/qa_quality.json` | Métricas de calidad de los pares QA |
| `reports/ragas_results.json` | Resultados RAGAS numéricos |

---

## Cómo correr el proyecto desde cero

```bash
# 1. Clonar el repo (necesitan ser colaboradores o usar el link directo)
git clone https://github.com/Wylewis/Project-NLP.git
cd Project-NLP

# 2. Instalar dependencias
uv sync

# 3. Configurar variables de entorno
cp .env.example .env
# Editar .env con las keys reales (pedir a Diego)

# 4. Descargar modelo spaCy
uv run python -m spacy download es_core_news_lg

# 5. Verificar el dataset
uv run python src/inspect_dataset.py

# El resto de las fases ya están corridas.
# Para la demo:
uv run python app.py
```

### Variables de entorno requeridas (`.env`)

| Variable | Para qué sirve |
|---|---|
| `OPENROUTER_API_KEY` | LLM para QA (FASE 2), RAG (FASE 6) y evaluación RAGAS (FASE 7) |
| `LLM_PROVIDER` | `openrouter` o `ollama` (fallback local gratuito) |
| `HF_TOKEN` | Subir/leer el dataset de HF (FASE 8) |
| `QA_GEN_MODEL` | Modelo para generar QA (default: `mistralai/mistral-nemo`) |
| `RAG_GEN_MODEL` | Modelo para respuestas RAG (default: `mistralai/mistral-nemo`) |

---

## Pendientes del proyecto

| Prioridad | Tarea | Responsable |
|---|---|---|
| 🔴 Alta | Revisión humana real de `notebooks/validacion_humana.csv` (300 pares) | E2 Nicole |
| 🟡 Media | Despliegue de `app.py` en Hugging Face Spaces | E6 Diego |
| ⚪ Sin confirmar | Presentación 15 min + demo en vivo (verificar con el syllabus real) | Todo el equipo |
| 🟢 Opcional | Fine-tuning de `deepset/xlm-roberta-base-squad2` sobre `qa_train.json` | E2 Nicole |
| 🟢 Opcional | Reranker cross-encoder sobre el retriever híbrido | E5 Jose Alfredo |
