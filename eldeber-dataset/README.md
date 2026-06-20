# Dataset El Deber — Noticias bolivianas (NLP)

Corpus de artículos de noticias en español extraídos de
[eldeber.com.bo](https://eldeber.com.bo) para uso **académico** en el curso de
Procesamiento de Lenguaje Natural (tareas de QA y RAG).

> **Aviso de uso**: Este corpus se distribuye únicamente con fines educativos y
> de investigación dentro del curso. El contenido de los artículos es propiedad
> de El Deber. No redistribuir públicamente ni usar con fines comerciales.

## Resumen

| Métrica | Valor |
|---------|-------|
| Artículos únicos | 11 561 |
| Chunks para RAG | 18 491 |
| Rango de fechas | 2020-06-17 → 2026-02-28 |
| Palabras totales | 6 298 430 |
| Palabras por artículo (promedio) | 545 |
| Artículos con fecha | 99.9 % |
| Artículos con tags | 91.6 % |
| Idioma | Español (es-BO) |

### Distribución por categoría (top)

| Categoría | Artículos |
|-----------|-----------|
| País | 2 008 |
| Santa Cruz | 1 244 |
| Deportes | 1 179 |
| Sociales | 1 120 |
| Educación | 1 116 |
| Economía | 1 041 |
| Opinión | 976 |
| Varios | 892 |
| Mundo | 487 |
| Geeked | 414 |
| Escenas | 373 |
| Salud | 335 |
| Cultura | 134 |

## Archivos

| Archivo | Formato | Descripción |
|---------|---------|-------------|
| `eldeber_dataset.jsonl` | JSON Lines | Un artículo por línea, texto completo + metadatos |
| `eldeber_dataset.csv` | CSV | Misma información, tabular (tags separados por `\|`) |
| `eldeber_chunks.jsonl` | JSON Lines | Fragmentos de ~500 palabras (overlap 100) para RAG |
| `samples/` | — | Primeras 5 filas de cada archivo, para previsualización rápida |

### Esquema — `eldeber_dataset.jsonl` / `.csv`

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `id` | string | Identificador único (hash de 12 caracteres) |
| `url` | string | URL original del artículo |
| `title` | string | Titular |
| `subtitle` | string | Bajada / entradilla |
| `date` | string | Fecha de publicación (ISO 8601) |
| `author` | string | Autor o agencia |
| `category` | string | Slug de categoría (p. ej. `pais`) |
| `category_label` | string | Etiqueta legible (p. ej. `País`) |
| `body` | string | Cuerpo completo del artículo (limpio) |
| `tags` | lista\[string] | Etiquetas temáticas (en CSV: separadas por `\|`) |
| `word_count` | int | Número de palabras del cuerpo |
| `char_count` | int | Número de caracteres del cuerpo |

### Esquema — `eldeber_chunks.jsonl`

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `chunk_id` | string | `{article_id}_{chunk_index}` |
| `article_id` | string | Referencia al `id` del artículo |
| `url`, `title`, `date`, `category`, `author` | string | Metadatos heredados del artículo |
| `chunk_index` | int | Posición del fragmento dentro del artículo (0-based) |
| `total_chunks` | int | Número total de fragmentos del artículo |
| `text` | string | Texto del fragmento (~500 palabras) |

## Cómo cargarlo

### Python estándar

```python
import json

with open("eldeber_dataset.jsonl", encoding="utf-8") as f:
    articles = [json.loads(line) for line in f]

print(len(articles), "artículos")
print(articles[0]["title"])
```

### pandas

```python
import pandas as pd

df = pd.read_csv("eldeber_dataset.csv")
print(df["category_label"].value_counts())
```

### Hugging Face Datasets

```python
from datasets import load_dataset

ds = load_dataset("json", data_files="eldeber_dataset.jsonl", split="train")
chunks = load_dataset("json", data_files="eldeber_chunks.jsonl", split="train")
```

## Notas para el proyecto

- **Tarea 1 (QA)**: usar `body` de `eldeber_dataset.jsonl` como contexto para
  generar pares pregunta–respuesta sintéticos.
- **Tarea 2 (RAG)**: indexar `eldeber_chunks.jsonl`; cada chunk ya trae la
  metadata necesaria para citar la fuente (URL, título, fecha, autor).
- El enriquecimiento con entidades (spaCy `es_core_news_lg`, visto en la
  Semana 13) se aplica sobre los chunks en la etapa de indexación.

## Procedencia

Extraído con el scraper del repositorio (`scraper/`) mediante rastreo de
categorías y sitemaps, respetando delays entre solicitudes. Texto limpiado,
deduplicado y normalizado con `prepare_dataset.py`.
