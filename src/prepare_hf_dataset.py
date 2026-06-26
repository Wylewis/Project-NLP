import argparse
import json

from datasets import Dataset, DatasetDict

import config

HF_DATASET_DIR = config.DATA_DIR / "hf_dataset"


def load_split(path):
    """
    Carga un archivo JSON (no JSONL) que contiene una lista de ejemplos de QA.
    
    Args:
        path (Path): Ruta al archivo .json (o .jsonl si se usa read_text)
        
    Returns:
        list: Lista de diccionarios con los campos 'id', 'context', 'question', 'answers'.
    """

    return json.loads(path.read_text(encoding="utf-8"))


def to_hf_dataset(rows):
    """
    Convierte una lista de ejemplos de QA al formato de Dataset de Hugging Face.
    
    El formato de entrada esperado es:
        {
            "id": str,
            "context": str,
            "question": str,
            "answers": {
                "text": list[str],       # lista con una única respuesta (SQuAD-style)
                "answer_start": list[int]  # posición de inicio de la respuesta en el contexto
            }
        }
    
    Args:
        rows (list): Lista de diccionarios con los campos QA.
        
    Returns:
        Dataset: Objeto Dataset de Hugging Face listo para usar en entrenamiento/evaluación.
    """

    return Dataset.from_list(
        [
            {
                "id": r["id"],
                "context": r["context"],
                "question": r["question"],
                "answers": {
                    "text": r["answers"]["text"],
                    "answer_start": r["answers"]["answer_start"],
                },
            }
            for r in rows
        ]
    )


DATASET_CARD = """---
language: es
license: other
task_categories:
- question-answering
pretty_name: El Deber QA (Bolivia)
---

# El Deber QA — Preguntas y respuestas extractivas de noticias bolivianas

> **Uso restringido.** Generado a partir de un corpus de El Deber (eldeber.com.bo)
> distribuido únicamente con fines académicos. **No redistribuir públicamente.**
> Este repositorio de dataset debe mantenerse **privado/gated** en Hugging Face.

## Resumen

Dataset de QA extractivo (estilo SQuAD v1.1) generado sintéticamente con un LLM
(`mistralai/mistral-nemo` vía OpenRouter) sobre artículos de noticias bolivianas
de El Deber, para un proyecto académico de NLP (curso de Procesamiento de
Lenguaje Natural).

| Split | Pares |
|---|---|
| train | 3880 |
| validation | 647 |
| test | 648 |
| **Total** | **5175** |

Split realizado a **nivel artículo** (un mismo artículo nunca aparece en dos
splits distintos), para evitar fuga de información.

## Esquema

| Campo | Tipo | Descripción |
|---|---|---|
| `id` | string | `{article_id}_{índice}` |
| `context` | string | Cuerpo completo del artículo |
| `question` | string | Pregunta generada |
| `answers.text` | list[string] | Respuesta (1 elemento, formato SQuAD) |
| `answers.answer_start` | list[int] | Posición de inicio en `context` |

Todas las respuestas son **substrings literales exactos** de `context`, verificado
programáticamente al 100% (incluye chequeo de límites de palabra, no solo
substring crudo — ver metodología).

## Metodología y calidad real (no estimada)

- **Generación**: muestreo estratificado por categoría de 2000 artículos,
  3 preguntas/artículo solicitadas al LLM. De ~6000 pares candidatos, **5175
  aceptados** (≥5000 mínimo, cerca del objetivo de 6000) tras descartar pares
  no-extractivos.
- **Bug corregido**: 79/5175 pares (1.5%) tenían el span de respuesta cortado a
  mitad de palabra (ej. "el 22 de marzo" dentro de "del 22 de marzo"); se
  repararon extendiendo el span a límites de palabra, sin descartar ninguno.
- **Revisión de calidad** sobre una muestra de 300 pares (automatizada vía
  LLM-as-judge, **no es revisión humana real** — documentado así para
  transparencia): `correcta`=95.0%, `extractiva`=100%, `pregunta_clara`=99.3%.

## Procedencia

Artículos extraídos de eldeber.com.bo con fines académicos. El contenido de los
artículos es propiedad de El Deber; este dataset hereda esa restricción de uso.
"""


def main():
    """
    Función principal que orquesta la creación y publicación del dataset QA.

    Flujo:
    1. Parsea argumentos de línea de comandos: --push (opcional) para subir al Hub.
    2. Carga los tres splits (train, validation, test) desde los archivos configurados.
    3. Convierte cada split a Dataset de Hugging Face.
    4. Agrupa los tres splits en un DatasetDict (estructura estándar para datasets con splits).
    5. Guarda el dataset localmente en formato `datasets` (carpeta con varios archivos).
    6. Escribe un README.md en esa misma carpeta.
    7. Si se proporciona el argumento --push:
        - Verifica que exista el token de Hugging Face en config.HF_TOKEN.
        - Sube el dataset al Hub como repositorio privado.
        - También sube el README.md mediante la API de upload_file.
        - Muestra la URL de acceso.
        En caso contrario, solo informa que no se subió y da una pista para hacerlo.
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--push", metavar="usuario/repo", help="Sube el dataset a HF Hub (privado) en vez de solo guardarlo local")
    args = parser.parse_args()

    train = to_hf_dataset(load_split(config.QA_TRAIN))
    val = to_hf_dataset(load_split(config.QA_VAL))
    test = to_hf_dataset(load_split(config.QA_TEST))

    ds = DatasetDict({"train": train, "validation": val, "test": test})

    HF_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(HF_DATASET_DIR))
    (HF_DATASET_DIR / "README.md").write_text(DATASET_CARD, encoding="utf-8")

    print(ds)
    print(f"\nGuardado en {HF_DATASET_DIR}")

    if args.push:
        if not config.HF_TOKEN:
            raise SystemExit("Falta HF_TOKEN en .env")
        ds.push_to_hub(args.push, private=True, token=config.HF_TOKEN)
        from huggingface_hub import upload_file

        upload_file(
            path_or_fileobj=str(HF_DATASET_DIR / "README.md"),
            path_in_repo="README.md",
            repo_id=args.push,
            repo_type="dataset",
            token=config.HF_TOKEN,
        )
        print(f"\nSubido como privado -> https://huggingface.co/datasets/{args.push}")
    else:
        print("\nPara subirlo a Hugging Face Hub (privado), correr con --push usuario/repo")


if __name__ == "__main__":
    main()
