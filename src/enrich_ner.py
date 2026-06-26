import json

import spacy
from tqdm import tqdm

import config

DISABLE = ["morphologizer", "parser", "attribute_ruler", "lemmatizer"]


def load_jsonl(path):
    """
    Lee un archivo en formato JSONL (JSON Lines).
    Cada línea del archivo es un objeto JSON independiente.
    
    Args:
        path (str): Ruta al archivo .jsonl
        
    Returns:
        list: Una lista de diccionarios, donde cada diccionario 
                corresponde a una línea del archivo.
    """
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def extract_entities(doc):
    """
    Extrae y normaliza las entidades nombradas de cada uno de los artículos de El Deber procesado por spaCy.
    
    Args:
        doc (spacy.tokens.Doc): Documento ya procesado por el pipeline de spaCy.
        
    Returns:
        dict: Diccionario con tres claves (PER, ORG, LOC). Cada clave contiene 
                una lista alfabética de strings en minúscula (sin duplicados) 
                correspondientes a las entidades encontradas.
    """
    return {
        # PER (Personas): extrae texto, lo pasa a minúscula, elimina duplicados con set() y ordena alfabéticamente.
        "PER": sorted({e.text.lower() for e in doc.ents if e.label_ == "PER"}),
        # ORG (Organizaciones / Empresas)
        "ORG": sorted({e.text.lower() for e in doc.ents if e.label_ == "ORG"}),
        # LOC (Ubicaciones geográficas, ciudades, países, etc.)
        "LOC": sorted({e.text.lower() for e in doc.ents if e.label_ == "LOC"}),
    }


def main():
    """
    Función principal de extracción de entidades.
    
    1. Carga el modelo de spaCy (con los componentes innecesarios desactivados).
    2. Carga los 'chunks' de texto desde un archivo JSONL de entrada.
    3. Crea el directorio de salida si no existe.
    4. Procesa los textos en lotes (batch) para ser eficiente con la memoria y CPU.
    5. Para cada chunk, extrae sus entidades y escribe el resultado en un nuevo JSONL.
    6. Guarda hasta 3 ejemplos con entidades no vacías para hacer un 'spot-check' 
        (verificación rápida) y los imprime en consola.
    """
    # Cargamos el modelo de spaCy especificado en config, desactivando los pipes innecesarios
    nlp = spacy.load(config.SPACY_MODEL, disable=DISABLE)

    # Cargamos todos los chunks (fragmentos de texto) desde el archivo de entrada
    chunks = load_jsonl(config.CHUNKS)

    # Creamos el directorio donde se guardará el archivo de salida (si no existe)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Lista para almacenar hasta 3 chunks de ejemplo que tengan entidades detectadas
    spot_checks = []

    # Abrimos el archivo de salida en modo escritura
    with open(config.CHUNKS_NER, "w", encoding="utf-8") as out:

        # Generador que extrae solo el campo 'text' de cada chunk (ahorra memoria)
        texts = (c["text"] for c in chunks)

        # Procesa los textos en lote (batch_size=64) para mayor rendimiento.
        # nlp.pipe es mucho más rápido que llamar a nlp() en un bucle.
        docs = nlp.pipe(texts, batch_size=64)

        # Iteramos emparejando cada chunk original con su documento procesado.
        # tqdm muestra una barra de progreso para saber el avance.
        for chunk, doc in tqdm(zip(chunks, docs), total=len(chunks), desc="NER"):

            # Añadimos al chunk actual un nuevo campo 'entities' con las entidades extraídas
            chunk["entities"] = extract_entities(doc)

            # Escribimos el chunk (ahora enriquecido) como una línea JSON en el archivo de salida
            out.write(json.dumps(chunk, ensure_ascii=False) + "\n")

            # Si aún no tenemos 3 ejemplos para spot-check y este chunk tiene ALGUNA entidad 
            # (es decir, PER, ORG o LOC no están vacías), lo guardamos.
            if len(spot_checks) < 3 and any(chunk["entities"].values()):
                spot_checks.append(chunk)

    # Impresión de resultados y estadísticas en consola
    print(f"{len(chunks)} chunks procesados -> {config.CHUNKS_NER}")
    print("\nSpot-check (3 chunks con entidades no vacías):")
    for c in spot_checks:
        print(f"\nchunk_id={c['chunk_id']}")
        print(f"  entities={c['entities']}")


if __name__ == "__main__":
    main()
