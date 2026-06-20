import json

import spacy
from tqdm import tqdm

import config

DISABLE = ["morphologizer", "parser", "attribute_ruler", "lemmatizer"]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def extract_entities(doc):
    return {
        "PER": sorted({e.text.lower() for e in doc.ents if e.label_ == "PER"}),
        "ORG": sorted({e.text.lower() for e in doc.ents if e.label_ == "ORG"}),
        "LOC": sorted({e.text.lower() for e in doc.ents if e.label_ == "LOC"}),
    }


def main():
    nlp = spacy.load(config.SPACY_MODEL, disable=DISABLE)
    chunks = load_jsonl(config.CHUNKS)

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)

    spot_checks = []
    with open(config.CHUNKS_NER, "w", encoding="utf-8") as out:
        texts = (c["text"] for c in chunks)
        docs = nlp.pipe(texts, batch_size=64)
        for chunk, doc in tqdm(zip(chunks, docs), total=len(chunks), desc="NER"):
            chunk["entities"] = extract_entities(doc)
            out.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            if len(spot_checks) < 3 and any(chunk["entities"].values()):
                spot_checks.append(chunk)

    print(f"{len(chunks)} chunks procesados -> {config.CHUNKS_NER}")
    print("\nSpot-check (3 chunks con entidades no vacías):")
    for c in spot_checks:
        print(f"\nchunk_id={c['chunk_id']}")
        print(f"  entities={c['entities']}")


if __name__ == "__main__":
    main()
