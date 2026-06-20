import config
from retriever import get_retriever

NOT_FOUND_PHRASE = "No encontré información sobre eso en el corpus de El Deber."

SYSTEM_PROMPT = f"""Eres un asistente de noticias bolivianas. Responde ÚNICAMENTE basándote en los
fragmentos de noticias proporcionados. Si la respuesta no está en los fragmentos,
di exactamente: "{NOT_FOUND_PHRASE}"
Al final de tu respuesta, cita las fuentes usadas con este formato:
[Fuente: <título> — <fecha> — <url>]"""


def build_context(chunks):
    blocks = []
    for i, c in enumerate(chunks, start=1):
        meta = c["metadata"]
        blocks.append(
            f"[Fragmento {i}] {c['text']}\n"
            f"(Fuente: {meta['title']} — {meta['date']} — {meta['url']})"
        )
    return "\n\n".join(blocks)


def dedup_sources(chunks):
    seen = set()
    sources = []
    for c in chunks:
        meta = c["metadata"]
        key = meta["url"]
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "title": meta["title"],
                "date": meta["date"],
                "url": meta["url"],
                "author": meta["author"] or "EL DEBER",
            }
        )
    return sources


def generate_answer(query, chunks):
    context = build_context(chunks)

    client, model = config.get_rag_client_and_model()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Fragmentos de noticias:\n\n{context}\n\nPregunta: {query}"},
        ],
        temperature=0.2,
    )
    respuesta = response.choices[0].message.content.strip()

    # El modelo no siempre reproduce la frase EXACTA del prompt (a veces parafrasea
    # "eso" por el tema puntual), así que se detecta por el prefijo, no por igualdad exacta.
    not_found = respuesta.lower().startswith("no encontré información")
    fuentes = [] if not_found else dedup_sources(chunks)

    return {"respuesta": respuesta, "fuentes": fuentes}


def answer(query, k=config.TOP_K, mode="hybrid"):
    chunks = get_retriever().retrieve(query, k=k, mode=mode)
    return generate_answer(query, chunks)


if __name__ == "__main__":
    print("=== Pregunta dentro del corpus ===")
    result = answer("¿Qué pasó con Evo Morales recientemente?")
    print(result["respuesta"])
    print("\nFuentes:")
    for f in result["fuentes"]:
        print(f"  - {f['title']} ({f['date']}) — {f['url']} — {f['author']}")

    print("\n\n=== Pregunta fuera del corpus ===")
    result = answer("¿Cuál es la receta tradicional del ramen japonés tonkotsu?")
    print(result["respuesta"])
    print("\nFuentes:", result["fuentes"])
