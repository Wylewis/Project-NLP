import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import gradio as gr

from rag_pipeline import answer

MODE_LABELS = {"Híbrido (BM25+FAISS+NER)": "hybrid", "Denso (FAISS)": "dense", "Léxico (BM25)": "bm25"}


def responder(pregunta, modo_label, mostrar_chunks):
    if not pregunta.strip():
        return "Escribí una pregunta.", "", ""

    mode = MODE_LABELS[modo_label]
    result = answer(pregunta, mode=mode)

    fuentes_md = "\n".join(
        f"- **{f['title']}** — {f['date']} — {f['author']} — [{f['url']}]({f['url']})"
        for f in result["fuentes"]
    ) or "_Sin fuentes (no se encontró información en el corpus)._"

    chunks_md = ""
    if mostrar_chunks:
        from retriever import get_retriever

        chunks = get_retriever().retrieve(pregunta, k=5, mode=mode)
        chunks_md = "\n\n".join(
            f"**[{i+1}] score={c['score']:.4f} boost={c['entity_boosted']}**\n{c['text'][:400]}..."
            for i, c in enumerate(chunks)
        )

    return result["respuesta"], fuentes_md, chunks_md


with gr.Blocks(title="El Deber — RAG de noticias bolivianas") as demo:
    gr.Markdown("# El Deber — Asistente RAG de noticias bolivianas\nPreguntá sobre noticias del corpus de El Deber.")

    with gr.Row():
        with gr.Column(scale=2):
            pregunta = gr.Textbox(label="Pregunta", placeholder="¿Qué pasó con Evo Morales recientemente?")
            modo = gr.Radio(
                list(MODE_LABELS.keys()), value="Híbrido (BM25+FAISS+NER)", label="Modo de recuperación"
            )
            mostrar_chunks = gr.Checkbox(label="Mostrar chunks recuperados (debug)", value=False)
            boton = gr.Button("Preguntar", variant="primary")
        with gr.Column(scale=3):
            respuesta = gr.Textbox(label="Respuesta", lines=6, interactive=False)
            fuentes = gr.Markdown(label="Fuentes citadas")
            chunks_out = gr.Markdown(label="Chunks recuperados")

    boton.click(responder, inputs=[pregunta, modo, mostrar_chunks], outputs=[respuesta, fuentes, chunks_out])
    pregunta.submit(responder, inputs=[pregunta, modo, mostrar_chunks], outputs=[respuesta, fuentes, chunks_out])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0")
