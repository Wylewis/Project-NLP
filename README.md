# El Deber NLP Suite — QA + RAG sobre Noticias Bolivianas

![NLP Pipeline](https://img.shields.io/badge/NLP-Pipeline-blue.svg)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Framework](https://img.shields.io/badge/Framework-LangChain%20%7C%20RAGAS-orange.svg)
![License](https://img.shields.io/badge/Data%20License-Restricted%20%2F%20Academic-red.svg)

Proyecto académico avanzado de Procesamiento de Lenguaje Natural (NLP) enfocado en el contexto informativo boliviano. La suite integra la construcción automatizada de un *dataset* sintético de evaluación extractiva (estilo SQuAD) y el despliegue de un pipeline de **Generación Aumentada por Recuperación (RAG)** con recuperación híbrida, filtros basados en Reconocimiento de Entidades Nombradas (NER) y un sistema estricto de citación auditable.

> ⚠️ **RESTRICCIÓN CRÍTICA DE DISTRIBUCIÓN:** El corpus original (`eldeber-dataset/`) y sus artefactos derivados (`data/`) contienen propiedad intelectual protegida del diario *El Deber* (período 2020–2026). Queda **estrictamente prohibida su redistribución pública**. De acuerdo con el protocolo de privacidad, estos archivos están excluidos del control de versiones mediante `.gitignore` y el repositorio de código se mantiene exclusivamente de forma **local**. Cualquier alojamiento en la nube (como el subido a Hugging Face) debe configurarse mandatoriamente como **privado**.

---

## Arquitectura General del Flujo

El ciclo de vida del proyecto transforma texto periodístico plano en un motor de conocimiento estructurado a través de dos núcleos metodológicos:

eldeber-dataset --> Fase 0: Inspección --> Fase 1: es_core_news_lg (NER) --> Fase 2-3: 5175 pares extractivos (Dataset QA) --> Fase 4-5: Indexación y recuperación híbrida --> Fase 6: Motor de generación (RAG) --> Fase 7: Auditoría (RAGAS) --> Interacción con el usuario

## Estructura del proyecto
Project-NLP/
├── eldeber-dataset/   → Datos fuente inmutables (No versionados)
│   ├── eldeber_dataset.jsonl   (11,561 artículos completos)
│   └── eldeber_chunks.jsonl    (18,491 fragmentos base)
├── data/              → Artefactos intermedios del pipeline (No versionados)
│   ├── chunks_ner.jsonl        (Chunks enriquecidos con entidades PER/ORG/LOC)
│   ├── qa_*.json               (Splits train/val/test del dataset QA sintético)
│   └── faiss_index/            (Índice vectorial denso normalizado para coseno)
├── src/               → Motor del proyecto (Scripts ejecutables modulares)
│   ├── config.py               (Centralización de rutas, modelos y constantes)
│   ├── inspect_dataset.py      (FASE 0: Auditoría cualitativa del corpus)
│   ├── enrich_ner.py           (FASE 1: Extracción optimizada de entidades en CPU)
│   ├── qa_generate.py          (FASE 2: Generador de QA sintético vía LLM)
│   ├── qa_validate_split.py    (FASE 3: Filtro determinístico y división sin fuga)
│   ├── indexing.py             (FASE 4: Creación de embeddings e índice FAISS)
│   ├── retriever.py            (FASE 5: Recuperación híbrida BM25+FAISS con Boost NER)
│   ├── rag_pipeline.py         (FASE 6: Orquestador RAG con mitigación de alucinación)
│   ├── evaluate_ragas.py       (FASE 7: Evaluación científica cuantitativa)
│   └── text_utils.py           (Utilidades de procesamiento y límites de palabra)
├── reports/           → Métricas, estadísticas y tablas de resultados (Versionados)
├── notebooks/         → Registro de validación manual humana (CSV)
├── app.py             → Interfaz gráfica interactiva y cliente E2E (Gradio)
└── pyproject.toml     → Gestión determinística de dependencias y entornos

## Setup e Instalación

El proyecto utiliza [`uv`](https://docs.astral.sh/uv/) como gestor de entornos de alta velocidad. Asegúrese de contar con el corpus en la raíz antes de iniciar.

```bash
# 1. Sincronizar el entorno virtual e instalar dependencias indexadas
uv sync

# 2. Descargar el modelo de lenguaje extendido para spaCy
uv run python -m spacy download es_core_news_lg

# 3. Configurar variables de entorno
cp .env.example .env
```

## Variables de Entorno Disponibles (.env)

| Variable | Descripción |
|---|---|
| `OPENROUTER_API_KEY` | Key de [OpenRouter](https://openrouter.ai) (genera QA y respuestas RAG vía `mistralai/mistral-nemo`) |
| `LLM_PROVIDER` | `openrouter` (default) o `ollama` (fallback local, gratis, requiere `ollama` instalado) |
| `QA_GEN_MODEL` / `RAG_GEN_MODEL` | Modelo a usar en OpenRouter (default `mistralai/mistral-nemo`) |
| `GEN_MODEL_OLLAMA` | Modelo local de Ollama si `LLM_PROVIDER=ollama` (default `llama3.1:8b`) |

## Ejecución del Pipeline Histórico

Las fases deben ejecutarse de manera estrictamente secuencial, ya que cada componente actúa como proveedor de datos del bloque posterior:

### FASE 0: Validar consistencia e integridad estructural del corpus base
uv run python src/inspect_dataset.py

### FASE 1: Extraer entidades PER/ORG/LOC optimizado (~13 min en CPU)
uv run python src/enrich_ner.py

### FASE 2: Generar ~5000 pares QA sintéticos mediante LLM (Inferencia intensiva)
uv run python src/qa_generate.py

### FASE 3: Resolver truncados, validar límites de palabra y segmentar splits (6:1:1)
uv run python src/qa_validate_split.py

### FASE 4: Generar embeddings e índice FAISS IndexFlatIP (~5.5 min en GPU RTX 3060)
uv run python src/indexing.py

### FASE 5: Ejecutar una demostración del buscador híbrido (BM25 + FAISS + Boost NER)
uv run python src/retriever.py

### FASE 6: Probar el motor RAG completo con system prompt anti-alucinación
uv run python src/rag_pipeline.py

### FASE 7: Correr la suite de evaluación automatizada RAGAS (Muestra controlada n=20)
uv run python src/evaluate_ragas.py --n-questions 20

### INTERFAZ: Desplegar el servidor web de la demo interactiva (http://localhost:7860)
uv run python app.py

*Nota de Escalabilidad: Los scripts src/qa_generate.py y src/evaluate_ragas.py incurren en tiempos y costos de API no triviales. Utilice las banderas --n-articles y --n-questions respectivamente para realizar pruebas de humo (smoke tests) con muestras acotadas antes de procesar el volumen completo.*

## Resumen de Resultados Consolidados

- **Dataset Base:** 11,561 artículos únicos procesados en 18,491 fragmentos semánticos, totalizando 6,298,430 palabras bajo una consistencia temporal del 2020 al 2026.
- **Dataset QA Sintético:** 5,175 pares de preguntas y respuestas de carácter 100% extractivo aprobados con éxito. El control de calidad LLM-as-a-judge arrojó un 95% de corrección semántica y un 99.3% de claridad sintáctica.
- **Resultados de Evaluación RAGAS:** 
    - La configuración Híbrida (BM25+FAISS+NER) lideró en Answer Relevancy (0.7948) y Context Precision (0.7734).
    - La configuración Baseline (BM25 Puro) demostró mayor fortaleza en Faithfulness (0.7000) y Context Recall (0.9250) ante entidades explícitas del léxico periodístico local.

## Bugs Corregidos

- Aislamiento de Límites de Palabras: Se solucionó un bug crítico en *`src/text_utils.py`* donde la función nativa find() truncaba cadenas a mitad de palabra (ej. aislar *"el 22 de marzo"* perdiendo caracteres o extrayendo "7" de "78"). Afectaba al 1.5% del dataset (79 pares). Fue corregido extendiendo dinámicamente el span a fronteras lingüísticas estrictas sin pérdida de datos.

- Incompatibilidad regresiva en RAGAS: Se fijó de forma determinística la versión *`langchain-community==0.3.31*` en el *`pyproject.toml*` para evadir un fallo de importación insalvable provocado por la eliminación del módulo VertexAI en la librería de LangChain. Se migró el LLM-juez al constructor nativo *`llm_factory*` de RAGAS para reducir el acoplamiento de dependencias.

## Gestión del Dataset en Cloud (Hugging Face)
Si bien los datos locales están protegidos, el dataset de evaluación QA estructurado puede ser preparado de forma aislada para su almacenamiento remoto seguro (en modo estrictamente privado) mediante:

uv run python src/prepare_hf_dataset.py

Este script compila las estructuras en un formato compatible con datasets.DatasetDict en la ruta *`data/hf_dataset/`*. Al finalizar, imprimirá las instrucciones de autenticación requeridas para sincronizar el repositorio con el identificador privado indexado en *`https://huggingface.co/datasets/LewisZel/eldeber-qa`*.

Para mayor detalle analítico, consultar a las hojas de ruta y métricas almacenadas exhaustivamente en la carpeta *`reports/`*.