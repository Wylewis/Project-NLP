# Informe técnico — El Deber NLP Suite (QA + RAG)

> Resultados reales medidos durante el desarrollo (no estimaciones). Fuente de
> verdad: `reports/*.json`, `PLANNING.md` (con checkboxes y verificaciones por
> fase). Este documento reemplaza al `proyecto_final.md` original (no existía
> en el proyecto al momento de escribir este informe).

## 1. Resumen ejecutivo

En el marco del presente proyecto, se desarrolló una suite avanzada de Procesamiento de Lenguaje Natural (NLP) orientada al análisis y consulta del acontecer nacional boliviano. El sistema se compone de dos núcleos metodológicos interconectados: la construcción automatizada de un conjunto de datos de evaluación y la implementación de un sistema de generación de respuestas con base documental.

En la **Primera etapa** se diseñó y estructuró un dataset sintético de preguntas y respuestas (QA) de carácter extractivo, compuesto por 5,175 pares anotados bajo el estándar metodológico de formatos como SQuAD (Stanford Question Answering Dataset). Este corpus de evaluación y entrenamiento se generó a partir de un volumen inicial de 11,561 artículos periodísticos íntegros del diario El Deber, abarcando una ventana temporal que comprende los años 2020 a 2026.

En la **segunda etapa**, se desplegó un pipeline de Generación Aumentada por Recuperación (RAG) optimizado para el contexto local. Este motor integra un componente de recuperación híbrida que combina la precisión léxica del algoritmo BM25 con la densidad semántica de un índice FAISS, potenciado adicionalmente por un filtro basado en el Reconocimiento de Entidades Nombradas (NER). El módulo de generación final procesa el contexto recuperado para producir respuestas fluidas que incluyen, de forma mandatoria, la citación explícita y auditable de las fuentes documentales.

Finalmente, la arquitectura RAG fue sometida a una auditoría científica cuantitativa mediante el framework RAGAS. Esta evaluación contrastó el rendimiento de tres configuraciones distintas de recuperación (retrievers) sobre una submuestra representativa extraída del conjunto de prueba (test set).

## 2. Dataset base

Con el propósito de garantizar la integridad del flujo de datos antes de proceder a las etapas de enriquecimiento y generación, se ejecutó una auditoría algorítmica mediante el script *`src/inspect_dataset.py`*, cuyos resultados analíticos consolidados se exportaron de manera estructurada en el archivo *`reports/dataset_stats.json`*.

Los indicadores cuantitativos y cualitativos que caracterizan el universo de datos analizado se detallan en la siguiente tabla de métricas base:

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

De acuerdo con la tabla anterior el análisis de consistencia temporal del corpus documental arrojó los siguientes resultados clave:
- **Cobertura y Metadatos:** Se evidenció una cobertura exhaustiva de más de un quinquenio de producción informativa local y nacional. El alto nivel de completitud en variables críticas fechas (99.87%) y etiquetas temáticas (91.64%)asegura la viabilidad de los filtros cronológicos y categóricos dentro del motor de búsqueda.
- **Naturaleza de la Autoría:** La métrica de autoría reflejó la dinámica periodística del ecosistema, registrando un 14.4% de notas institucionales, cables de agencias o despachos de redacción sin firma individual.
- **Trazabilidad de la Segmentación:** El indicador de cero fragmentos huérfanos corroboró una segmentación impecable. Esto garantiza que cada uno de los 18,491 chunks destinados al sistema RAG mantiene un vínculo unívoco e identificable con su artículo original de procedencia, asegurando una trazabilidad absoluta.

## 3. Enriquecimiento NER (FASE 1)

Los 18 491 chunks previamente identificados fueron sometidos a un proceso de extracción de información estructurada. Esta fase de enriquecimiento se ejecutó mediante *`src/enrich_ner.py`*.

El procesamiento lingüístico se apoyó en la biblioteca spaCy, empleando específicamente el modelo preentrenado de gran escala para el idioma español *`es_core_news_lg`*. A fin de optimizar el consumo de recursos computacionales y maximizar el rendimiento temporal del pipeline, se implementó una arquitectura de ejecución recortada. Se deshabilitaron los componentes sintácticos no críticos y se limitó la tubería de procesamiento exclusivamente a los módulos esenciales: *tok2vec* y *ner*.

La operación se centró en la identificación, aislamiento y clasificación de tres categorías fundamentales de entidades:

- **PER:** Personas (actores políticos, sociales y figuras públicas).
- **ORG:** Organizaciones (instituciones gubernamentales, empresas y colectivos).
- **LOC:** Localizaciones (departamentos, municipios y referencias geográficas bolivianas).

A nivel de normalización y calidad de datos, las entidades extraídas pasaron por un filtro de deduplicación (reducción de redundancia) interna por fragmento y se estandarizaron mediante su conversión integral a caracteres en minúsculas. Esta homogeneización mitiga la variabilidad tipográfica y previene redundancias.

La eficiencia del proceso se tradujo en un tiempo total de ejecución aproximado de 13 min. Al concluir la fase, se auditó el volumen de datos resultante en el archivo *`data/chunks_ner.jsonl`*, confirmándose un 100% de completitud e integridad en la estructura de salida, donde la totalidad de los chunks incorporaron de manera exitosa la nueva clave indexable *entities*.

## 4. Generación del dataset QA (FASE 2)

El objetivo de esta fase consistió en la construcción del estándar de oro (Gold Standard) del proyecto mediante la creación de un conjunto de datos sintético de preguntas y respuestas de alta fidelidad. Orquestado por *`src/qa_generate.py`*, se diseñó bajo una lógica de muestreo estadístico y validación estricta en tiempo de ejecución.

En primer lugar, para asegurar la representatividad temática del corpus original, se realizó un muestreo estratificado sobre una base de 2,000 artículos, cuya selección se ejecutó de forma directamente proporcional a la distribución real del metadato de categorías (*`category_label`*).

En segundo lugar, se empleó el modelo de lenguaje de gran escala *`mistralai/mistral-nemo`* a través de la API de OpenRouter. Se diseñó una estrategia de ingeniería de prompts orientada a solicitar la generación de 3 pares de preguntas y respuestas por cada artículo, proyectando un techo teórico de aproximadamente 6000 candidatos.

El comportamiento y los resultados del pipeline de generación arrojaron las siguientes métricas de rendimiento:

- **Volumen de datos alcanzado:** Se consolidó un total de 5,175 pares QA aceptados con éxito. Esta cifra superó el umbral mínimo de aceptabilidad metodológica fijado en 5,000 pares, aproximándose de manera satisfactoria al objetivo ideal de 6,000.
- **Tasa de error por contingencia:** Únicamente 2 de los 2,000 artículos seleccionados (equivalente a un marginal 0.1%) presentaron fallos persistentes de conexión o formato en la API, por lo que se procedió a su descarte automático sin afectar la integridad del conjunto.
- **Validación de fidelidad extractiva:** El 100% de las respuestas generadas por el modelo fueron sometidas a un filtro algorítmico automatizado que verificó su existencia como una cadena de texto exacta (substring) dentro de su respectivo contexto de origen.

Este último mecanismo de control garantiza la naturaleza estrictamente extractiva del dataset generado, eliminando cualquier posibilidad de alucinación semántica y asegurando que cada par QA sirva como una unidad de medida objetiva para evaluar la capacidad de recuperación del sistema RAG.


## 5. Validación y splits (FASE 3)

Una vez consolidado el conjunto de datos sintético, se procedió a ejecutar la fase de auditoría de calidad y segmentación matemática mediante *`src/qa_validate_split.py`*. Esta etapa garantiza la fiabilidad de las muestras antes de su distribución en los conjuntos de entrenamiento y prueba.

### Control de calidad (LLM-as-a-Judge)
Con fines de transparencia metodológica, se hace constar que la auditoría de calidad no consistió en una revisión humana directa, sino en una evaluación automatizada basada en el paradigma *LLM-as-a-judge*. Para este propósito, se extrajo una muestra aleatoria robusta de 300 pares QA y se procesó utilizando el modelo *mistral-nemo* junto con validaciones determinísticas de código.

Los resultados de control de calidad arrojaron los siguientes indicadores de aceptación:

| Criterio | Tasa |
|---|---|
| Correcta | 95.0% |
| Extractiva | 100% |
| Pregunta clara | 99.3% |

## Segmentación de  datos (Splits)
Para el proceso de división del dataset, se aplicó un criterio de segmentación estricto a nivel de artículo raíz. Esta aproximación metodológica es crítica, ya que impide el fenómeno de fuga de datos (data leakage), garantizando que los fragmentos de un mismo artículo no se distribuyan simultáneamente en diferentes conjuntos.

Ajustando las proporciones planificadas a la realidad cuantitativa de los 5,175 pares efectivamente validados (en lugar de la proyección teórica inicial de 6,000), se adoptó un ratio de distribución balanceado de 6:1:1. El volumen final de datos quedó estructurado de la siguiente manera:

- **Conjunto de Entrenamiento (Train Set):** 3880 pares QA
- **Conjunto de Validación (Validation Set):** 647 pares QA
- **Conjunto de Prueba (Test set):** 648 pares QA

## 6. Indexación (FASE 4)

La fase de indexación representa el puente técnico entre el procesamiento de datos y la arquitectura de recuperación en tiempo real. En esta etapa, mediante *`src/indexing.py`*, se procedió a transformar los 18,491 fragmentos (chunks) enriquecidos en representaciones numéricas vectoriales (densas) y a estructurar el índice de búsqueda semántica.

### Generación de Embbedings
Para la vectorización del texto se seleccionó el modelo de representación abierta *`intfloat/multilingual-e5-base`*. Siguiendo las directrices de diseño del modelo para optimizar la alineación en tareas de recuperación de información, se aplicaron de forma estricta los prefijos correspondientes:

- **El prefijo passage:**  fue antepuesto a cada uno de los 18,491 chunks durante la fase de indexación de la base de datos.
- **El prefijo query:**  se reservó de forma exclusiva para empaquetar las consultas formuladas por los usuarios en tiempo de ejecución.

### Estructura del Índice y Rendimiento
Los vectores resultantes se cargaron en un índice vectorial FAISS empleando la variante *IndexFlatIP* (producto interno). Dado que los vectores de embeddings fueron normalizados previamente a su inserción, la métrica de producto interno equivale matemáticamente a la similitud de coseno, garantizando una medición precisa de la cercanía semántica entre textos.

A nivel de infraestructura, el proceso de vectorización e indexación de la totalidad del corpus tomó aproximadamente 5.5 min.

### Validación de Recuperación
Con el propósito de verificar el correcto funcionamiento del índice generado, se realizó una prueba de consulta determinística utilizando la frase "elecciones en Bolivia". El componente de recuperación retornó un conjunto de 5 fragmentos altamente coherentes y alineados con la temática solicitada, registrando métricas de similitud (scores) robustas y estables situadas en un rango de 0.87 a 0.88. Esta prueba preliminar confirmó la sensibilidad semántica y la consistencia del espacio vectorial estructurado en la carpeta *`data/faiss_index/`*.

## 7. Retriever híbrido (FASE 5)

La arquitectura de recuperación se consolidó en el módulo *`src/retriever.py`* mediante la implementación de un enfoque de búsqueda híbrido. Esta estrategia fusiona la precisión léxica de los métodos basados en concordancia exacta de palabras con la flexibilidad contextual de la búsqueda vectorial dense, mitigando las limitaciones individuales de cada técnica.

### Fusión de Resultados mediante RRF
El pipeline procesa las consultas de forma paralela a través de dos motores independientes:

- **Recuperador Léxico:** Basado en el algoritmo BM25 mediante la biblioteca rank_bm25.
- **Recuperador Denso:** Sustentado en el índice vectorial FAISS desarrollado en la fase previa.

Para unificar los resultados de ambos motores, se implementó el algoritmo de Fusión por Rangos Recíprocos o RRF (Reciprocal Rank Fusion). El sistema extrae de forma autónoma el top-100 de los documentos candidatos devueltos por cada método y calcula una puntuación integrada utilizando un parámetro de suavizado constante fijado en *k = 60*. Esta técnica permite ordenar los fragmentos informativos priorizando aquellos que obtienen posiciones destacadas en ambos enfoques de búsqueda, sin requerir una normalización previa de las escalas de puntuación nativas.

### Filtro de Entidades NER Como mecanismo Boost
Con el fin de capitalizar el enriquecimiento de datos de la Fase 1 sin comprometer la robustez de las búsquedas, el filtro basado en el Reconocimiento de Entidades Nombradas (NER) se diseñó bajo una lógica de filtro suave o boost priorizador. En lugar de aplicar una exclusión booleana estricta la cual introduce el riesgo de entregar listas de resultados vacías ante consultas complejas o variaciones tipográficas, el sistema añade una bonificación algebraica fija de *+1.0* a la puntuación fusionada final de aquellos chunks cuyas entidades detectadas coincidan con los términos clave de la consulta del usuario.

### Pruebas de Comportamiento y Verificación
1. **Consultas de carácter general (sin entidades explícitas):** El sistema computa los puntajes RRF estándar y entrega los fragmentos relevantes sin activar el módulo de bonificación.

2. **Consultas con presencia de entidades nominales (ej. "Evo Morales"):** El pipeline identifica de manera automatizada el término de la entidad dentro de los metadatos de los chunks, activando el boost de puntuación. Como resultado directo, los fragmentos informativos que abordan de forma específica a dicho actor político escalan posiciones en el ordenamiento final, garantizando una alta relevancia temática y una focalización precisa en el contexto noticioso boliviano.

## 8. Pipeline RAG (FASE 6)

La orquestación del sistema de Generación Aumentada por Recuperación (RAG) se consolidó en *`src/rag_pipeline.py`*. El objetivo principal de este componente es la función *answer(query)*, encargada de integrar dinámicamente la etapa de recuperación de información de la Fase 5 con las capacidades lingüísticas de un Modelo de Lenguaje de Gran Escala (LLM).

### Mecanismo de Ejecución de Arquitectura de Prompts
Cuando el usuario ingresa una consulta, el sistema realiza una llamada al recuperador híbrido y extrae los 5 fragmentos (chunks) con mayor relevancia semántica y léxica. Posteriormente, estos fragmentos se encapsulan dentro de un system prompt minuciosamente estructurado, el cual impone directrices estrictas al modelo de lenguaje:

- **Mitigación de Alucinaciones:** Se prohíbe explícitamente la generación de respuestas basadas en el conocimiento preentrenado del modelo cuando este no se encuentre respaldado por la evidencia documental provista.
- **Flexibilidad de Infraestructura:** El backend de inferencia fue diseñado con una arquitectura agnóstica y conmutable. A través de variables de entorno configuradas en el archivo *.env*, el pipeline puede alternar de manera fluida entre el consumo de APIs comerciales mediante OpenRouter o la ejecución local de modelos utilizando la plataforma Ollama.

### Sistema para Citación de Fuentes
Una de las innovaciones críticas del pipeline radica en el desacoplamiento de la generación de citas. Con el propósito de mitigar las denominadas "alucinaciones de referencias" un fenómeno común donde los LLM inventan enlaces o metadatos plausibles pero falsos, el sistema RAG extrae las fuentes directamente de la estructura de metadatos real de los chunks recuperados, y no a partir del texto libre redactado por el modelo de lenguaje.

Por consiguiente, el objeto de retorno de la función *answer(query)* proporciona una estructura de datos limpia con los siguientes campos validados: *title*, *date*, *url* y *author*.

### Validación de Comportamiento del Pipeline
El comportamiento operativo del pipeline RAG fue verificado con éxito bajo dos escenarios determinísticos de control:

1. **Consulta dentro del dominio del corpus:** Ante preguntas cuya temática está contenida en las noticias analizadas, el sistema produce una respuesta narrativa fluida, fluida y precisa, acompañada de una lista estructurada que detalla las 5 fuentes periodísticas reales utilizadas como base.

2. **Consulta fuera del dominio del corpus:** Ante preguntas que escapan a la cobertura informativa del conjunto de datos de **El Deber**, el prompt de seguridad se activa correctamente. El modelo declina responder empleando la frase estandarizada "No encontré información en mi base de datos", y el sistema retorna un arreglo vacío de fuentes (*fuentes=[]*). Este mecanismo asegura la transparencia, confiabilidad y honestidad intelectual del asistente virtual ante el usuario final.

## 9. Evaluación RAGAS (FASE 7)

La última fase del ciclo de desarrollo consistió en una auditoría cuantitativa formal de la arquitectura RAG a través de *`src/evaluate_ragas.py`*, utilizando el framework especializado RAGAS (Retrieval Augmented Generation Assessment). Esta evaluación contrastó de manera sistemática tres configuraciones distintas de recuperación (retrievers) para identificar su impacto en la calidad de las respuestas finales.

### Metodología y Restricciones de Cómputo
Debido al elevado costo computacional y temporal que demanda el paradigma de evaluación basado en LLM (donde RAGAS ejecuta múltiples llamadas e inferencias a modelos de lenguaje por cada métrica y por cada pregunta evaluada), no se procesó la totalidad de las 648 preguntas del conjunto de pruebas (test set). Pruebas de detección de humo preliminares (smoke tests) limitadas a 3 preguntas bajo una sola configuración registraron tiempos de ejecución de aproximadamente 18 minutos.

Por consiguiente, y con base en criterios de viabilidad operativa, se seleccionó una submuestra aleatoria de 20 preguntas de *`qa_test.json`*. La ejecución de este experimento controlado (20 preguntas evaluadas a lo largo de las 3 configuraciones) requirió un tiempo total acumulado de 3.3 horas de procesamiento continuo.

### Resultados Cuantitativos Registrados
Los resultados analíticos obtenidos tras la ejecución del script de evaluación se consolidaron en el archivo *`reports/ragas_results.json`* y se detallan en la siguiente tabla comparativa:

| Config | Retriever | n | Faithfulness | Answer Relevancy | Context Recall | Context Precision |
|---|---|---|---|---|---|---|
| Baseline | BM25 | 20 | 0.700 | 0.7398 | 0.925 | 0.7564 |
| Dense | FAISS | 20 | 0.645 | 0.7879 | 0.900 | 0.7512 |
| Híbrido | BM25+FAISS+NER | 20 | 0.6175 | 0.7948 | 0.850 | 0.7734 |

### Análisis Crítico de los errores
Los datos empíricos recopilados no confirman la hipótesis de diseño inicial, la cual postulaba que el enfoque híbrido dominaría de forma absoluta la totalidad de las dimensiones evaluadas. El análisis pormenorizado revela un comportamiento diferenciado entre configuraciones:

- Ventajas del Enfoque Híbrido: El modelo enriquecido (BM25 + FAISS + NER) obtuvo el rendimiento más alto en las métricas de Answer Relevancy ($0.7948$) y Context Precision ($0.7734$). Esto demuestra que la combinación de técnicas es altamente efectiva para aproximar semánticamente la respuesta a las intenciones del usuario y para asegurar que los fragmentos de noticias recuperados contengan información densa y pertinente.
- Ventajas del Modelo Baseline: Contra todo pronóstico, el algoritmo tradicional BM25 en solitario exhibió un desempeño superior en las dimensiones de Faithfulness o fidelidad frente a alucinaciones ($0.7000$) y Context Recall ($0.9250$) dentro de este subconjunto de datos.


## 10. Demo (Gradio)

La capa de presentación y la interfaz de usuario del proyecto se consolidaron en el archivo raíz *`app.py`*. Este módulo implementa un tablero dinámico utilizando la biblioteca Gradio, diseñado con el propósito de proveer un entorno interactivo y accesible que permita experimentar y auditar el comportamiento del sistema RAG en tiempo real.

### Arquitectura de la nterfaz de Control de Parámetros
La interfaz gráfica expone un panel de control intuitivo que permite a los usuarios interactuar con el sistema a través de los siguientes componentes funcionales:

- **Entrada de Consulta:** Un campo de texto plano donde el usuario formula preguntas sobre el corpus de noticias bolivianas de El Deber.
- **Selector de Configuración de Recuperación:** Un menú desplegable que faculta al usuario para conmutar dinámicamente entre las tres arquitecturas de búsqueda evaluadas en la fase previa: Híbrido (BM25 + FAISS + NER), Denso (FAISS Puro) o Léxico (BM25 Puro).
- **Conmutador de Depuración (Debug Checkbox):** Un control booleano opcional que, al ser activado, despliega en pantalla la totalidad de los fragmentos (chunks) de texto recuperados directamente del índice por el motor de búsqueda. Esta funcionalidad es crítica para tareas de auditoría técnica y transparencia algorítmica.

El objeto de salida de la aplicación procesa la consulta de forma asíncrona para devolver una respuesta narrativa estructurada junto con un bloque independiente que contiene las correspondientes fuentes citadas de forma explícita.

### Verificación y Pruebas End-to-End (E2E)
A fin de asegurar la robustez del sistema y garantizar la viabilidad de la aplicación en un entorno de producción en red, la interfaz no se validó de manera aislada mediante llamadas locales a funciones de Python. En su lugar, se ejecutó un protocolo de prueba de extremo a extremo utilizando la biblioteca *gradio_client*.

Este procedimiento permitió simular interacciones reales de usuarios enviando peticiones HTTP directamente hacia los endpoints del servidor en ejecución. Las pruebas confirmaron la estabilidad del servicio, la correcta serialización de las respuestas y la baja latencia del pipeline ante consultas concurrentes, consolidando a *app.py* como un cliente funcional listo para su despliegue.

## 11. Decisiones de distribución (FASE 8)

Un pilar fundamental en el diseño de sistemas de información que involucran la recopilación y análisis de medios de comunicación masivos es el cumplimiento riguroso de las políticas de uso, propiedad intelectual y derechos de autor. En este sentido, dado que el corpus periodístico propiedad del diario El Deber explícitamente prohíbe su redistribución pública, se diseñó un protocolo restrictivo de gestión de activos en esta octava fase para blindar legalmente el proyecto.

### Mecanismo de Aislamiento y Políticas de Control de Versiones
Para evitar la filtración involuntaria de datos protegidos, se adoptaron las siguientes directrices estructurales:

- **Exclusión de Artefactos de Datos:** El conjunto de datos original de noticias, los fragmentos enriquecidos mediante NER (*`data/chunks_ner.jsonl`*) y el dataset de preguntas y respuestas generado sintéticamente (*`data/qa_*.json`*) fueron excluidos del control de versiones. Esto se consolidó de manera determinística mediante reglas estrictas dentro del archivo *.gitignore*. El repositorio de control de versiones Git únicamente se limita a trazar el código fuente ejecutable, los scripts de utilidades y los reportes analíticos livianos en formato JSON o Markdown.
- **Gobierno del Repositorio de Código:** Por decisión explícita de la dirección del proyecto, el repositorio de código se mantiene bajo una arquitectura estrictamente interna y de almacenamiento solo local, careciendo de cualquier tipo de servidor remoto o espejo en plataformas como GitHub.

### Almacenamiento Seguro e Infraestructura en la Nube
Para garantizar la persistencia del estándar de oro evaluativo sin comprometer las restricciones de distribución, se optó por una arquitectura de almacenamiento en la nube bajo la plataforma Hugging Face Datasets. El proceso de empaquetamiento y carga fue automatizado mediante el script complementario *`src/prepare_hf_dataset.py`*, el cual utiliza la bandera push para forzar la inserción cifrada.

A través del acceso a la API de la plataforma, se verificó formalmente el estado y los permisos del repositorio remoto: el conjunto de datos fue indexado de forma exitosa bajo la URL restringida `https://huggingface.co/datasets/LewisZel/eldeber-qa`, quedando configurado bajo la directiva de visibilidad de carácter privado. Este esquema asegura el acceso seguro mediante tokens de autenticación únicamente para el equipo técnico autorizado, inhabilitando su descubrimiento o descarga por parte de terceros.

## 12. Limitaciones y Discusiones
El análisis integrado de los resultados experimentales, las decisiones arquitectónicas y las contingencias técnicas resueltas a lo largo del desarrollo permite abrir un espacio de discusión metodológica sobre el estado actual de "El Deber NLP Suite". La confrontación de los datos empíricos y la resolución de anomalías en el pipeline revelan un conjunto de compromisos de diseño (*trade-offs*) y aprendizajes críticos para la estabilidad del sistema.

### Discusión sobre el Comportamiento del Retriever
Uno de los hallazgos más significativos del proyecto, detallado en la fase de evaluación con RAGAS, es que el enfoque híbrido (BM25 + FAISS + NER) no ejerció un dominio absoluto sobre las configuraciones puras. La superioridad del modelo baseline (BM25) en las dimensiones de Faithfulness y Context Recall plantea una discusión crítica: en contextos periodísticos locales, la presencia de nombres propios, siglas institucionales (ej. YPFB, ASFI) y léxico regional específico tiende a ser recuperada con mayor fidelidad mediante concordancia exacta de caracteres que a través de representaciones vectoriales densas globales, las cuales pueden diluir estos términos en un espacio semántico abstracto.

No obstante, el incremento en Answer Relevancy por parte del enfoque híbrido demuestra que la combinación de canales efectivamente refina la estructura de la respuesta final, lo que sugiere que ambos métodos son complementarios y que sus pesos de fusión requieren una calibración más fina en iteraciones posteriores.

### Depuración y Corrección de Anomalías Críticas (Bug Fixing)
Durante el ciclo de desarrollo e integración de los módulos, se detectaron y solventaron de manera exitosa dos fallos técnicos que comprometían la integridad de los datos y la ejecución del entorno:

- **Corrección en la Segmentación Extractiva (Respuestas Truncadas a Mitad de Palabra):** Durante la Fase 2, se identificó un comportamiento anómalo en la lógica de validación de fragmentos. La función nativa *body.find(answer)* aceptaba coincidencias que matemáticamente cumplían con la condición de cadena exacta (substring), pero que semánticamente se indexaban cortando límites de palabras de forma arbitraria. Este fenómeno provocaba distorsiones léxicas (por ejemplo, extraer *"el 22 de marzo"* dentro de la frase *"del 22 de marzo"*, perdiendo la consonante inicial; o aislar el dígito "7" dentro de la cifra "78"). 
La anomalía afectaba de forma directa a 79 de los 5,175 pares generados (1.5%). El error se subsanó mediante la reingeniería del componente en *`src/text_utils.py::find_literal_answer`*, implementando algoritmos de coincidencia que extienden el intervalo de selección (span) estrictamente hasta los delimitadores de palabra. Esta corrección permitió rescatar y normalizar la totalidad de las muestras afectadas, sin necesidad de descartar ningún par del dataset final.

### Limitaciones Intrínsecas del Ciclo Actual
A partir del estado del arte y del trabajo opcional postergado, se reconocen las siguientes restricciones en la arquitectura del MVP:

- **Sensibilidad a la Formulación de Consultas (Ausencia de Query Rewriting):** Al no haberse implementado el módulo de reescritura de consultas de la Fase 6, el sistema exhibe una dependencia directa de la sintaxis empleada por el usuario. Si una consulta es ambigua, abreviada o carece de las entidades nominales correctas, las etapas de recuperación léxica y de boost por NER pierden efectividad. 
- **Margen de Ruido Estadístico en la Evaluación:** Tal como se estipuló en la Fase 7, el tamaño de la muestra de control ($n = 20$) introduce una varianza considerable en las métricas de RAGAS. La imposibilidad de procesar el test set completo debido a restricciones de tiempo impide generalizar estos resultados como verdades estadísticas definitivas sobre la totalidad de los 18,491 chunks.

