# Benchmark de estrategias de chunking

Comparación de 3 formas de dividir documentos PDF en fragmentos para un sistema RAG, midiendo **recall@k** y **faithfulness**.

## Estrategias

- **Fixed-size:** corta cada 2.000 caracteres.
- **Recursive:** intenta cortar entre párrafos, líneas o palabras.
- **Semántico:** corta cuando cambia el tema entre dos frases.

## Resultados

Prueba con 18 PDF con texto y 20 preguntas:

| Estrategia | recall@1 | recall@3 | recall@5 | faithfulness | Respuestas correctas* |
|---|---|---|---|---|---|
| Fixed-size | 0,75 | 0,925 | 0,975 | 0,861 | 16 de 20 |
| Recursive | 0,725 | 0,925 | 0,925 | 0,844 | 15 de 20 |
| Semántico | 0,725 | 0,975 | 0,975 | 0,788 | 12 de 20 |

\* Revisadas aparte, comparando cada respuesta con la correcta.

Las tres encuentran la información prácticamente igual de bien. Fixed-size es la opción más práctica en este caso: es la más sencilla y la que dio más respuestas correctas. Con 20 preguntas es un indicio, no una conclusión general.

El análisis completo y las limitaciones están en [Benchmark-chunking.md](Benchmark-chunking.md).

## Requisitos

- Python 3.12
- [Ollama](https://ollama.com) abierto, con estos modelos:

```powershell
ollama pull embeddinggemma
ollama pull llama3.2:3b
ollama pull llama3
```

## Cómo ejecutarlo

Desde la carpeta del repositorio, en Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cd chunking-benchmark
python benchmark.py
```

La primera ejecución puede tardar unas 3 horas sin tarjeta gráfica, porque tiene que calcular los embeddings. Las siguientes los reutilizan.

Los resultados se guardan en `chunking-benchmark/data/`:

- `resultados.json`: métricas de cada estrategia.
- `respuestas.json`: respuestas del modelo y decisiones del juez.

## Estructura

```text
chunking-benchmark/
├── benchmark.py        # Programa principal
├── documentos/         # PDF
├── data/               # Resultados
└── src/
    ├── chunking/       # Las 3 estrategias
    ├── evaluacion/     # Preguntas, recall y faithfulness
    ├── ingesta_pdf.py  # Lectura de los PDF
    ├── embedding.py    # Embeddings con Ollama
    ├── retrieval.py    # Búsqueda por similitud
    └── generacion.py   # Respuesta del modelo
```
