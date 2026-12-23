from ollama import Client

MODELO_EMBEDDING = "embeddinggemma:latest"
cliente = Client(host="http://127.0.0.1:11434", timeout=120)


def embed_documents(textos, batch_size=16):
    if batch_size <= 0:
        raise ValueError("El tamaño del lote debe ser mayor que cero.")

    vectores = []

    # Enviamos los fragmentos en grupos de 16 por defecto.
    for inicio in range(0, len(textos), batch_size):
        lote = textos[inicio:inicio + batch_size]
        entradas = []

        for texto in lote:
            entradas.append(f"title: none | text: {texto}")

        respuesta = cliente.embed(
            model=MODELO_EMBEDDING,
            input=entradas,
            truncate=False,
        )

        vectores.extend(respuesta.embeddings)

    return vectores


def embed_query(pregunta):
    pregunta = pregunta.strip()
    if not pregunta:
        raise ValueError("La pregunta está vacía.")

    respuesta = cliente.embed(
        model=MODELO_EMBEDDING,
        input=f"task: search result | query: {pregunta}",
        truncate=False,
    )

    # Enviamos una pregunta y Ollama devuelve una lista con un único vector.
    return respuesta.embeddings[0]