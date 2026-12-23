from math import sqrt

from .embedding import embed_query


def cosine_similarity(vector_a, vector_b):
    if len(vector_a) != len(vector_b):
        raise ValueError("Los vectores tienen dimensiones distintas.")

    producto = 0
    suma_a = 0
    suma_b = 0

    for a, b in zip(vector_a, vector_b):
        producto += a * b
        suma_a += a * a
        suma_b += b * b

    if suma_a == 0 or suma_b == 0:
        return 0.0

    return producto / (sqrt(suma_a) * sqrt(suma_b))


def retrieve(pregunta, chunks, vectores, k=3):
    if len(chunks) != len(vectores):
        raise ValueError("Cada fragmento debe tener su propio vector.")
    if k <= 0:
        raise ValueError("k debe ser mayor que cero.")
    if not chunks:
        return []

    vector_pregunta = embed_query(pregunta)
    resultados = []

    for chunk, vector in zip(chunks, vectores):
        similitud = cosine_similarity(vector_pregunta, vector)
        resultados.append((similitud, chunk))

    # Ordena cada pareja por su puntuación, de mayor a menor.
    resultados.sort(key=lambda resultado: resultado[0], reverse=True)

    mejores = []
    for similitud, chunk in resultados[:k]:
        mejores.append(chunk)

    return mejores