import re

from ..embedding import embed_documents
from ..retrieval import cosine_similarity


def separar_frases(text, chunk_size):
    # Guardamos la posición donde empieza y acaba cada frase.
    cortes = [0]
    for final in re.finditer(r"[.!?]\s+", text):
        cortes.append(final.end())
    cortes.append(len(text))

    frases = []
    for inicio, fin in zip(cortes, cortes[1:]):
        # Si una frase es más larga que chunk_size, la partimos.
        while inicio < fin:
            corte = min(inicio + chunk_size, fin)
            if text[inicio:corte].strip():
                frases.append((inicio, corte))
            inicio = corte

    return frases


def semantico(text, document_id, page, chunk_size=2000, min_size=500, umbral=0.3):
    frases = separar_frases(text, chunk_size)
    if not frases:
        return []

    vectores = embed_documents([text[inicio:fin] for inicio, fin in frases])

    # Cada grupo es una pareja [inicio, fin] que irá creciendo.
    grupos = [list(frases[0])]

    for i in range(1, len(frases)):
        inicio, fin = frases[i]
        grupo = grupos[-1]
        similitud = cosine_similarity(vectores[i - 1], vectores[i])

        no_cabe = fin - grupo[0] > chunk_size
        cambia_tema = similitud < umbral and grupo[1] - grupo[0] >= min_size

        if no_cabe or cambia_tema:
            grupos.append([inicio, fin])
        else:
            grupo[1] = fin

    fragmentos = []
    for inicio, fin in grupos:
        fragmentos.append({
            "id": f"{document_id}:{page}:{inicio}",
            "document_id": document_id,
            "page": page,
            "start": inicio,
            "end": fin,
            "text": text[inicio:fin],
        })

    return fragmentos