def recall_at_k(recuperados, documento, paginas, k):
    # De las páginas correctas, ¿qué parte aparece en los k primeros fragmentos?
    encontradas = set()

    for chunk in recuperados[:k]:
        if chunk["document_id"] == documento and chunk["page"] in paginas:
            encontradas.add(chunk["page"])

    return len(encontradas) / len(set(paginas))