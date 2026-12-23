def fixed_size(text, document_id, page, chunk_size=2000, overlap=0):
    # El solapamiento tiene que dejar espacio para avanzar.
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("El solapamiento debe ser menor que el tamaño del chunk.")

    fragmentos = []
    inicio = 0

    while inicio < len(text):
        fin = min(inicio + chunk_size, len(text))
        trozo = text[inicio:fin]

        if trozo.strip():
            fragmento = {
                "id": f"{document_id}:{page}:{inicio}",
                "document_id": document_id,
                "page": page,
                "start": inicio,
                "end": fin,
                "text": trozo,
            }
            fragmentos.append(fragmento)

        if fin == len(text):
            break

        # Retrocede un poco para repetir el final en el siguiente fragmento.
        inicio = fin - overlap
        
        

    return fragmentos