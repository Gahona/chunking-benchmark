def buscar_corte(texto, limite):
    # Preferimos cortar entre párrafos, después entre líneas y luego entre palabras.
    separadores = ["\n\n", "\n", " "]

    for separador in separadores:
        posicion = texto.rfind(separador, 0, limite)

        if posicion > 0:
            return posicion + len(separador)

    # Si no hay un separador adecuado, cortamos en el límite.
    return limite


def recursive(text, document_id, page, chunk_size=2000):
    if chunk_size <= 0:
        raise ValueError("El tamaño del fragmento debe ser mayor que cero.")

    fragmentos = []

    def dividir(resto, inicio):
        # Caso base: ya no queda texto con contenido.
        if not resto.strip():
            return

        corte = len(resto)
        if corte > chunk_size:
            corte = buscar_corte(resto, chunk_size)

        trozo = resto[:corte]
        fin = inicio + corte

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

        # Repetimos el proceso con el texto que queda después del corte.
        dividir(resto[corte:], fin)

    dividir(text, 0)
    return fragmentos