from pypdf import PdfReader


def cargar_paginas(ruta_pdf):
    lector = PdfReader(ruta_pdf)
    paginas = []

    # start=1 hace que la primera página del PDF tenga el número 1.
    for numero_pagina, pagina in enumerate(lector.pages, start=1):
        texto = pagina.extract_text() or ""

        if texto.strip():
            paginas.append({
                "document_id": ruta_pdf.name,
                "page": numero_pagina,
                "text": texto,
            })

    return paginas