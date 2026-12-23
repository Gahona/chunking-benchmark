import json
from pathlib import Path

from src.chunking.fixed_size import fixed_size
from src.chunking.recursive import recursive
from src.chunking.semantico import semantico
from src.embedding import embed_documents
from src.evaluacion.faithfulness import faithfulness
from src.evaluacion.preguntas import PREGUNTAS
from src.evaluacion.recall import recall_at_k
from src.generacion import generate_answer
from src.ingesta_pdf import cargar_paginas
from src.retrieval import retrieve

RUTA_BASE = Path(__file__).resolve().parent
RUTA_DOCUMENTOS = RUTA_BASE / "documentos"
RUTA_DATA = RUTA_BASE / "data"

ESTRATEGIAS = {
    "fixed_size": fixed_size,
    "recursive": recursive,
    "semantico": semantico,
}


def media(valores):
    # Los None son respuestas sin evidencia: no cuentan en la media.
    validos = [valor for valor in valores if valor is not None]
    if not validos:
        return None
    return round(sum(validos) / len(validos), 3)


def guardar(nombre_archivo, datos):
    texto = json.dumps(datos, indent=2, ensure_ascii=False)
    (RUTA_DATA / nombre_archivo).write_text(texto, encoding="utf-8")


def guardar_embeddings(ruta, datos):
    # Los fragmentos van desplegados y cada vector en su propia línea.
    chunks = json.dumps(datos["chunks"], indent=2, ensure_ascii=False)
    vectores = ",\n".join(json.dumps(vector) for vector in datos["vectores"])
    texto = f'{{\n"chunks": {chunks},\n"vectores": [\n{vectores}\n]\n}}'
    ruta.write_text(texto, encoding="utf-8", errors="replace")


def preparar(nombre, trocear, paginas):
    carpeta = RUTA_DATA / nombre
    carpeta.mkdir(parents=True, exist_ok=True)

    chunks = []
    vectores = []
    documentos = sorted({pagina["document_id"] for pagina in paginas})

    for documento in documentos:
        ruta = carpeta / f"{documento}.json"

        if ruta.exists():
            # Este PDF ya está calculado: lo leemos del disco.
            datos = json.loads(ruta.read_text(encoding="utf-8"))
        else:
            print(f"{nombre}: calculando {documento}...")
            nuevos = []
            for pagina in paginas:
                if pagina["document_id"] == documento:
                    nuevos.extend(trocear(pagina["text"], documento, pagina["page"]))

            vectores_nuevos = embed_documents([c["text"] for c in nuevos])
            datos = {"chunks": nuevos, "vectores": [list(v) for v in vectores_nuevos]}
            guardar_embeddings(ruta, datos)

        chunks.extend(datos["chunks"])
        vectores.extend(datos["vectores"])

    return chunks, vectores


def evaluar(chunks, vectores):
    recall_1, recall_3, recall_5, fieles = [], [], [], []
    respuestas = []

    for caso in PREGUNTAS:
        recuperados = retrieve(caso["pregunta"], chunks, vectores, k=5)

        recall_1.append(recall_at_k(recuperados, caso["documento"], caso["paginas"], 1))
        recall_3.append(recall_at_k(recuperados, caso["documento"], caso["paginas"], 3))
        recall_5.append(recall_at_k(recuperados, caso["documento"], caso["paginas"], 5))

        # El modelo responde con los 3 mejores fragmentos.
        contexto = recuperados[:3]
        respuesta = generate_answer(caso["pregunta"], contexto)
        nota, decisiones = faithfulness(respuesta, contexto)
        fieles.append(nota)

        # Guardamos el detalle para poder revisarlo a mano.
        respuestas.append({
            "pregunta": caso["pregunta"],
            "respuesta_correcta": caso["respuesta"],
            "respuesta_modelo": respuesta,
            "paginas_correctas": caso["paginas"],
            "recuperados": [f"{c['document_id']} p.{c['page']}" for c in recuperados],
            "faithfulness": nota,
            "juez": decisiones,
        })

    resumen = {
        "fragmentos": len(chunks),
        "recall@1": media(recall_1),
        "recall@3": media(recall_3),
        "recall@5": media(recall_5),
        "faithfulness": media(fieles),
        "sin_respuesta": fieles.count(None),
    }
    return resumen, respuestas


def main():
    paginas = []
    for ruta_pdf in sorted(RUTA_DOCUMENTOS.glob("*.pdf")):
        paginas_pdf = cargar_paginas(ruta_pdf)
        print(f"{ruta_pdf.name}: {len(paginas_pdf)} páginas con texto")
        paginas.extend(paginas_pdf)

    resultados = {}
    respuestas = {}
    for nombre, trocear in ESTRATEGIAS.items():
        chunks, vectores = preparar(nombre, trocear, paginas)
        resultados[nombre], respuestas[nombre] = evaluar(chunks, vectores)
        print(nombre, resultados[nombre])

        # Guardamos al acabar cada estrategia, por si se para a la mitad.
        guardar("resultados.json", resultados)
        guardar("respuestas.json", respuestas)


if __name__ == "__main__":
    main()