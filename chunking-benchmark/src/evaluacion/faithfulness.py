import re

from ollama import Client

MODELO_JUEZ = "llama3:latest"
cliente = Client(host="http://127.0.0.1:11434", timeout=600)

# El modelo no siempre usa la frase exacta que le pedimos.
FRASES_SIN_EVIDENCIA = [
    "no hay información suficiente",
    "no hay suficiente información",
    "not enough information",
    "insufficient information",
]


def dice_que_no_sabe(respuesta):
    texto = respuesta.lower()
    return any(frase in texto for frase in FRASES_SIN_EVIDENCIA)


def esta_respaldada(frase, contexto):
    mensaje = (
        f"Contexto:\n{contexto}\n\n"
        f"Afirmación: {frase}\n\n"
        "¿El contexto respalda toda la afirmación? "
        "Responde solo con una palabra: SI o NO."
    )

    respuesta = cliente.chat(
        model=MODELO_JUEZ,
        messages=[{"role": "user", "content": mensaje}],
        options={"temperature": 0, "num_ctx": 8192},
    )

    return respuesta.message.content.strip().upper().startswith(("SI", "SÍ"))


def faithfulness(respuesta, chunks):
    # Devuelve la nota y lo que ha decidido el juez en cada frase.
    # Si el modelo dice que no sabe, no hay afirmaciones que comprobar.
    if dice_que_no_sabe(respuesta):
        return None, []

    contexto = "\n\n".join(
        f"Documento: {chunk['document_id']} | Página: {chunk['page']}\n{chunk['text']}"
        for chunk in chunks
    )

    # Quitamos los trozos muy cortos, como "1." o "Pág."
    frases = [f.strip() for f in re.split(r"(?<=[.!?])\s+|\n+", respuesta)]
    frases = [f for f in frases if len(f) > 15]
    if not frases:
        return None, []

    decisiones = []
    respaldadas = 0
    for frase in frases:
        respaldada = esta_respaldada(frase, contexto)
        decisiones.append({"frase": frase, "respaldada": respaldada})
        if respaldada:
            respaldadas += 1

    return respaldadas / len(frases), decisiones
