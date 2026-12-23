# Benchmark de chunking: Fixed-size, Recursive y Semántico

En el benchmark, las tres funciones reciben el texto de una página, el identificador del PDF y el número de página. Las páginas las lee `cargar_paginas()`, en `src/ingesta_pdf.py`, que descarta las que no tienen texto. Las tres devuelven una lista de fragmentos que el resto del programa puede usar para generar embeddings, buscar información y citar la fuente.

| Clave del fragmento | Qué guarda |
|---|---|
| `id` | Identificador construido con documento, página y posición inicial |
| `document_id` y `page` | Documento y página de origen |
| `start` y `end` | Posiciones dentro del texto original de esa página, con `end` excluido |
| `text` | Texto del fragmento, equivalente a `text[start:end]` en la página original |

## Fixed-size

Archivo del proyecto: `src/chunking/fixed_size.py`.

```python
def fixed_size(text, document_id, page, chunk_size=2000, overlap=0):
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

        # Repite el final de este trozo al empezar el siguiente.
        inicio = fin - overlap

    return fragmentos
```

1. Empieza en la posición `0` y toma hasta 2.000 caracteres.
2. Guarda el fragmento si contiene algo más que espacios o saltos de línea.
3. Si queda texto, calcula dónde empieza el próximo fragmento con `inicio = fin - overlap`.

En una página de 2.500 caracteres, el primer trozo es `text[0:2000]` y el segundo es `text[2000:2500]`. El último trozo puede ser más corto.

El solapamiento está en `0` para comparar las tres estrategias en igualdad de condiciones. Con `overlap=250`, el segundo trozo sería `text[1750:2500]` y ambos compartirían 250 caracteres.

## Recursive

Archivo del proyecto: `src/chunking/recursive.py`.

```python
def buscar_corte(texto, limite):
    # Primero párrafos, después líneas y luego espacios.
    separadores = ["\n\n", "\n", " "]

    for separador in separadores:
        posicion = texto.rfind(separador, 0, limite)

        if posicion > 0:
            return posicion + len(separador)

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

        dividir(resto[corte:], fin)

    dividir(text, 0)
    return fragmentos
```

- **`buscar_corte()`** prueba los separadores en orden. `rfind()` encuentra la última aparición del separador elegido dentro del límite. El corte incluye el separador. Si la función no encuentra un separador válido, corta en el límite.
- **`dividir(resto, inicio)`** recibe el texto pendiente y su posición en la página original. Si `resto` ya cabe, lo guarda entero.
- **`dividir(resto[corte:], fin)`** es la llamada recursiva. Pasa el texto que sobra y la posición donde empieza. Cuando el texto pendiente está vacío o solo contiene espacios, el `return` termina la recursión.

Si una página tiene 2.500 caracteres y el primer corte cae en la posición 1.800, se guardan `text[0:1800]` y `text[1800:2500]`. El segundo empieza donde termina el primero. Esta versión usa una llamada por fragmento y puede alcanzar el límite de recursión de Python si una página produce demasiados cortes.

## Semántico

Archivo del proyecto: `src/chunking/semantico.py`.

```python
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
```

1. **`separar_frases()`** busca los finales de frase (`.`, `!` o `?` seguidos de un espacio o salto de línea) y guarda dónde empieza y acaba cada una. Si una frase supera `chunk_size`, la parte.
2. **`semantico()`** genera el embedding de cada frase y la compara con la anterior mediante la similitud del coseno.
3. Empieza un fragmento nuevo en dos casos:
   - La frase no cabe en los 2.000 caracteres.
   - La similitud es menor que `umbral` y el fragmento actual ya tiene al menos `min_size` caracteres.
4. En los demás casos, añade la frase al fragmento actual.

`min_size=500` evita crear muchos fragmentos diminutos, aunque alguno puede salir más corto, por ejemplo al final de una página. `umbral=0.3` es un valor inicial, elegido con una muestra de 4 páginas de los PDF, y se puede ajustar.

Es la estrategia más lenta, porque necesita un embedding por frase para decidir los cortes y después otro por fragmento.

## Diferencia para el benchmark

| | Fixed-size | Recursive | Semántico |
|---|---|---|---|
| Límite por fragmento | 2.000 caracteres | 2.000 caracteres | 2.000 caracteres |
| Dónde corta | En el límite o al acabar la página | Intenta respetar párrafos, líneas y espacios | Entre frases, cuando cambia el tema o no cabe la siguiente |
| Solapamiento actual | 0 caracteres | 0 caracteres | 0 caracteres |
| Embeddings para cortar | No | No | Sí, uno por frase |

Las tres usan el mismo límite y ningún solapamiento, así que la diferencia principal es dónde cortan.

## Evaluación

Las preguntas están en `src/evaluacion/preguntas.py`. Cada una indica el documento y las páginas donde está la respuesta, con el número de página del visor de PDF. El campo `respuesta` no lo usa el programa: sirve para revisar a mano lo que contesta el modelo.

Hay 20 preguntas y dos de ellas necesitan dos páginas. En esas, recall@1 no puede pasar de 0,5, así que el recall@1 medio máximo es 0,95.

| Métrica | Qué mide | Estado |
|---|---|---|
| recall@k | Qué parte de las páginas correctas aparece en los `k` primeros fragmentos | Activa, con k = 1, 3 y 5 |
| faithfulness | Qué parte de las frases de la respuesta está respaldada por los fragmentos | Activa, con los 3 mejores fragmentos |

Para medir faithfulness, `llama3.2:3b` escribe la respuesta y `llama3:latest` hace de juez: revisa cada frase y dice si los fragmentos la respaldan. El resultado es `frases respaldadas / frases totales`. Si el modelo contesta que no hay información suficiente, aunque lo diga con una frase más larga, esa pregunta no entra en la media y se cuenta en `sin_respuesta`. Esta métrica no mide si la respuesta es correcta, solo si es fiel a los fragmentos.

El juez es un modelo pequeño y se equivoca a veces: en una revisión de 8 respuestas rechazó una correcta y aceptó una incorrecta. Por eso conviene revisar `data/respuestas.json` a mano.

El recall se calcula por página porque los `id` de los fragmentos cambian según la estrategia. Acertar la página no garantiza que el fragmento contenga la respuesta.

## Cómo ejecutarlo

Ollama tiene que estar abierto y tener el modelo `embeddinggemma`. Para faithfulness también hacen falta `llama3.2:3b` y `llama3:latest`. Desde la carpeta `chunking-benchmark`, con el Python del `.venv` (con el Python general falla con `No module named 'ollama'`):

```powershell
..\.venv\Scripts\python.exe benchmark.py
```

- Los fragmentos y sus embeddings se guardan en `data`, en una carpeta por estrategia y un archivo por PDF, por ejemplo `data/recursive/IPCC 2023.pdf.json`. Las siguientes ejecuciones los reutilizan y solo calculan los PDF nuevos.
- Las métricas se guardan en `data/resultados.json`, y cada respuesta con las decisiones del juez en `data/respuestas.json`. Los dos se escriben al acabar cada estrategia y cada ejecución los sobrescribe.

| Si cambia... | Hay que borrar... |
|---|---|
| Las preguntas o las métricas | Nada |
| Se añade o se quita un PDF | Nada |
| Un PDF por otro con el mismo nombre | Su `.json` en las tres carpetas |
| Una función de chunking | La carpeta de esa estrategia, por ejemplo `data/semantico` |

`separar_data.py` se usa una sola vez: reparte por PDF los archivos grandes del sistema anterior (`fixed_size.json`, `recursive.json` y `semantico.json`).

## PDF añadidos el 23/12/2026

| Archivo en `documentos` | Origen |
|---|---|
| `aena-resultados-2025.pdf` | [Aena](https://www.aena.es/doc/detalleprensa/260225-aena-resultados-2025.pdf) |
| `redeia-resultados-2025.pdf` | [Redeia](https://www.redeia.com/sites/default/files/paragraph/2026/02/file/2602_NP_Resultados_Redeia_2025.pdf) |
| `redeia-resultados-1T-2026.pdf` | [Redeia](https://www.redeia.com/sites/default/files/paragraph/2026/04/file/NP_Resultados_T1_2026.pdf) |
| `repsol-medidas-alternativas-2025.pdf` | [Repsol](https://www.repsol.com/content/dam/repsol-corporate/es/accionistas-e-inversores/medidas-alternativas/medidas-alternativas-de-rendimiento-conciliaciones-4t-y-12m-2025.pdf) |
| `repsol-medidas-alternativas-1S-2026.pdf` | [Repsol](https://www.repsol.com/content/dam/repsol-corporate/es/accionistas-e-inversores/medidas-alternativas/medidas-alternativas-de-rendimiento-2t-26-y-1s-26.pdf) |
| `bde-institucional-2024-en-breve.pdf` | [Banco de España](https://www.bde.es/f/webbe/INF/MenuHorizontal/Publicaciones/PublicacionesAnuales/InformeInstitucional/2024/INI2024-Enbreve.pdf) |
| `bde-institucional-2024-capitulo5.pdf` | [Banco de España](https://www.bde.es/f/webbe/INF/MenuHorizontal/Publicaciones/PublicacionesAnuales/InformeInstitucional/2024/INI2024_Capitulo5.pdf) |
| `bme-autocartera-2026.pdf` | [BME](https://www.bolsasymercados.es/dam/descargas/estudios/autocartera-informe-2026-es.pdf) |

## Resultados

Ejecución del 23/12/2026 con 18 PDF con texto y 20 preguntas.

| Estrategia | Fragmentos | recall@1 | recall@3 | recall@5 | faithfulness | sin_respuesta |
|---|---|---|---|---|---|---|
| fixed_size | 2041 | 0,75 | 0,925 | 0,975 | 0,861 | 2 |
| recursive | 2057 | 0,725 | 0,925 | 0,925 | 0,844 | 4 |
| semantico | 2903 | 0,725 | 0,975 | 0,975 | 0,788 | 7 |

### Revisión a mano de las respuestas

Se han comparado las 60 respuestas de `data/respuestas.json` con la respuesta correcta de cada pregunta.

| De 20 preguntas | fixed_size | recursive | semantico |
|---|---|---|---|
| El dato estaba en los 3 fragmentos que recibe el modelo | 18 | 18 | 18 |
| Respuesta correcta | 16 | 15 | 12 |
| Respuesta incorrecta | 2 | 1 | 1 |
| Dijo que no sabía | 2 | 4 | 7 |

Preguntas falladas, por su orden en `preguntas.py`:

| Estrategia | Respuesta incorrecta | Dijo que no sabía |
|---|---|---|
| fixed_size | 17, 18 | 8, 15 |
| recursive | 17 | 7, 8, 15, 18 |
| semantico | 13 | 2, 4, 7, 8, 15, 17, 18 |

Se ha contado como correcta una respuesta con el dato principal bien, aunque cite mal la página.

## Conclusiones

1. **En recuperación hay empate.** Las diferencias de recall son de una pregunta como mucho, y las tres estrategias dieron el dato al modelo en 18 de las 20 preguntas.
2. **Fixed-size es la opción más práctica en este caso.** Es la más sencilla y la que obtuvo más respuestas correctas.
3. **El chunking semántico no compensa en este caso.** Crea un 42% más de fragmentos que fixed-size, tarda más en prepararse y no mejoró las respuestas. Tuvo el mejor recall@3, pero el modelo dijo que no sabía en 5 preguntas en las que tenía el dato.
4. **El modelo que responde limita más que el chunking.** Las diferencias entre estrategias aparecen al responder, no al buscar. `llama3.2:3b` es un modelo pequeño y convendría repetir la prueba con otro.

### Limitaciones

- Son 20 preguntas. Un resultado de 16 frente a 12 es un indicio, no demuestra que fixed-size sea mejor en general.
- El juez, `llama3:latest`, se equivoca. En la revisión a mano hay al menos 6 errores claros: rechazó respuestas correctas, como el 112,6 por 100 de la pregunta 6, y aceptó otras incorrectas, como los "más de 1.000 centros" de la pregunta 18, que eran 138.
- La faithfulness no tiene en cuenta las preguntas en las que el modelo dijo que no sabía, así que hay que leerla junto con `sin_respuesta`.
- El recall se mide por página: acertar la página no garantiza que el fragmento contenga el dato.
- Los fragmentos nunca pasan de una página a otra y todos tienen el mismo máximo de 2.000 caracteres. Con otros tamaños el resultado podría cambiar.
- Hay 18 PDF con texto, no los 20 del enunciado.

## Pendiente

- [ ] Llegar a 20 PDF con texto. Ahora hay 18 con texto y 2 sin él (`stc_032_1981.pdf` y `stc_254_1988.pdf`), que hay que sustituir o pasar por OCR.
- [x] Completar las preguntas. Hay 20, al menos una por cada PDF con texto.
- [x] Activar faithfulness.
- [x] Ejecutar el benchmark completo y añadir los resultados.
