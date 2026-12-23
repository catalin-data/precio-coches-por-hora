# ¿Quién vigila cuando la cámara no ve?

Visión por computador sobre cámaras públicas de tráfico: detecta coches, estima su modelo y su precio de segunda mano,
y mide cuánto se degrada esa identificación al anochecer.

> **English summary.** Can a camera still act as a *capable guardian* after dark? Computer vision on public traffic
> cameras in Madrid: detect cars (YOLO11), classify 549 model classes (ConvNeXt-Tiny) and price them. At dusk, median
> model confidence fell from about 0.3 to 0.04 and had not recovered by 22:00, yet the system kept returning a model and a price.
> Hypothesis: that loss of certainty may open a window of opportunity for crime. Only the first half is supported here:
> this is one exploratory day of data, and it measures identification, not crime.

## La hipótesis

La teoría de las actividades rutinarias ([Cohen y Felson, 1979](https://doi.org/10.2307/2094589)) sostiene que un delito
necesita que coincidan un infractor motivado, un objetivo adecuado y la **ausencia de un guardián capaz**. Una cámara
que graba pero no permite identificar es un guardián a medias: está presente, pero no es capaz.

> **De noche, estas cámaras graban, pero no dan certeza, y esa pérdida de certeza puede abrir la puerta al delito.**

La hipótesis tiene dos partes:

| | Afirmación | Estado |
|---|---|---|
| 1 | Al irse la luz, la cámara deja de permitir identificar un vehículo, aunque siga grabando y la IA siga respondiendo | **Los datos la apoyan**, con un solo día |
| 2 | Eso crea una oportunidad: es más difícil seguir el rastro del vehículo, baja el riesgo de ser descubierto y quien delinque puede aprovecharlo si lo sabe | **Sin comprobar**: aquí no se miden delitos |

Si la primera es cierta, la capacidad de identificar debería caer con la luz, y no a una hora cualquiera, y seguir baja
toda la noche.

## El resultado

| Tramo (22-12-2026) | Confianza mediana, por media hora | Coches con confianza menor de 0,1 |
|---|---|---|
| 13:30-17:30, con luz | 0,25-0,37 | 5-13 % |
| 17:30-18:00, atardecer | 0,22 | 22 % |
| 18:00-18:30, anochece | 0,08 | 57 % |
| 18:30-22:00, de noche | 0,04-0,05 | 69-78 % |

**Los datos son compatibles con la primera parte**, pero no bastan para demostrarla:

- **La caída coincide con el anochecer** y no se recupera hasta el final de la medición, a las 22:00.
- **A ojo tampoco se pudo:** en 40 recortes nocturnos no se logró asegurar el modelo de ninguno. Los coches salen movidos.
- **El sistema no avisa por sí solo:** sigue asignando un modelo, y casi siempre un precio, a cada coche.

La confianza es lo seguro que se muestra el modelo, no su porcentaje de aciertos.

**Lo que este estudio no mide:** delitos, robos ni efecto disuasorio. Una cámara que no identifica todavía puede disuadir
si el infractor no lo sabe. Además, estas cámaras se instalaron para ver el tráfico, no para identificar coches, así que
el resultado no se puede trasladar a cámaras policiales o de matrículas.

**Cómo surgió:** el proyecto empezó con otra pregunta, si a última hora pasan coches más caros. Esta hipótesis se formuló
después de ver los datos, así que es exploratoria y hay que ponerla a prueba con días nuevos.

## Cuando el modelo falla, el guardián desaparece

Estas cámaras están pensadas para ver el tráfico, no para identificar coches. Con poca luz los vehículos salen movidos:
donde de día había una parrilla, unos faros y una silueta, de noche queda una estela. La información que permitiría
identificar el coche apenas llega a la imagen, y ninguna IA puede recuperar con certeza lo que la cámara no captó.

Ahí el fallo técnico se cruza con la teoría de las actividades rutinarias:

| Elemento del delito | Qué pasa al anochecer |
|---|---|
| Infractor motivado | Puede actuar a cualquier hora |
| Objetivo adecuado | Sigue ahí |
| Ausencia de un guardián capaz | **Es lo que cambia:** la cámara sigue encendida, pero ya no permite decir qué coche pasó |

Visto así, el fallo del modelo es una forma indirecta de medir cuándo el guardián deja de ser capaz. En ese hueco se
abriría la puerta al delito: hay cámara, pero no certeza; hay grabación, pero quizá no una prueba útil.

Dos cautelas:

- **El modelo también puede fallar por limitaciones propias**, no solo por la imagen. Que a ojo tampoco se pudiera
  asegurar ningún modelo apunta a la imagen, pero no lo demuestra.
- **La causa probable del movimiento es una exposición más larga con poca luz**, aunque no se han podido comprobar los
  ajustes de las cámaras.

## El precio como señal de alarma

El precio era la pregunta inicial y acabó siendo útil para otra cosa: resume en una sola cifra lo que el modelo cree ver.
Si cambia de forma brusca justo cuando se va la luz, puede que no haya cambiado el tráfico, sino la capacidad del modelo
para identificar. Por sí solo no lo demuestra, así que hay que mirarlo junto a la confianza.

La primera comparación decía que entre las 21:00 y las 22:00 los coches eran un **21,7 % más caros** que entre las 17:00 y
las 19:00. Parecía un hallazgo, pero no era fiable: **no se puede afirmar que de noche pasen coches más caros.**

![Precio estimado y confianza del modelo por media hora](docs/perfil.svg)

El precio medio estimado pasa de unos 26.000 € a las 17:00 a casi 35.000 € a las 21:30, mientras la confianza mediana cae
de 0,28 a 0,04. El salto llega al anochecer, justo cuando el modelo deja de reconocer los coches, y no a las 21:00.

Diferencia respecto a 21:00-22:00 (122 coches), a igualdad de cámara, con las mismas imágenes y dos versiones del modelo.
Entre corchetes, intervalo del 95 %:

| Franja | Coches | Versión 3 | Versión 4 |
|---|---|---|---|
| 17:00-19:00 | 679 | +7,0 % [-1,4, +17,8] | +21,7 % [+12,4, +31,8] |
| 17:00-18:00, casi toda con luz | 348 | +3,7 % [-6,2, +14,4] | +33,3 % [+22,4, +46,2] |
| 18:30-19:00, a oscuras | 169 | +5,4 % [-4,7, +20,2] | +4,4 % [-3,8, +14,1] |
| 19:00-21:00, a oscuras | 481 | +5,0 % [-2,5, +13,2] | +1,2 % [-5,4, +8,1] |

- **Depende de la versión del modelo**, aunque las imágenes sean las mismas.
- **Entre franjas igual de oscuras no se distingue diferencia.** Tampoco demuestra que no exista: ahí el modelo casi adivina.
- **Es un solo día** (22-12-2026), en semana de Navidad. El intervalo no recoge la variación entre días.

La causa exacta no está demostrada: al difuminar coches reales de la tarde (`placebo.py`), el modelo deja de reconocerlos,
pero la subida no se reproduce (el precio cambia entre -13 % y +5 %).

## Cómo funciona

```mermaid
flowchart LR
  A[DVM-CAR y Wikimedia Commons] --> B[preparar.py<br>preparar_extra.py] --> C[entrenar.py<br>simula la cámara]
  D[16 cámaras de la DGT] --> E[recolector.py] --> F[identificar.py<br>YOLO11 + ConvNeXt]
  E -- fondos reales --> C
  C -- modelo --> F
  G[Anuncios europeos] --> H[precios_eur.py] -- precios --> F
  F --> I[(coches.db)] --> J[analizar.py<br>comprobaciones.py]
```

La parte difícil es la diferencia entre una foto de anuncio y un coche de 60 píxeles en una autovía. `entrenar.py`
transforma cada foto al vuelo: fondo real de las cámaras, perspectiva, noche, faros, estela de movimiento, baja
resolución y ruido.

| Archivo | Función |
|---|---|
| `recolector.py` | Guarda las fotos nuevas de las cámaras de `camaras.json` |
| `descargar.py` | Descarga por tramos, con verificación MD5 |
| `preparar.py`, `commons.py`, `preparar_extra.py` | Preparan las fotos de entrenamiento |
| `precios_eur.py` | Precio mediano por modelo y tramo de matriculación |
| `entrenar.py` | Simulación de la cámara y entrenamiento |
| `identificar.py` | Detecta, identifica y valora cada coche |
| `analizar.py` | Compara dos franjas y avisa si no es fiable |
| `comprobaciones.py` | Márgenes de error, precio y confianza por media hora, y comparación entre versiones |
| `validar.py`, `revisar.py`, `placebo.py` | Acierto simulado, prueba a ciegas y control con coches difuminados |

## Acierto del modelo (versión 4)

**Coches reales:** 20 coches de tarde, etiquetados a ojo antes de ver las predicciones y elegidos por ser reconocibles.
Acertó la marca en 12, el modelo exacto en 7, y lo incluyó entre sus 5 primeros en 17. La versión 3 obtuvo 15, 8 y 16.

**Simulación** con fotos no vistas, coches de 60 píxeles:

| Imagen | Modelo exacto | Sesgo del precio medio | Parte de una diferencia real que se conserva |
|---|---|---|---|
| Día | 83 % | +4 % | 87 % |
| Noche sin movimiento | 77 % | +4 % | 83 % |
| Movida (estela del 12 %) | 41 % | +11 % | 60 % |
| Muy movida (estela del 25 %) | 14 % | +19 % | 33 % |

## Uso

Probado con Python 3.12 en Windows, con una GTX 1650 de 4 GB. **El modelo entrenado no se incluye** (ver licencias), así que hay que entrenarlo.
Los datos ocupan unos 16 GB y cada época tarda 20-35 minutos en ese equipo.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

1. **Recoger imágenes.** También sirven de fondo al entrenar, así que este paso va primero. Conviene incluir día y noche.

   ```powershell
   python recolector.py --hasta "2027-06-01 22:05" --intervalo 60
   ```

2. **Bajar los datos.** El archivo de precios es
   [european_used_cars_100k.parquet](https://huggingface.co/datasets/KTHESAT/european-used-cars-100k-sample); guárdalo como `datos/precios_eur/anuncios.parquet`.

   ```powershell
   python descargar.py https://ndownloader.figshare.com/files/34792453 datos/dvm/imagenes.zip 14639675680 1e846cb5172b1d7e865f4f7932a73a60
   python descargar.py https://ndownloader.figshare.com/files/38754867 datos/dvm_tablas/tablas.zip 198230698 976faec043b205dec230939b0b059004
   ```

3. **Preparar y entrenar.** `commons.py fotos` usa la lista incluida, con autor y licencia de cada foto.

   ```powershell
   python preparar.py indice
   0..3 | ForEach-Object { python preparar.py imagenes $_ 4 }
   python precios_eur.py
   python commons.py fotos
   python preparar_extra.py cuda
   python entrenar.py --epocas 5
   python validar.py
   ```

4. **Medir.**

   ```powershell
   python identificar.py
   python analizar.py --a 17:00-19:00 --b 21:00-22:00
   python comprobaciones.py
   ```

Los resultados no serán idénticos: el entrenamiento usa azar sin semilla fija, y las versiones publicadas se entrenaron
en cadena, cada una a partir de la anterior.

## Límites

- Son fotos fijas que se renuevan cada unos 4 minutos: una muestra del tráfico, no un recuento.
- El nivel absoluto del precio no es fiable. El entrenamiento usa un número parecido de fotos por modelo, así que no sabe que un
  Clio es más común que un Ferrari, y los coches recientes pesan de más.
- Los fondos de entrenamiento salen de las mismas cámaras y del mismo día que la prueba con coches reales.
- Las cifras de este README corresponden a un modelo de 549 clases con dos SEAT repetidos, cuya probabilidad se suma al
  identificar. Al volver a preparar los datos salen 547 clases.
- Una diferencia de precio tampoco probaría quién conduce.

**Para la primera parte de la hipótesis:** etiquetar a mano coches de día y de noche en días nuevos, medir aciertos en vez de
confianza y comparar la misma hora con luz y sin luz, en invierno y en verano.

**Para la segunda parte:** cruzar la calidad de imagen de cada cámara con los delitos registrados por hora y zona, teniendo
en cuenta que la noche también cambia el tráfico, la gente en la calle y la iluminación.

**Para la pregunta del precio:** repetirlo entre finales de mayo y mediados de julio, cuando en Madrid hay luz hasta cerca de las 21:45, con
franjas de 17:00-19:00 y 21:00-21:30, durante 20-30 días laborables y con los fines de semana como control.

## Privacidad

El proyecto no lee matrículas ni identifica a personas. Las imágenes de las cámaras no se publican en este repositorio.

## Licencias

El **código** se publica bajo [AGPL-3.0](LICENSE), la misma licencia de Ultralytics YOLO, del que depende.

Los **datos no se incluyen** y tienen sus propias condiciones:

| Fuente | Licencia |
|---|---|
| [DVM-CAR](https://deepvisualmarketing.github.io/) | CC BY-NC 4.0, sin uso comercial |
| [KTHESAT/european-used-cars-100k-sample](https://huggingface.co/datasets/KTHESAT/european-used-cars-100k-sample) | CC BY-NC 4.0, sin uso comercial |
| Wikimedia Commons | La de cada foto, en `datos/commons/lista.csv` |
| Cámaras de la DGT | Comprueba sus condiciones antes de redistribuir imágenes |

El modelo entrenado no se publica porque combina fotos con licencias «no comercial» y «compartir igual».
