# ¿Pasan coches más caros de noche?

Visión por computador sobre cámaras públicas de tráfico: detecta coches, estima su modelo y su precio de segunda mano,
y compara el precio medio entre dos franjas horarias.

> **English summary.** Computer vision on public traffic cameras in Madrid: detect cars (YOLO11), classify 549
> model classes (ConvNeXt-Tiny trained on simulated traffic-camera crops), price them and compare time slots.
> The first run showed +21.7 % at night. Robustness checks showed the figure is not reliable, so the result is reported as inconclusive.

**La hipótesis:** entre las 21:00 y las 22:00 pasan coches más caros que entre las 17:00 y las 19:00, porque a esa hora
salen de trabajar los directivos.

**El resultado:** el primer día de datos dio **+21,7 %** a favor de la noche. Parecía confirmarla, pero las comprobaciones
mostraron que esa cifra no es fiable. **El estudio no es concluyente: ni confirma ni desmiente la hipótesis.**

![Precio estimado y confianza del modelo por media hora](docs/perfil.svg)

El precio salta al anochecer, justo cuando el modelo deja de reconocer los coches, y no a las 21:00.

## Por qué no me creo el +21,7 %

Diferencia respecto a 21:00-22:00 (122 coches), a igualdad de cámara, con las mismas imágenes y dos versiones del modelo.
Entre corchetes, intervalo del 95 %:

| Franja | Coches | Versión 3 | Versión 4 |
|---|---|---|---|
| 17:00-19:00 | 679 | +7,0 % [-1,4, +17,8] | +21,7 % [+12,4, +31,8] |
| 17:00-18:00, casi toda con luz | 348 | +3,7 % [-6,2, +14,4] | +33,3 % [+22,4, +46,2] |
| 18:30-19:00, a oscuras | 169 | +5,4 % [-4,7, +20,2] | +4,4 % [-3,8, +14,1] |
| 19:00-21:00, a oscuras | 481 | +5,0 % [-2,5, +13,2] | +1,2 % [-5,4, +8,1] |

- **Depende de la versión del modelo**, aunque las imágenes sean las mismas.
- **De noche los coches salen movidos.** La confianza mediana cae de 0,25 a 0,04, y en 40 recortes nocturnos tampoco se
  pudo asegurar a ojo el modelo de ninguno.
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
| `comprobaciones.py` | Márgenes de error, perfil por media hora y comparación entre versiones |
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

**Siguiente paso:** repetirlo entre finales de mayo y mediados de julio, cuando en Madrid hay luz hasta cerca de las 21:45, con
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

## Autoría

Idea y dirección del proyecto: [@catalin-data](https://github.com/catalin-data). Código y análisis desarrollados con ayuda de IA (Claude Code).
