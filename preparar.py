"""Convierte DVM-CAR en un conjunto compacto para entrenar.

Pasos:  python preparar.py indice          -> datos/prep/indice.csv, clases.json, precios.json
        python preparar.py imagenes K N    -> datos/prep/parte_K.bin/.csv (lanzar K=0..N-1 en paralelo)

La separacion train/val/test se hace por anuncio (Adv_ID), no por foto.
"""
import collections
import csv
import hashlib
import io
import json
import pathlib
import random
import statistics
import sys
import zipfile

RAIZ = pathlib.Path(__file__).parent
TABLAS = RAIZ / "datos" / "dvm_tablas" / "tablas.zip"
IMAGENES = RAIZ / "datos" / "dvm" / "imagenes.zip"
PREP = RAIZ / "datos" / "prep"
LADO = 144
ANO_MIN = 2006
MIN_ANUNCIOS = 60
MAX_POR_CLASE = 360
MAX_POR_ANUNCIO = 3


def tabla(nombre):
    with zipfile.ZipFile(TABLAS) as z, z.open(nombre) as crudo:
        texto = io.TextIOWrapper(crudo, encoding="utf-8", errors="replace", newline="")
        for fila in csv.DictReader(texto, skipinitialspace=True):
            yield {k.strip(): (v or "").strip() for k, v in fila.items() if k}


def particion(anuncio):
    h = int(hashlib.md5(anuncio.encode()).hexdigest(), 16) % 100
    return "test" if h < 8 else "val" if h < 14 else "train"


def indice():
    PREP.mkdir(parents=True, exist_ok=True)
    # Precio de segunda mano por modelo y ano de matriculacion
    precios, nombres, anuncios = collections.defaultdict(list), {}, collections.Counter()
    for a in tabla("Ad_table.csv"):
        try:
            p, ano = float(a["Price"]), int(a["Reg_year"])
        except ValueError:
            continue
        if 300 <= p <= 2_000_000 and ano >= ANO_MIN:
            precios[a["Genmodel_ID"], ano].append(p)
            nombres[a["Genmodel_ID"]] = (a["Maker"], a["Genmodel"])
            anuncios[a["Genmodel_ID"]] += 1
    fotos = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in tabla("Image_table.csv"):
        partes = f["Image_name"].split("$$")
        if len(partes) != 7 or not f["Predicted_viewpoint"]:
            continue
        gid, ano = f["Genmodel_ID"], partes[2]
        if gid in nombres and ano.isdigit() and int(ano) >= ANO_MIN:
            fotos[gid][gid + "$$" + partes[5]].append((f["Image_name"], int(ano), f["Predicted_viewpoint"]))
    clases = sorted(g for g in fotos if anuncios[g] >= MIN_ANUNCIOS and len(fotos[g]) >= MIN_ANUNCIOS)
    rnd = random.Random(7)
    filas = []
    for c, g in enumerate(clases):
        ads = sorted(fotos[g])
        rnd.shuffle(ads)
        elegidas = []
        for vuelta in range(MAX_POR_ANUNCIO):
            for ad in ads:
                lista = fotos[g][ad]
                if vuelta == 0:
                    rnd.shuffle(lista)
                if vuelta < len(lista):
                    elegidas.append((ad, *lista[vuelta]))
        for ad, nombre, ano, vista in elegidas[:MAX_POR_CLASE]:
            filas.append((nombre, c, ano, vista, particion(ad)))
    rnd.shuffle(filas)
    with open(PREP / "indice.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["imagen", "clase", "ano", "vista", "particion"])
        w.writerows(filas)
    (PREP / "clases.json").write_text(json.dumps([[g, *nombres[g]] for g in clases], ensure_ascii=False), encoding="utf-8")
    tab = {g: {ano: [statistics.median(v), len(v)] for (gg, ano), v in sorted(precios.items()) if gg == g} for g in clases}
    (PREP / "precios.json").write_text(json.dumps(tab), encoding="utf-8")
    cobertura = sum(anuncios[g] for g in clases) / sum(anuncios.values())
    print(f"clases={len(clases)} fotos={len(filas)} cobertura_anuncios={cobertura:.1%}",
          collections.Counter(f[4] for f in filas))


def mascara_fondo(im):
    """Fondo = blanco conectado con el borde; asi no se borra la carroceria de los coches blancos."""
    import numpy as np
    from scipy import ndimage
    blanco = np.asarray(im).min(2) > 247
    et, _ = ndimage.label(blanco)
    borde = np.unique(np.concatenate([et[0], et[-1], et[:, 0], et[:, -1]]))
    return np.packbits(np.isin(et, borde[borde > 0]))


def imagenes(k, n):
    """Cada registro: JPEG de LADO x LADO seguido de la mascara de fondo (1 bit por pixel)."""
    from PIL import Image
    with open(PREP / "indice.csv", encoding="utf-8") as f:
        filas = [r for i, r in enumerate(csv.DictReader(f)) if i % n == k]
    faltan = 0
    with zipfile.ZipFile(IMAGENES) as z, open(PREP / f"parte_{k}.bin", "wb") as sal, \
            open(PREP / f"parte_{k}.csv", "w", newline="", encoding="utf-8") as fc:
        rutas = {nm.rsplit("/", 1)[-1]: nm for nm in z.namelist()}
        w = csv.writer(fc)
        w.writerow(["pos", "tam", "clase", "ano", "vista", "particion"])
        # Leer en el orden del zip evita saltos aleatorios en disco
        filas = [r for r in filas if r["imagen"] in rutas or not (faltan := faltan + 1)]
        filas.sort(key=lambda r: z.getinfo(rutas[r["imagen"]]).header_offset)
        for r in filas:
            im = Image.open(io.BytesIO(z.read(rutas[r["imagen"]]))).convert("RGB")
            im = im.resize((LADO, LADO), Image.BILINEAR)
            b = io.BytesIO()
            im.save(b, "JPEG", quality=92)
            pos = sal.tell()
            sal.write(b.getvalue() + mascara_fondo(im).tobytes())
            w.writerow([pos, len(b.getvalue()), r["clase"], r["ano"], r["vista"], r["particion"]])
    print(f"parte {k}: {len(filas)} fotos, {faltan} no encontradas")


if __name__ == "__main__":
    if sys.argv[1] == "indice":
        indice()
    else:
        imagenes(int(sys.argv[2]), int(sys.argv[3]))
